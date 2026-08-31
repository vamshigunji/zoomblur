"""Fingertip tracking: find hands in a frame, report thumb and index tips.

This module answers exactly one question per frame: *where are the fingertips?*
The answer is a tuple of :class:`Fingertips`, one per detected hand, each
carrying two ``(x, y)`` pairs **normalized to the frame** in ``[0, 1]`` and
ordered thumb -> index.

Two backends implement the :class:`HandTracker` protocol:

============= ===================================================== ==========
backend id    implementation                                        needs
============= ===================================================== ==========
``mediapipe`` :class:`MediaPipeHandTracker` — ``tasks.vision.        mediapipe
              HandLandmarker`` in VIDEO mode, reading a cached      + model
              ``hand_landmarker.task``.  Keeps landmarks 4/8/12/
              16/20 and discards the other sixteen.
``none``      :class:`NullHandTracker` — reports *no hands*.        nothing
              Exists so the pipeline is runnable and testable on
              a machine with no model at all.
============= ===================================================== ==========

Design contract
---------------
* Coordinates are **normalized, never pixels**.  The preview resizes frames,
  capture resolution is user-settable, and later gesture maths wants resolution
  independence; pixels would have to be re-derived at each of them.
* Exactly two tips per hand, always, ordered thumb -> index.  The 21 -> 2
  reduction happens at this boundary so nothing downstream can start depending
  on knuckles.
* :func:`create_hand_tracker` never raises; it logs and steps down the chain.
* Only ``numpy``, ``cv2`` and :mod:`zoomblur.segmentation` (itself stdlib +
  ``cv2`` + ``numpy`` at module scope) are imported at module scope.
  ``mediapipe`` is imported inside the constructor that needs it, so this
  module imports cleanly on a machine without it.
* Nothing here ever touches the network.  A model file is used only if it is
  already on disk.

Why ``NullHandTracker`` reports nothing
---------------------------------------
:class:`~zoomblur.segmentation.NullSegmenter` fakes a centred ellipse, because a
fake mask is visibly a fallback.  Fake fingertips drifting across the preview
would look exactly like working tracking, so this backend stays silent.  The
``fake=True`` mode exists for tests and demos, and nothing in production sets it.
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Final, Protocol

import cv2
import numpy as np

from zoomblur.segmentation import _validate_bgr

logger = logging.getLogger(__name__)

__all__ = [
    "HAND_BACKENDS",
    "ENV_HAND_MODEL",
    "Fingertips",
    "HandTracker",
    "MediaPipeHandTracker",
    "NullHandTracker",
    "THUMB",
    "INDEX",
    "available_hand_backends",
    "create_hand_tracker",
    "find_hand_model",
    "mediapipe_hands_is_safe",
]

#: Backend identifiers accepted by :func:`create_hand_tracker`, in ``auto`` order.
HAND_BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "none")

#: Environment override for the hand-landmarker model lookup.
ENV_HAND_MODEL: Final[str] = "ZOOMBLUR_HAND_MODEL"

#: MediaPipe hand-landmark indices of the tracked fingertips, thumb -> index.
_LANDMARK_TIPS: Final[tuple[int, ...]] = (4, 8)

#: Indices into :attr:`Fingertips.tips`.
THUMB: Final[int] = 0
INDEX: Final[int] = 1

_MIN_HANDS: Final[int] = 1
_MAX_HANDS: Final[int] = 4

#: Width the frame is downscaled to before inference; aspect ratio is preserved
#: so MediaPipe's normalized output is equally valid against the full frame.
_INFERENCE_WIDTH: Final[int] = 256

#: Milliseconds attributed to each frame for MediaPipe's VIDEO-mode clock.
_TIMESTAMP_STEP_MS: Final[int] = 33

#: Seconds to wait for the out-of-process safety probe before giving up.
#: This can run inline on the frame-loop thread (a preview keypress ->
#: update_settings() -> _rebuild_hand_tracker() chain), so the ceiling is
#: sized for "how long can a live meeting's video freeze", not for
#: generosity toward a loaded machine.  The observed probe takes ~0.5s;
#: 5s is a 10x margin over that, not a guess at the slowest plausible one.
#: Seconds the out-of-process probe gets to finish.  Generous on purpose: it
#: runs once per process, and the machine is at its busiest exactly when it
#: first runs -- during setup, right after pip and three model downloads.  A
#: probe that times out is reported as unsafe, so a tight limit turns "your
#: laptop was busy" into "your mediapipe build is broken, no fix available".
_PROBE_TIMEOUT_S: Final[float] = 20.0

#: Cached probe result; ``None`` means "not yet probed".
_probe_result: bool | None = None

#: The child program: build a landmarker, close it, exit 0.  Anything else
#: (non-zero exit, or death by signal from a native abort) means "not safe".
_PROBE_SOURCE: Final[str] = """
import sys
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=sys.argv[1]),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
)
landmarker.close()
"""


def _clamp01(value: float) -> float:
    """Clamp a coordinate into ``[0, 1]``."""
    if value != value:  # NaN
        return 0.0
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


def _clamp_hands(value: Any) -> int:
    """Coerce a hand count into ``[_MIN_HANDS, _MAX_HANDS]``."""
    try:
        count = int(value)
    except (TypeError, ValueError):
        return 2
    return max(_MIN_HANDS, min(_MAX_HANDS, count))


def _clamp_confidence(value: Any) -> float:
    """Coerce a confidence threshold into ``[0, 1]``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    if number != number:  # NaN
        return 0.5
    return 0.0 if number < 0.0 else 1.0 if number > 1.0 else number


def find_hand_model() -> pathlib.Path | None:
    """Return a cached MediaPipe ``hand_landmarker.task``, if one exists.

    Reuses :mod:`zoomblur.segmentation`'s finder rather than duplicating its
    env-override, unreadable-directory and sort-order handling.  Never
    downloads: a model is used only if it is already on disk.
    """
    from zoomblur.segmentation import _find_model  # noqa: PLC0415 - sibling helper, deliberate

    return _find_model(ENV_HAND_MODEL, ".task", ("hand",))


def mediapipe_hands_is_safe(model: "os.PathLike[str] | str", *, force: bool = False) -> bool:
    """Return ``True`` if building a HandLandmarker in *this* process is safe.

    MediaPipe's hand graph aborts the entire process on some builds — observed
    on macOS with mediapipe 1.0.1, where the palm detector's
    ``TensorsToDetectionsCalculator`` asks for a Metal service that is not
    available.  That is a native ``LOG(FATAL)``, not an exception: no
    ``try``/``except`` can catch it, and it would take the virtual camera down
    mid-call.  So we find out in a subprocess we can afford to lose.

    The result is cached, because the probe costs a Python interpreter start
    plus a model load and the answer cannot change while we run.  Pass
    ``force=True`` to re-run it anyway — the only way to re-probe within a
    live process, e.g. after a transient failure (see below) that a retry
    might resolve.

    ``True`` means only that *construction* is safe: the child builds a
    landmarker and closes it without ever calling ``detect_for_video``.  A
    build whose graph aborts during inference rather than construction would
    still pass this probe.
    """
    global _probe_result
    if _probe_result is not None and not force:
        return _probe_result

    import subprocess  # noqa: PLC0415 - only needed for the probe
    import sys  # noqa: PLC0415 - only needed for the probe

    if not sys.executable:
        logger.warning(
            "Cannot probe mediapipe's hand tracker: no sys.executable to spawn "
            "(frozen/embedded build); assuming it is unsafe"
        )
        _probe_result = False
        return _probe_result

    try:
        completed = subprocess.run(
            [sys.executable, "-c", _PROBE_SOURCE, str(model)],
            capture_output=True,
            timeout=_PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        # Transient, not definitive: this says nothing about whether mediapipe
        # itself is broken, only that the probe did not finish in time (e.g. a
        # loaded machine).  Distinct wording from the crash case below so a
        # user can tell "try again" from "this build is broken".
        logger.warning(
            "The mediapipe hand tracker probe could not complete within %.0fs "
            "(machine may be under load); assuming unsafe for now — fingertip "
            "tracking will report no hands.  Call mediapipe_hands_is_safe(..., "
            "force=True) to re-probe",
            _PROBE_TIMEOUT_S,
        )
        _probe_result = False
        return _probe_result
    except OSError as exc:
        # Also transient/environmental (e.g. a temporarily unspawnable
        # interpreter), not evidence that mediapipe itself crashes.
        logger.warning(
            "The mediapipe hand tracker probe could not run (%s); assuming "
            "unsafe for now — fingertip tracking will report no hands.  Call "
            "mediapipe_hands_is_safe(..., force=True) to re-probe",
            exc,
        )
        _probe_result = False
        return _probe_result

    if completed.returncode != 0:
        # Definitive: the child actually ran and did not exit cleanly — this
        # is the real crash signal, not a "try again" situation.
        logger.warning(
            "mediapipe's hand tracker crashes this Python build (exit %s); "
            "fingertip tracking will report no hands",
            completed.returncode,
        )
        _probe_result = False
    else:
        _probe_result = True
    return _probe_result


def available_hand_backends(*, deep: bool = False) -> list[str]:
    """Return the hand backends that look usable *right now*, in ``auto`` order.

    A cheap probe for ``--check``: asks :mod:`importlib` whether ``mediapipe``
    exists and looks on disk for a model, without importing mediapipe (which
    costs hundreds of milliseconds loading native libraries).  ``mediapipe`` is
    listed only when both halves are present, because advertising a backend that
    then fails to build is worse than not advertising it at all.

    With ``deep=True``, also runs :func:`mediapipe_hands_is_safe` (an
    out-of-process subprocess probe) before listing ``"mediapipe"``.  That is
    not cheap, so it stays opt-in: nothing on the hot path pays for a
    subprocess, but ``--check`` can ask for the fuller answer.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    found: list[str] = []
    try:
        installed = importlib.util.find_spec("mediapipe") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken/namespace package
        installed = False
    model = find_hand_model() if installed else None
    if installed and model is not None and (not deep or mediapipe_hands_is_safe(model)):
        found.append("mediapipe")
    found.append("none")
    return found


@dataclass(frozen=True)
class Fingertips:
    """The thumb and index fingertips of one detected hand, normalized to the frame.

    ``tips`` is always length 2 and ordered thumb -> index; index it with the
    module's :data:`THUMB` / :data:`INDEX` constants rather than raw numbers.

    ``handedness`` is what the model reported for the *unmirrored* frame.  A
    mirrored preview shows a "Left" hand on the right-hand side of the image;
    that is expected, and this field is deliberately not relabelled to match.
    """

    tips: tuple[tuple[float, float], ...]
    handedness: str = "Unknown"
    score: float = 0.0


class HandTracker(Protocol):
    """What the pipeline needs from a tracker."""

    def track(self, frame_bgr: np.ndarray) -> tuple[Fingertips, ...]:
        """Return one :class:`Fingertips` per detected hand, or ``()``."""
        ...

    def close(self) -> None:
        """Release any native handles.  Must be safe to call twice."""
        ...


class NullHandTracker:
    """A tracker that finds nothing.  Always available, needs no model.

    With ``fake=True`` it reports one synthetic hand whose tips orbit the frame
    centre, so drawing and pipeline code can be exercised with no model present.
    Production never sets it — see the module docstring for why.
    """

    name: str = "none"

    def __init__(self, *, fake: bool = False) -> None:
        self.fake = bool(fake)
        self._frame = 0
        self._closed = False

    def track(self, frame_bgr: np.ndarray) -> tuple[Fingertips, ...]:
        _validate_bgr(frame_bgr)
        if not self.fake:
            return ()
        self._frame += 1
        angle = (self._frame % 60) / 60.0 * 2.0 * math.pi
        cx = 0.5 + 0.2 * math.cos(angle)
        cy = 0.5 + 0.2 * math.sin(angle)
        # Derived from _LANDMARK_TIPS, not hardcoded: a fake that emits a
        # different number of tips than the real backend would let code pass
        # against the fake and break on real hands.
        count = len(_LANDMARK_TIPS)
        tips = tuple(
            (
                _clamp01(cx + 0.06 * (i - (count - 1) / 2.0)),
                _clamp01(cy - 0.04 * i),
            )
            for i in range(count)
        )
        return (Fingertips(tips=tips, handedness="Unknown", score=1.0),)

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "NullHandTracker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"NullHandTracker(fake={self.fake})"


class MediaPipeHandTracker:
    """MediaPipe's ``tasks.vision.HandLandmarker`` in VIDEO mode.

    Needs a cached ``hand_landmarker.task`` model already on disk
    (``$ZOOMBLUR_HAND_MODEL`` or ``~/.cache/zoomblur``); nothing is ever
    downloaded. Frames are downscaled to :data:`_INFERENCE_WIDTH` *preserving
    aspect ratio*, which is what makes MediaPipe's normalized output equally
    valid against the full frame — no rescaling on the way out.

    Raises
    ------
    ImportError
        If ``mediapipe`` is not installed or no model file is found.
        :func:`create_hand_tracker` treats this as "step down the chain".

    On some builds, constructing the landmarker itself does not raise at
    all: it aborts the process with a native ``LOG(FATAL)``.  Check
    :func:`mediapipe_hands_is_safe` before constructing this class directly;
    :func:`create_hand_tracker` already does.
    """

    name: str = "mediapipe"

    def __init__(
        self,
        *,
        max_hands: int = 2,
        confidence: float = 0.5,
        model_path: str | os.PathLike[str] | None = None,
        inference_width: int = _INFERENCE_WIDTH,
    ) -> None:
        self.max_hands = _clamp_hands(max_hands)
        self.confidence = _clamp_confidence(confidence)
        self.inference_width = max(64, min(1024, int(inference_width)))
        self._small: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self._frame_index = 0
        self._closed = False
        self._landmarker: Any = None

        try:
            import mediapipe as mp  # noqa: PLC0415 - deliberately lazy
        except Exception as exc:  # noqa: BLE001 - mediapipe can fail loudly on import
            raise ImportError(f"mediapipe is not usable: {exc}") from exc
        self._mp = mp

        model = pathlib.Path(model_path).expanduser() if model_path is not None else find_hand_model()
        if model is None or not model.is_file():
            from zoomblur.segmentation import cache_dir  # noqa: PLC0415 - sibling helper, deliberate

            raise ImportError(
                "no hand landmarker model found; put hand_landmarker.task in "
                f"{cache_dir()} or point {ENV_HAND_MODEL} at one"
            )
        self.model_path = model
        self._landmarker = self._build(mp, model)
        logger.info("Hand tracker: mediapipe (%s, max_hands=%d)", model.name, self.max_hands)

    # -- construction helpers ----------------------------------------------- #
    def _build(self, mp: Any, model: pathlib.Path) -> Any:
        """Instantiate ``vision.HandLandmarker`` in VIDEO mode."""
        from mediapipe.tasks import python as mp_python  # noqa: PLC0415
        from mediapipe.tasks.python import vision  # noqa: PLC0415

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.confidence,
            min_hand_presence_confidence=self.confidence,
            min_tracking_confidence=self.confidence,
        )
        return vision.HandLandmarker.create_from_options(options)

    # -- hot path ------------------------------------------------------------ #
    def track(self, frame_bgr: np.ndarray) -> tuple[Fingertips, ...]:
        _validate_bgr(frame_bgr)
        if self._landmarker is None:
            return ()

        small = self._downscaled(frame_bgr)
        rgb = self._to_rgb(small)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # Frame counter, not wall clock: MediaPipe's VIDEO mode rejects a
        # timestamp that does not strictly increase, and a wall clock can
        # repeat (a coarse timer) or go backwards (an NTP step).
        self._frame_index += 1
        result = self._landmarker.detect_for_video(
            image, self._frame_index * _TIMESTAMP_STEP_MS
        )
        return self._to_fingertips(result)

    def _downscaled(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize down to ``inference_width`` into a reusable buffer, keeping aspect."""
        height, width = frame_bgr.shape[:2]
        if width <= self.inference_width:
            return frame_bgr
        target_w = self.inference_width
        target_h = max(1, int(round(height * target_w / width)))
        buf = self._small
        if buf is None or buf.shape != (target_h, target_w, 3) or buf.dtype != frame_bgr.dtype:
            buf = np.empty((target_h, target_w, 3), dtype=frame_bgr.dtype)
            self._small = buf
        cv2.resize(frame_bgr, (target_w, target_h), dst=buf, interpolation=cv2.INTER_AREA)
        return buf

    def _to_rgb(self, small_bgr: np.ndarray) -> np.ndarray:
        """BGR -> contiguous uint8 RGB in a reusable buffer (mediapipe wants RGB)."""
        height, width = small_bgr.shape[:2]
        buf = self._rgb
        if buf is None or buf.shape != (height, width, 3):
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._rgb = buf
        cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB, dst=buf)
        return buf

    @staticmethod
    def _to_fingertips(result: Any) -> tuple[Fingertips, ...]:
        """Reduce MediaPipe's 21 landmarks per hand down to thumb and index tips.

        This is where "just fingertips" stops being a rendering choice and
        becomes a contract: the other sixteen landmarks never leave this
        function, so nothing downstream can start depending on knuckles.
        """
        hand_landmarks = getattr(result, "hand_landmarks", None) or []
        handedness = getattr(result, "handedness", None) or []
        out: list[Fingertips] = []
        for position, landmarks in enumerate(hand_landmarks):
            if len(landmarks) <= _LANDMARK_TIPS[-1]:
                logger.debug("Skipping a hand with only %d landmarks", len(landmarks))
                continue
            tips = tuple(
                (_clamp01(landmarks[i].x), _clamp01(landmarks[i].y)) for i in _LANDMARK_TIPS
            )
            label = "Unknown"
            score = 0.0
            if position < len(handedness) and handedness[position]:
                category = handedness[position][0]
                label = str(getattr(category, "category_name", "") or "Unknown")
                score = float(getattr(category, "score", 0.0) or 0.0)
            out.append(Fingertips(tips=tips, handedness=label, score=score))
        return tuple(out)

    # -- teardown ------------------------------------------------------------ #
    def close(self) -> None:
        """Release the native graph. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is None:
            return
        try:
            landmarker.close()
        except Exception:  # noqa: BLE001 - teardown must never propagate
            logger.debug("%s: error while closing landmarker", self.name, exc_info=True)

    def __enter__(self) -> "MediaPipeHandTracker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MediaPipeHandTracker(max_hands={self.max_hands}, width={self.inference_width})"


def create_hand_tracker(
    name: str = "auto",
    *,
    max_hands: int = 2,
    confidence: float = 0.5,
) -> HandTracker:
    """Build a hand tracker, **never raising**.

    ``"auto"`` walks ``mediapipe -> none``.  An explicit backend is tried first
    and, if it cannot be built (no mediapipe, no model, a native library that
    fails to load, or a mediapipe build that :func:`mediapipe_hands_is_safe`
    has found to abort the process), the chain continues to the next one
    rather than propagating — the pipeline must keep streaming whatever
    happens here.
    """
    requested = str(name or "auto").strip().lower()
    if requested not in {"auto", *HAND_BACKENDS}:
        logger.warning("Unknown hand backend %r; falling back to 'auto'", name)
        requested = "auto"

    hands = _clamp_hands(max_hands)
    threshold = _clamp_confidence(confidence)

    if requested == "auto":
        chain = list(HAND_BACKENDS)
    else:
        chain = list(HAND_BACKENDS[HAND_BACKENDS.index(requested) :])

    def _build_mediapipe() -> HandTracker:
        model = find_hand_model()
        if model is None:
            raise ImportError("no hand landmarker model found")
        if not mediapipe_hands_is_safe(model):
            raise ImportError(
                "mediapipe's hand tracker is not safe to build in this process"
            )
        return MediaPipeHandTracker(max_hands=hands, confidence=threshold, model_path=model)

    builders = {
        "mediapipe": _build_mediapipe,
        "none": lambda: NullHandTracker(),
    }

    for backend in chain:
        try:
            tracker = builders[backend]()
        except ImportError as exc:
            logger.warning("Hand backend %r unavailable (%s); trying the next one", backend, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - a backend must never kill the app
            logger.warning("Hand backend %r failed to initialise (%s); trying the next one", backend, exc)
            logger.debug("Hand backend %r traceback", backend, exc_info=True)
            continue
        logger.info("Hand backend: %s (requested %r)", tracker.name, requested)
        return tracker

    # Unreachable in practice: NullHandTracker's constructor cannot fail.  Kept
    # so the function honours its "never raises" contract even if that changes.
    logger.error("All hand backends failed; reporting no hands")
    return NullHandTracker()
