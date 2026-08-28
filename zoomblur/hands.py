"""Fingertip tracking: find hands in a frame, report five tips each.

This module answers exactly one question per frame: *where are the fingertips?*
The answer is a tuple of :class:`Fingertips`, one per detected hand, each
carrying five ``(x, y)`` pairs **normalized to the frame** in ``[0, 1]`` and
ordered thumb -> pinky.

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
* Exactly five tips per hand, always, ordered thumb -> pinky.  The 21 -> 5
  reduction happens at this boundary so nothing downstream can start depending
  on knuckles.
* :func:`create_hand_tracker` never raises; it logs and steps down the chain.
* Only ``numpy`` and ``cv2`` are imported at module scope.  ``mediapipe`` is
  imported inside the constructor that needs it, so this module imports cleanly
  on a machine without it.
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
    "MIDDLE",
    "RING",
    "PINKY",
    "available_hand_backends",
    "create_hand_tracker",
    "find_hand_model",
]

#: Backend identifiers accepted by :func:`create_hand_tracker`, in ``auto`` order.
HAND_BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "none")

#: Environment override for the hand-landmarker model lookup.
ENV_HAND_MODEL: Final[str] = "ZOOMBLUR_HAND_MODEL"

#: MediaPipe hand-landmark indices of the five fingertips, thumb -> pinky.
_LANDMARK_TIPS: Final[tuple[int, ...]] = (4, 8, 12, 16, 20)

#: Indices into :attr:`Fingertips.tips`.
THUMB: Final[int] = 0
INDEX: Final[int] = 1
MIDDLE: Final[int] = 2
RING: Final[int] = 3
PINKY: Final[int] = 4

_MIN_HANDS: Final[int] = 1
_MAX_HANDS: Final[int] = 4

#: Width the frame is downscaled to before inference; aspect ratio is preserved
#: so MediaPipe's normalized output is equally valid against the full frame.
_INFERENCE_WIDTH: Final[int] = 256

#: Milliseconds attributed to each frame for MediaPipe's VIDEO-mode clock.
_TIMESTAMP_STEP_MS: Final[int] = 33


def _validate_bgr(frame_bgr: np.ndarray) -> tuple[int, int]:
    """Check a BGR frame and return its ``(width, height)``."""
    if not isinstance(frame_bgr, np.ndarray):
        raise ValueError(f"frame_bgr must be a numpy array; got {type(frame_bgr).__name__}")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr must be HxWx3 BGR; got shape {frame_bgr.shape}")
    width, height = int(frame_bgr.shape[1]), int(frame_bgr.shape[0])
    if width <= 0 or height <= 0:
        raise ValueError(f"frame_bgr must be non-empty; got shape {frame_bgr.shape}")
    return width, height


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


def available_hand_backends() -> list[str]:
    """Return the hand backends that look usable *right now*, in ``auto`` order.

    A cheap probe for ``--check``: asks :mod:`importlib` whether ``mediapipe``
    exists and looks on disk for a model, without importing mediapipe (which
    costs hundreds of milliseconds loading native libraries).  ``mediapipe`` is
    listed only when both halves are present, because advertising a backend that
    then fails to build is worse than not advertising it at all.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    found: list[str] = []
    try:
        installed = importlib.util.find_spec("mediapipe") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken/namespace package
        installed = False
    if installed and find_hand_model() is not None:
        found.append("mediapipe")
    found.append("none")
    return found


@dataclass(frozen=True)
class Fingertips:
    """The five fingertips of one detected hand, normalized to the frame.

    ``tips`` is always length 5 and ordered thumb -> pinky; index it with the
    module's :data:`THUMB` / :data:`INDEX` / :data:`MIDDLE` / :data:`RING` /
    :data:`PINKY` constants rather than raw numbers.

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

    def __init__(self, *, fake: bool = False, max_hands: int = 2) -> None:
        self.fake = bool(fake)
        self.max_hands = _clamp_hands(max_hands)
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
        tips = tuple(
            (_clamp01(cx + 0.04 * (i - 2)), _clamp01(cy - 0.03 * abs(i - 2)))
            for i in range(5)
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
        If ``mediapipe`` is not installed, no model file is found, or the
        landmarker cannot be constructed. :func:`create_hand_tracker` treats
        this as "step down the chain".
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
        if self._landmarker is None:  # pragma: no cover - closed tracker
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
        """Reduce MediaPipe's 21 landmarks per hand down to the five fingertips.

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
