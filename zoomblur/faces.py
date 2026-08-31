"""Face tracking: find one face per frame and report its pose.

Answers one question per frame: *where is the face, and which way is it
facing?*  The answer is a :class:`FacePose` carrying a rotation vector and a
translation vector, from which a mask image can be projected onto the face so
it turns with the head rather than sliding across it.

Two backends implement the :class:`FaceTracker` protocol:

============= ===================================================== ==========
backend id    implementation                                        needs
============= ===================================================== ==========
``mediapipe`` :class:`MediaPipeFaceTracker` — ``tasks.vision.        mediapipe
              FaceLandmarker`` in VIDEO mode, reading a cached      + model
              ``face_landmarker.task``.  Six rigid landmarks are
              fed to ``cv2.solvePnP`` against a canonical face.
``none``      :class:`NullFaceTracker` — reports *no face*.         nothing
============= ===================================================== ==========

Design contract
---------------
* :meth:`FaceTracker.track` returns ``None`` when there is no usable face.
  That is the normal case, not an error.
* :class:`NullFaceTracker` never invents a face.  A fake mask floating in
  frame is indistinguishable from working tracking, and would send someone
  debugging the wrong thing -- the same reasoning ``DECISIONS.md`` D10 gives
  for :class:`~zoomblur.hands.NullHandTracker`.
* :func:`create_face_tracker` never raises; it logs and steps down the chain.
* Only ``numpy``, ``cv2`` and :mod:`zoomblur.segmentation` are imported at
  module scope.  ``mediapipe`` is imported inside the constructor that needs
  it, so this module imports cleanly without it.
* Nothing here ever touches the network.
"""

from __future__ import annotations

import logging
import os
import pathlib
from functools import lru_cache
from dataclasses import dataclass
from typing import Any, Final, Protocol

import cv2
import numpy as np

from zoomblur.segmentation import _validate_bgr  # noqa: PLC0415 - sibling helper, deliberate

logger = logging.getLogger(__name__)

__all__ = [
    "FACE_BACKENDS",
    "ENV_FACE_MODEL",
    "FacePose",
    "FaceTracker",
    "MediaPipeFaceTracker",
    "NullFaceTracker",
    "available_face_backends",
    "create_face_tracker",
    "face_tracking_is_safe",
    "find_face_model",
]

#: Backend identifiers accepted by :func:`create_face_tracker`, in ``auto`` order.
FACE_BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "none")

#: Environment override for the face-landmarker model lookup.
ENV_FACE_MODEL: Final[str] = "ZOOMBLUR_FACE_MODEL"

#: MediaPipe landmark indices used as solvePnP anchors, in the same order as
#: :data:`_MODEL_POINTS`.  Chosen because they are far apart and rigid --
#: unaffected by expression, unlike lips or brows.
_ANCHOR_LANDMARKS: Final[tuple[int, ...]] = (1, 152, 33, 263, 61, 291)

_FACE_MESH_FILE: Final[str] = "canonical_face.npz"


@lru_cache(maxsize=1)
def canonical_face_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(vertices, triangles, silhouette)`` for the canonical face.

    MediaPipe's 468-vertex reference model -- the geometry the landmarker was
    trained against, and the same kind of asset Snap and Meta ship with their
    AR tooling -- in millimetres, nose tip at the origin, rescaled so the outer
    eye corners span exactly 86.6mm.  +x is toward the subject's own right, +y
    up, +z out of the face; "left"/"right" are anatomical, not screen-left, so
    the subject's RIGHT eye (landmark 263) has positive x.  Do not "fix" that.

    ``triangles`` is (898, 3) vertex indices and ``silhouette`` is the ordered
    loop of boundary vertices -- the mesh's outline, which the 3D warp extends
    outward to cover artwork reaching past the face.
    """
    path = pathlib.Path(__file__).with_name("data") / _FACE_MESH_FILE
    with np.load(path) as data:
        return (
            data["vertices"].astype(np.float64),
            data["triangles"].astype(np.int32),
            data["boundary"].astype(np.int32),
        )


#: The six anchor points, pulled from the canonical mesh.  solvePnP pairs these
#: with the detected 2D points *positionally*, so the order matches
#: :data:`_ANCHOR_LANDMARKS` exactly.
_MODEL_POINTS: Final[np.ndarray] = canonical_face_mesh()[0][list(_ANCHOR_LANDMARKS)]

#: Width the frame is downscaled to before inference, aspect preserved.
_INFERENCE_WIDTH: Final[int] = 256

#: Milliseconds attributed to each frame for MediaPipe's VIDEO-mode clock.
_TIMESTAMP_STEP_MS: Final[int] = 33

#: Seconds to wait for the out-of-process safety probe. Chosen for a live
#: frame loop, not for generosity: this can run inline between two frames
#: when the user toggles the mask on, and a long stall freezes their video.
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

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=sys.argv[1]),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
)
landmarker.close()
"""


@dataclass(frozen=True)
class FacePose:
    """One detected face, as a pose plus the anchors the solve was given.

    ``rotation`` is a Rodrigues rotation vector in radians and ``translation``
    is in the millimetre units of :data:`_MODEL_POINTS`; together they are
    what :func:`cv2.projectPoints` needs.  ``anchors`` carries the six
    image-space landmarks the solve used, kept so tests and debugging can see
    the input, and so a future 2D fallback needs no new plumbing.
    """

    rotation: tuple[float, float, float]
    translation: tuple[float, float, float]
    anchors: tuple[tuple[float, float], ...]
    #: All 468 tracked landmarks in image pixels, (468, 2) float32, in the same
    #: vertex order as :func:`canonical_face_mesh`.  ``None`` when the detector
    #: returned fewer points than the canonical mesh has vertices -- the 3D
    #: warp then has nothing to warp onto and the flat placement is used.
    mesh: "np.ndarray | None" = None


class FaceTracker(Protocol):
    """What the pipeline needs from a face tracker."""

    def track(self, frame_bgr: np.ndarray) -> "FacePose | None":
        """Return the detected face's pose, or ``None`` when there is none."""
        ...

    def close(self) -> None:
        """Release any native handles.  Must be safe to call twice."""
        ...


class NullFaceTracker:
    """A tracker that finds nothing.  Always available, needs no model.

    It has no ``fake`` mode on purpose: an invented pose would put a mask on
    a face that is not there, which looks exactly like working tracking.
    """

    name: str = "none"

    def __init__(self) -> None:
        self._closed = False

    def track(self, frame_bgr: np.ndarray) -> "FacePose | None":
        _validate_bgr(frame_bgr)
        return None

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "NullFaceTracker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "NullFaceTracker()"


def find_face_model() -> pathlib.Path | None:
    """Return a cached MediaPipe ``face_landmarker.task``, if one exists.

    Reuses :mod:`zoomblur.segmentation`'s finder rather than duplicating its
    env-override, unreadable-directory and sort-order handling -- the same
    deliberate reuse :func:`zoomblur.hands.find_hand_model` makes.
    """
    from zoomblur.segmentation import _find_model  # noqa: PLC0415 - sibling helper

    return _find_model(ENV_FACE_MODEL, ".task", ("face",))


def _camera_matrix(width: int, height: int) -> np.ndarray:
    """Intrinsics for an uncalibrated webcam.

    Focal length is approximated by the image width and the principal point
    is placed at the image centre.  That is the standard rough guess, and it
    is fine here because the mask only has to look right, not to measure
    anything: an error in focal length changes the apparent depth of the
    solve, not whether the mask follows the face.
    """
    return np.array(
        [[float(width), 0.0, width / 2.0],
         [0.0, float(width), height / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


class MediaPipeFaceTracker:
    """MediaPipe ``FaceLandmarker`` in VIDEO mode, reduced to one pose.

    Needs a ``face_landmarker.task`` already on disk; nothing is downloaded.

    Raises
    ------
    ImportError
        If ``mediapipe`` is not installed, no model file can be found, or the
        landmarker cannot be constructed.  Note that on some mediapipe builds
        a graph aborts the *process* rather than raising -- see
        :func:`face_tracking_is_safe`, which is why nothing constructs this
        class without probing first.
    """

    name: str = "mediapipe"

    def __init__(
        self,
        *,
        model_path: "str | os.PathLike[str] | None" = None,
        inference_width: int = _INFERENCE_WIDTH,
    ) -> None:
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

        model = pathlib.Path(model_path).expanduser() if model_path is not None else find_face_model()
        if model is None or not model.is_file():
            from zoomblur.segmentation import cache_dir  # noqa: PLC0415

            raise ImportError(
                "no face landmarker model found; put face_landmarker.task in "
                f"{cache_dir()} or point {ENV_FACE_MODEL} at one"
            )
        self.model_path = model
        self._landmarker = self._build(model)
        logger.info("Face tracker: mediapipe (%s)", model.name)

    def _build(self, model: pathlib.Path) -> Any:
        from mediapipe.tasks import python as mp_python  # noqa: PLC0415
        from mediapipe.tasks.python import vision  # noqa: PLC0415

        return vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )

    def track(self, frame_bgr: np.ndarray) -> "FacePose | None":
        width, height = _validate_bgr(frame_bgr)
        if self._landmarker is None:
            return None
        small = self._downscaled(frame_bgr)
        rgb = self._to_rgb(small)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # A frame counter, not a wall clock: VIDEO mode rejects a timestamp
        # that does not strictly increase, and a wall clock can repeat.
        self._frame_index += 1
        result = self._landmarker.detect_for_video(
            image, self._frame_index * _TIMESTAMP_STEP_MS
        )
        return self._to_pose(result, width, height)

    @staticmethod
    def _to_pose(result: Any, width: int, height: int) -> "FacePose | None":
        """Solve the head pose from six rigid landmarks.

        The landmarks arrive normalized to the *inference* image, and because
        the downscale preserves aspect ratio they are equally valid against
        the full frame -- so they are scaled by the full frame's size here,
        which is the size the camera matrix is built for.
        """
        faces = getattr(result, "face_landmarks", None) or []
        if not faces:
            return None
        landmarks = faces[0]
        if len(landmarks) <= max(_ANCHOR_LANDMARKS):
            logger.debug("Skipping a face with only %d landmarks", len(landmarks))
            return None

        image_points = np.array(
            [
                (landmarks[i].x * width, landmarks[i].y * height)
                for i in _ANCHOR_LANDMARKS
            ],
            dtype=np.float64,
        )
        ok, rvec, tvec = cv2.solvePnP(
            _MODEL_POINTS,
            image_points,
            _camera_matrix(width, height),
            np.zeros((4, 1), dtype=np.float64),
            # SQPNP, not ITERATIVE.  ITERATIVE is a local refinement with no
            # initial guess, and on a model with real depth it happily settles
            # into the mirrored solution -- the face reconstructed *behind* the
            # camera, at a lower reprojection error than the true pose.  SQPNP
            # is a global solver; on the canonical model it is both correct and
            # measurably more accurate than ITERATIVE ever was on the old one.
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok:
            # No pose, no mask, no guess.
            logger.debug("solvePnP did not converge for this frame")
            return None
        if float(tvec.reshape(3)[2]) <= 0.0:
            # A face behind the camera is a solver artefact, not a face.
            logger.debug("Rejecting a pose solved behind the camera")
            return None
        vertex_count = len(canonical_face_mesh()[0])
        mesh = None
        if len(landmarks) >= vertex_count:
            mesh = np.array(
                [(p.x * width, p.y * height) for p in landmarks[:vertex_count]],
                dtype=np.float32,
            )
        return FacePose(
            rotation=tuple(float(v) for v in rvec.reshape(3)),
            translation=tuple(float(v) for v in tvec.reshape(3)),
            anchors=tuple((float(x), float(y)) for x, y in image_points),
            mesh=mesh,
        )

    def _downscaled(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize to ``inference_width`` into a reusable buffer, keeping aspect."""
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
        height, width = small_bgr.shape[:2]
        buf = self._rgb
        if buf is None or buf.shape != (height, width, 3):
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._rgb = buf
        cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB, dst=buf)
        return buf

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is None:
            return
        try:
            landmarker.close()
        except Exception:  # noqa: BLE001 - teardown must never propagate
            logger.debug("%s: error while closing the landmarker", self.name, exc_info=True)

    def __enter__(self) -> "MediaPipeFaceTracker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def face_tracking_is_safe(model: "os.PathLike[str] | str", *, force: bool = False) -> bool:
    """Return ``True`` if building a FaceLandmarker in *this* process is safe.

    MediaPipe's graph aborts the entire process on some builds — observed on
    macOS with mediapipe 1.0.1, where the palm detector's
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
            "Cannot probe mediapipe's face tracker: no sys.executable to spawn "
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
            "The mediapipe face tracker probe could not complete within %.0fs "
            "(machine may be under load); assuming unsafe for now — face "
            "tracking will report no face.  Call face_tracking_is_safe(..., "
            "force=True) to re-probe",
            _PROBE_TIMEOUT_S,
        )
        _probe_result = False
        return _probe_result
    except OSError as exc:
        # Also transient/environmental (e.g. a temporarily unspawnable
        # interpreter), not evidence that mediapipe itself crashes.
        logger.warning(
            "The mediapipe face tracker probe could not run (%s); assuming "
            "unsafe for now — face tracking will report no face.  Call "
            "face_tracking_is_safe(..., force=True) to re-probe",
            exc,
        )
        _probe_result = False
        return _probe_result

    if completed.returncode != 0:
        # Definitive: the child actually ran and did not exit cleanly — this
        # is the real crash signal, not a "try again" situation.
        logger.warning(
            "mediapipe's face tracker crashes this Python build (exit %s); "
            "face tracking will report no face",
            completed.returncode,
        )
        _probe_result = False
    else:
        _probe_result = True
    return _probe_result


def available_face_backends(*, deep: bool = False) -> list[str]:
    """Return the face backends that look usable *right now*, in ``auto`` order.

    A cheap probe for ``--check``: asks :mod:`importlib` whether ``mediapipe``
    exists and looks on disk for a model, without importing mediapipe (which
    costs hundreds of milliseconds loading native libraries).  ``mediapipe`` is
    listed only when both halves are present, because advertising a backend that
    then fails to build is worse than not advertising it at all.

    With ``deep=True``, also runs :func:`face_tracking_is_safe` (an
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
    model = find_face_model() if installed else None
    if installed and model is not None and (not deep or face_tracking_is_safe(model)):
        found.append("mediapipe")
    found.append("none")
    return found


def create_face_tracker(name: str = "auto") -> FaceTracker:
    """Build a face tracker, **never raising**.

    ``"auto"`` walks ``mediapipe -> none``.  An explicit backend is tried first
    and, if it cannot be built (no mediapipe, no model, a native library that
    fails to load, or a mediapipe build that :func:`face_tracking_is_safe`
    has found to abort the process), the chain continues to the next one
    rather than propagating — the pipeline must keep streaming whatever
    happens here.
    """
    requested = str(name or "auto").strip().lower()
    if requested not in {"auto", *FACE_BACKENDS}:
        logger.warning("Unknown face backend %r; falling back to 'auto'", name)
        requested = "auto"

    if requested == "auto":
        chain = list(FACE_BACKENDS)
    else:
        chain = list(FACE_BACKENDS[FACE_BACKENDS.index(requested) :])

    def _build_mediapipe() -> FaceTracker:
        model = find_face_model()
        if model is None:
            raise ImportError("no face landmarker model found")
        if not face_tracking_is_safe(model):
            raise ImportError(
                "mediapipe's face tracker is not safe to build in this process"
            )
        return MediaPipeFaceTracker(model_path=model)

    builders = {
        "mediapipe": _build_mediapipe,
        "none": lambda: NullFaceTracker(),
    }

    for backend in chain:
        try:
            tracker = builders[backend]()
        except ImportError as exc:
            logger.warning("Face backend %r unavailable (%s); trying the next one", backend, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - a backend must never kill the app
            logger.warning("Face backend %r failed to initialise (%s); trying the next one", backend, exc)
            logger.debug("Face backend %r traceback", backend, exc_info=True)
            continue
        logger.info("Face backend: %s (requested %r)", tracker.name, requested)
        return tracker

    # Unreachable in practice: NullFaceTracker's constructor cannot fail.  Kept
    # so the function honours its "never raises" contract even if that changes.
    logger.error("All face backends failed; reporting no face")
    return NullFaceTracker()
