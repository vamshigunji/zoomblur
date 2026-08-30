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

#: The same six points on a canonical face, in millimetres, nose tip at the
#: origin.  +x is the subject's right, +y is up, +z is out of the face.
#: solvePnP pairs these with the detected 2D points *positionally*, so this
#: array's order must match :data:`_ANCHOR_LANDMARKS` exactly.
_MODEL_POINTS: Final[np.ndarray] = np.array(
    [
        (0.0, 0.0, 0.0),        # 1   nose tip
        (0.0, -63.6, -12.5),    # 152 chin
        (-43.3, 32.7, -26.0),   # 33  left eye, outer corner
        (43.3, 32.7, -26.0),    # 263 right eye, outer corner
        (-28.9, -28.9, -24.1),  # 61  mouth, left corner
        (28.9, -28.9, -24.1),   # 291 mouth, right corner
    ],
    dtype=np.float64,
)

#: Width the frame is downscaled to before inference, aspect preserved.
_INFERENCE_WIDTH: Final[int] = 256

#: Milliseconds attributed to each frame for MediaPipe's VIDEO-mode clock.
_TIMESTAMP_STEP_MS: Final[int] = 33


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
    score: float = 0.0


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
        if self._landmarker is None:  # pragma: no cover - closed tracker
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
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            # No pose, no mask, no guess.
            logger.debug("solvePnP did not converge for this frame")
            return None
        return FacePose(
            rotation=tuple(float(v) for v in rvec.reshape(3)),
            translation=tuple(float(v) for v in tvec.reshape(3)),
            anchors=tuple((float(x), float(y)) for x, y in image_points),
            score=1.0,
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
