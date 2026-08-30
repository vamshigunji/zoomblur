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
