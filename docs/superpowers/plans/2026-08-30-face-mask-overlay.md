# Face Tracking and 3D Mask Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect one face per frame and warp a mask PNG onto it with full head pose, drawn in the local preview only.

**Architecture:** A new `zoomblur/faces.py` mirroring the proven shape of `zoomblur/hands.py` (protocol + real backend + null backend + never-raising probe-gated factory), emitting a `FacePose` derived by `cv2.solvePnP`. `zoomblur/overlay.py` gains asset loading and a `cv2.projectPoints` → `warpPerspective` mask draw. `Pipeline` gains a `face` stage publishing `Pipeline.face_pose`, exactly as `track` publishes `fingertips`.

**Tech Stack:** Python 3.11+, numpy, opencv-python (`cv2`), mediapipe 0.10.35 (pinned `<1.0`), pytest.

**Spec:** `docs/superpowers/specs/2026-08-30-face-mask-overlay-design.md`

## Global Constraints

- Python 3.11+; `from __future__ import annotations` at the top of every module.
- **The suite must pass with no camera, no display server and no mediapipe.** Never import mediapipe at module scope; fake it via `sys.modules` in tests.
- **Nothing in library code downloads anything.** Only `setup.sh`/`setup.ps1` fetch models.
- `create_face_tracker()` **never raises**, matching `create_hand_tracker()`.
- **A face-tracking fault must never stop the camera.** `_face_quietly` must NOT route failures through `_log_frame_failure` — that path drives `_MAX_CONSECUTIVE_FAILURES` and would abort the pipeline after 60 frames.
- **The frame sent to `sink.send()` stays byte-identical** whether face tracking is on or off. `pipeline.py` and `vcam.py` must never reference `draw_face_mask` or any overlay symbol.
- `NullFaceTracker` reports **`None`**, never a fake face — same reasoning as `NullHandTracker` in `DECISIONS.md` D10.
- **No third-party artwork enters this repository.** The default mask is drawn in code.
- `config.py` stays **stdlib-only**.
- House style: docstrings explain *why*; `Final`-typed constants; `# noqa: BLE001` on deliberate broad excepts; `# noqa: PLC0415` on deliberately-lazy imports.
- Run tests with `.venv/bin/python -m pytest` from the project root. **Baseline: 380 passed, 1 skipped.**

---

### Task 1: `faces.py` core — `FacePose`, protocol, null backend, model discovery

**Files:**
- Create: `zoomblur/faces.py`
- Test: `tests/test_faces.py`

**Interfaces:**
- Consumes: `zoomblur.segmentation._find_model`, `zoomblur.segmentation.cache_dir` (both already reused this way by `hands.py:156`)
- Produces:
  - `FacePose(rotation, translation, anchors, score)` — frozen dataclass
  - `FaceTracker` — Protocol: `track(frame_bgr) -> FacePose | None`, `close() -> None`
  - `NullFaceTracker()` with `.name == "none"`
  - `FACE_BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "none")`
  - `ENV_FACE_MODEL: Final[str] = "ZOOMBLUR_FACE_MODEL"`
  - `find_face_model() -> pathlib.Path | None`
  - `_ANCHOR_LANDMARKS: Final[tuple[int, ...]] = (1, 152, 33, 263, 61, 291)`
  - `_MODEL_POINTS: Final[np.ndarray]` — 6×3 float64

- [ ] **Step 1: Write the failing tests**

Create `tests/test_faces.py`:

```python
"""Tests for :mod:`zoomblur.faces`.

Nothing here imports ``mediapipe``; the adapter tests install a fake into
``sys.modules`` exactly as ``tests/test_hands.py`` does, so the suite runs on
a machine that has never installed it.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import make_frame
from zoomblur.faces import (
    _ANCHOR_LANDMARKS,
    _MODEL_POINTS,
    FACE_BACKENDS,
    FacePose,
    NullFaceTracker,
)


def test_facepose_is_frozen() -> None:
    pose = FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 500.0),
                    anchors=((0.5, 0.5),) * 6, score=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pose.score = 0.1  # type: ignore[misc]


def test_anchor_landmarks_and_model_points_line_up() -> None:
    """solvePnP pairs them positionally; a length mismatch is a silent misfit."""
    assert len(_ANCHOR_LANDMARKS) == len(_MODEL_POINTS) == 6
    assert _MODEL_POINTS.shape == (6, 3)
    assert _MODEL_POINTS.dtype == np.float64


def test_model_points_are_a_plausible_face() -> None:
    """Guards a transcription slip in the canonical coordinates: the eyes must
    be above the mouth, and left/right must straddle the midline."""
    nose, chin, eye_l, eye_r, mouth_l, mouth_r = _MODEL_POINTS
    assert eye_l[0] < 0 < eye_r[0], "eye corners must straddle the midline"
    assert mouth_l[0] < 0 < mouth_r[0], "mouth corners must straddle the midline"
    assert eye_l[1] > mouth_l[1] > chin[1], "eyes above mouth above chin"


def test_null_tracker_reports_no_face() -> None:
    """A missing model must look like 'no face', never like a fake one."""
    with NullFaceTracker() as tracker:
        assert tracker.track(make_frame(96, 64)) is None


def test_null_tracker_rejects_a_frame_that_is_not_bgr() -> None:
    tracker = NullFaceTracker()
    with pytest.raises(ValueError):
        tracker.track(np.zeros((64, 96), dtype=np.uint8))
    tracker.close()


def test_null_tracker_close_is_idempotent() -> None:
    tracker = NullFaceTracker()
    tracker.close()
    tracker.close()
    assert tracker._closed is True


def test_face_backends_lists_none_last() -> None:
    assert FACE_BACKENDS[-1] == "none"


def test_find_face_model_returns_none_when_the_cache_is_empty(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import find_face_model

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_FACE_MODEL", raising=False)
    assert find_face_model() is None


def test_find_face_model_picks_up_a_cached_task_file(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import find_face_model

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"not a real model, but a real file")
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_FACE_MODEL", raising=False)
    assert find_face_model() == model


def test_the_env_override_wins_over_the_cache(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import find_face_model

    (tmp_path / "face_landmarker.task").write_bytes(b"cached")
    explicit = tmp_path / "elsewhere.task"
    explicit.write_bytes(b"explicit")
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZOOMBLUR_FACE_MODEL", str(explicit))
    assert find_face_model() == explicit
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'zoomblur.faces'`

- [ ] **Step 3: Write the minimal implementation**

Create `zoomblur/faces.py`:

```python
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q`
Expected: PASS

Then the full suite: `.venv/bin/python -m pytest -q`. Baseline is 380 passed, 1 skipped; expect it to rise by the number of tests you added. Report the figure rather than matching a predicted one — earlier plans in this repo quoted counts that were stale by the time they ran.

⚠️ **`find_face_model` and `find_hand_model` both glob `*.task` in the same cache directory.** The `prefer` tokens (`("face",)` vs `("hand",)`) are what separate them. Add this test to `tests/test_faces.py` before moving on, and verify it fails if you change `("face",)` to `("hand",)`:

```python
def test_face_and_hand_models_do_not_collide_in_one_cache(tmp_path, monkeypatch) -> None:
    """Both models are .task files in the same directory; only the prefer
    token distinguishes them."""
    from zoomblur.faces import find_face_model
    from zoomblur.hands import find_hand_model

    (tmp_path / "face_landmarker.task").write_bytes(b"face")
    (tmp_path / "hand_landmarker.task").write_bytes(b"hand")
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_FACE_MODEL", raising=False)
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)

    assert find_face_model().name == "face_landmarker.task"
    assert find_hand_model().name == "hand_landmarker.task"
```

- [ ] **Step 5: Commit**

```bash
git add zoomblur/faces.py tests/test_faces.py
git commit -m "feat(faces): add FacePose, FaceTracker protocol and NullFaceTracker"
```

---

### Task 2: `MediaPipeFaceTracker` — landmarks to pose via `solvePnP`

**Files:**
- Modify: `zoomblur/faces.py`
- Test: `tests/test_faces.py` (append)

**Interfaces:**
- Consumes: `FacePose`, `_ANCHOR_LANDMARKS`, `_MODEL_POINTS`, `_INFERENCE_WIDTH`, `_TIMESTAMP_STEP_MS`, `find_face_model`, `_validate_bgr`
- Produces: `MediaPipeFaceTracker(*, model_path=None, inference_width=_INFERENCE_WIDTH)` with `.name == "mediapipe"`, raising `ImportError` when mediapipe or the model is missing; and `_camera_matrix(width, height) -> np.ndarray`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_faces.py`. The fake-mediapipe helper mirrors `tests/test_hands.py`'s — read that file's `_install_fake_mediapipe` first and follow its structure, including rejecting unknown keyword arguments so a typo in the real call fails here rather than only against real mediapipe:

```python
class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x, self.y, self.z = x, y, z


class _FakeFaceResult:
    def __init__(self, face_landmarks) -> None:
        self.face_landmarks = face_landmarks


class _FakeFaceLandmarker:
    def __init__(self, result) -> None:
        self.result = result
        self.timestamps: list[int] = []
        self.closed = 0

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(int(timestamp_ms))
        return self.result

    def close(self) -> None:
        self.closed += 1


def _install_fake_mediapipe_face(monkeypatch, result, box) -> None:
    """Minimal fake mediapipe exposing only what MediaPipeFaceTracker touches."""
    import sys
    import types

    landmarker = _FakeFaceLandmarker(result)
    box.append(landmarker)

    vision = types.ModuleType("mediapipe.tasks.python.vision")

    class _RunningMode:
        VIDEO = "video"

    class _FaceLandmarkerOptions:
        _FIELDS = frozenset({
            "base_options", "running_mode", "num_faces",
            "min_face_detection_confidence", "min_face_presence_confidence",
            "min_tracking_confidence", "output_face_blendshapes",
            "output_facial_transformation_matrixes", "result_callback",
        })

        def __init__(self, **kwargs):
            unknown = set(kwargs) - self._FIELDS
            if unknown:
                raise TypeError(f"unexpected keyword argument(s): {sorted(unknown)}")
            self.kwargs = kwargs

    class _FaceLandmarker:
        @staticmethod
        def create_from_options(options):
            landmarker.options = options
            return landmarker

    vision.RunningMode = _RunningMode
    vision.FaceLandmarkerOptions = _FaceLandmarkerOptions
    vision.FaceLandmarker = _FaceLandmarker

    mp_python = types.ModuleType("mediapipe.tasks.python")

    class _BaseOptions:
        def __init__(self, model_asset_path=None):
            self.model_asset_path = model_asset_path

    mp_python.BaseOptions = _BaseOptions
    mp_python.vision = vision

    tasks = types.ModuleType("mediapipe.tasks")
    tasks.python = mp_python

    mp = types.ModuleType("mediapipe")

    class _ImageFormat:
        SRGB = "srgb"

    class _Image:
        def __init__(self, image_format=None, data=None):
            self.image_format, self.data = image_format, data

    mp.ImageFormat = _ImageFormat
    mp.Image = _Image
    mp.tasks = tasks

    for name, mod in (
        ("mediapipe", mp),
        ("mediapipe.tasks", tasks),
        ("mediapipe.tasks.python", mp_python),
        ("mediapipe.tasks.python.vision", vision),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def _landmarks_for_pose(rvec, tvec, width=640, height=480):
    """Project the canonical model at a known pose, then hand those back as
    normalized landmarks -- so a correct solve must recover (rvec, tvec)."""
    import cv2
    from zoomblur.faces import _ANCHOR_LANDMARKS, _MODEL_POINTS, _camera_matrix

    pts, _ = cv2.projectPoints(
        _MODEL_POINTS, np.asarray(rvec, dtype=np.float64),
        np.asarray(tvec, dtype=np.float64),
        _camera_matrix(width, height), np.zeros((4, 1)),
    )
    pts = pts.reshape(-1, 2)
    landmarks = [_FakeLandmark(0.0, 0.0) for _ in range(max(_ANCHOR_LANDMARKS) + 1)]
    for slot, index in enumerate(_ANCHOR_LANDMARKS):
        landmarks[index] = _FakeLandmark(pts[slot][0] / width, pts[slot][1] / height)
    return landmarks


def test_solvepnp_recovers_a_known_pose(tmp_path, monkeypatch) -> None:
    """THE test for this task: project the canonical face at a known rotation,
    feed the projection back, and require the solve to return that rotation.
    A mask that is merely 'somewhere on the face' would pass a weaker test.
    """
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    truth_r = (0.0, 0.35, 0.0)   # yawed right
    truth_t = (0.0, 0.0, 600.0)
    box: list = []
    _install_fake_mediapipe_face(
        monkeypatch,
        _FakeFaceResult([_landmarks_for_pose(truth_r, truth_t)]),
        box,
    )

    tracker = MediaPipeFaceTracker(model_path=model)
    pose = tracker.track(make_frame(640, 480))
    tracker.close()

    assert pose is not None
    assert pose.rotation == pytest.approx(truth_r, abs=0.05)
    assert pose.translation == pytest.approx(truth_t, rel=0.05)
    assert len(pose.anchors) == len(_ANCHOR_LANDMARKS)


def test_no_face_detected_reports_none(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe_face(monkeypatch, _FakeFaceResult([]), box)

    tracker = MediaPipeFaceTracker(model_path=model)
    assert tracker.track(make_frame(96, 64)) is None
    tracker.close()


def test_a_truncated_landmark_list_reports_none(tmp_path, monkeypatch) -> None:
    """Fewer landmarks than the highest anchor index must be dropped, never
    indexed off the end."""
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe_face(
        monkeypatch, _FakeFaceResult([[_FakeLandmark(0.5, 0.5)] * 10]), box
    )

    tracker = MediaPipeFaceTracker(model_path=model)
    assert tracker.track(make_frame(96, 64)) is None
    tracker.close()


def test_timestamps_strictly_increase(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe_face(
        monkeypatch,
        _FakeFaceResult([_landmarks_for_pose((0.0, 0.0, 0.0), (0.0, 0.0, 600.0))]),
        box,
    )

    tracker = MediaPipeFaceTracker(model_path=model)
    frame = make_frame(640, 480)
    for _ in range(5):
        tracker.track(frame)
    tracker.close()

    stamps = box[0].timestamps
    assert len(stamps) == 5
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def test_raises_importerror_without_a_model(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import MediaPipeFaceTracker

    box: list = []
    _install_fake_mediapipe_face(monkeypatch, _FakeFaceResult([]), box)
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_FACE_MODEL", raising=False)

    with pytest.raises(ImportError):
        MediaPipeFaceTracker()


def test_close_is_idempotent_and_releases_the_handle(tmp_path, monkeypatch) -> None:
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe_face(monkeypatch, _FakeFaceResult([]), box)

    tracker = MediaPipeFaceTracker(model_path=model)
    tracker.close()
    tracker.close()
    assert box[0].closed == 1


def test_camera_matrix_uses_width_as_focal_and_centres_the_principal_point() -> None:
    from zoomblur.faces import _camera_matrix

    k = _camera_matrix(640, 480)
    assert k[0, 0] == k[1, 1] == 640.0
    assert (k[0, 2], k[1, 2]) == (320.0, 240.0)
    assert k[2, 2] == 1.0
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q -k "solvepnp or camera_matrix or timestamps"`
Expected: FAIL — `ImportError: cannot import name 'MediaPipeFaceTracker'`

- [ ] **Step 3: Write the implementation**

Append to `zoomblur/faces.py`:

```python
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
```

⚠️ **Note the post-close guard returns `None`, not a raised assertion.** The hand tracker originally used `assert self._landmarker is not None` here; review rejected it, because `python -O` strips asserts and the call then dies on `AttributeError` inside a freed native graph. Add a test that `track()` after `close()` returns `None`.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q`
Expected: PASS. Report the full-suite figure.

- [ ] **Step 5: Verify the pose test actually bites**

Break the solve deliberately and confirm the round-trip test fails:

```bash
# In _to_pose, replace the rotation with a fixed zero vector:
#     rotation=(0.0, 0.0, 0.0),
.venv/bin/python -m pytest tests/test_faces.py -q -k solvepnp   # expect FAIL
# restore, then:
.venv/bin/python -m pytest tests/test_faces.py -q -k solvepnp   # expect PASS
```

Report both outcomes. A pose test that passes on a hardcoded rotation is worthless, and this project has produced seven tests that passed while proving nothing.

- [ ] **Step 6: Commit**

```bash
git add zoomblur/faces.py tests/test_faces.py
git commit -m "feat(faces): solve head pose from six rigid landmarks with solvePnP"
```

---

### Task 3: The crash probe and `create_face_tracker`

**Files:**
- Modify: `zoomblur/faces.py`
- Test: `tests/test_faces.py` (append)

**Interfaces:**
- Produces: `face_tracking_is_safe(model, *, force=False) -> bool`, `available_face_backends(*, deep=False) -> list[str]`, `create_face_tracker(name="auto") -> FaceTracker`

This mirrors `zoomblur/hands.py:168-278` and `:523-...` almost exactly. **Read those first and follow them**; the differences are only the model finder, the probe source and the class names.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_faces.py`:

```python
@pytest.fixture
def _reset_face_probe():
    import zoomblur.faces as faces_module

    faces_module._probe_result = None
    yield
    faces_module._probe_result = None


def test_probe_reports_safe_on_a_clean_exit(monkeypatch, _reset_face_probe, tmp_path) -> None:
    import subprocess
    import zoomblur.faces as faces_module

    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, b"", b""),
    )
    assert faces_module.face_tracking_is_safe(tmp_path / "m.task") is True


def test_probe_reports_unsafe_on_sigabrt(monkeypatch, _reset_face_probe, tmp_path) -> None:
    """-6 is SIGABRT, the real-world case: a native LOG(FATAL). A `> 0` check
    instead of `!= 0` would call this safe."""
    import subprocess
    import zoomblur.faces as faces_module

    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], -6, b"", b""),
    )
    assert faces_module.face_tracking_is_safe(tmp_path / "m.task") is False


def test_probe_survives_a_timeout(monkeypatch, _reset_face_probe, tmp_path) -> None:
    import subprocess
    import zoomblur.faces as faces_module

    def _timeout(*a, **k):
        raise subprocess.TimeoutExpired(cmd="probe", timeout=5.0)

    monkeypatch.setattr(subprocess, "run", _timeout)
    assert faces_module.face_tracking_is_safe(tmp_path / "m.task") is False


def test_probe_survives_an_oserror(monkeypatch, _reset_face_probe, tmp_path) -> None:
    import subprocess
    import zoomblur.faces as faces_module

    def _boom(*a, **k):
        raise OSError("cannot spawn")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert faces_module.face_tracking_is_safe(tmp_path / "m.task") is False


def test_probe_result_is_cached_and_force_re_probes(monkeypatch, _reset_face_probe, tmp_path) -> None:
    import subprocess
    import zoomblur.faces as faces_module

    calls = {"n": 0}

    def _counting(*a, **k):
        calls["n"] += 1
        return subprocess.CompletedProcess(a[0], 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _counting)
    faces_module.face_tracking_is_safe(tmp_path / "m.task")
    faces_module.face_tracking_is_safe(tmp_path / "m.task")
    assert calls["n"] == 1, "the probe should be cached"
    faces_module.face_tracking_is_safe(tmp_path / "m.task", force=True)
    assert calls["n"] == 2, "force=True should re-probe"


def test_factory_falls_back_to_null_when_the_probe_says_unsafe(
    monkeypatch, _reset_face_probe, tmp_path
) -> None:
    """The regression test for the whole crash class. A raising mock is not
    enough: create_face_tracker's chain wraps builders in a broad except, so a
    mock that raises would be absorbed and the test would pass for the wrong
    reason. Count constructions instead."""
    import zoomblur.faces as faces_module
    from zoomblur.faces import NullFaceTracker, create_face_tracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    monkeypatch.setattr(faces_module, "find_face_model", lambda: model)
    monkeypatch.setattr(faces_module, "face_tracking_is_safe", lambda *a, **k: False)

    calls = {"n": 0}

    def _record(**_kwargs):
        calls["n"] += 1
        raise AssertionError("MediaPipeFaceTracker must not be constructed when unsafe")

    monkeypatch.setattr(faces_module, "MediaPipeFaceTracker", _record)

    tracker = create_face_tracker("mediapipe")
    assert calls["n"] == 0, "the probe gate was bypassed"
    assert isinstance(tracker, NullFaceTracker)


def test_factory_never_raises(monkeypatch, _reset_face_probe) -> None:
    import zoomblur.faces as faces_module
    from zoomblur.faces import NullFaceTracker, create_face_tracker

    def _explode(**_kwargs):
        raise RuntimeError("native library exploded")

    monkeypatch.setattr(faces_module, "MediaPipeFaceTracker", _explode)
    assert isinstance(create_face_tracker("auto"), NullFaceTracker)


def test_available_face_backends_default_does_not_probe(monkeypatch, tmp_path) -> None:
    import zoomblur.faces as faces_module

    monkeypatch.setattr(faces_module, "find_face_model", lambda: tmp_path / "m.task")

    def _must_not_run(*a, **k):
        raise AssertionError("the cheap path must not spawn a probe")

    monkeypatch.setattr(faces_module, "face_tracking_is_safe", _must_not_run)
    assert faces_module.available_face_backends()[-1] == "none"
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q -k "probe or factory or available_face"`
Expected: FAIL — `AttributeError: module 'zoomblur.faces' has no attribute 'face_tracking_is_safe'`

- [ ] **Step 3: Write the implementation**

Add to `zoomblur/faces.py`, near the other constants:

```python
#: Seconds to wait for the out-of-process safety probe. Chosen for a live
#: frame loop, not for generosity: this can run inline between two frames
#: when the user toggles the mask on, and a long stall freezes their video.
_PROBE_TIMEOUT_S: Final[float] = 5.0

#: Cached probe result; ``None`` means "not yet probed".
_probe_result: bool | None = None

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
```

Then `face_tracking_is_safe`, `available_face_backends` and `create_face_tracker`, following `zoomblur/hands.py`'s equivalents line for line — same `returncode != 0` check (a negative code is death by signal, the real case), same `TimeoutExpired`/`OSError` handling, same falsy-`sys.executable` guard, same caching with `force=`, same `deep=` split, and the same chain that raises `ImportError` from the builder so the existing loop steps down.

⚠️ **The probe proves construction, not inference.** Say so in the docstring, as `hands.py` does: a build that aborted inside `detect_for_video` would pass this and take the camera down on the first tracked frame.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_faces.py -q` → PASS. Report the full-suite figure.

- [ ] **Step 5: Verify the gate bites**

Delete the `if not face_tracking_is_safe(model): raise ImportError(...)` line from the mediapipe builder, run `test_factory_falls_back_to_null_when_the_probe_says_unsafe`, confirm it **FAILS**, restore, confirm it **PASSES**. Report both.

- [ ] **Step 6: Commit**

```bash
git add zoomblur/faces.py tests/test_faces.py
git commit -m "feat(faces): probe-gated, never-raising create_face_tracker"
```

---

### Task 4: Mask assets — `load_mask_rgba` and the procedural placeholder

**Files:**
- Modify: `zoomblur/overlay.py`
- Test: `tests/test_overlay.py` (append)

**Interfaces:**
- Produces: `load_mask_rgba(path: str | None) -> np.ndarray` (HxWx4 BGRA, cached by path), `PLACEHOLDER_MASK_SIZE: Final[tuple[int, int]]`

- [ ] **Step 1: Write the failing tests**

```python
def test_placeholder_mask_is_bgra_with_transparent_and_opaque_regions() -> None:
    from zoomblur.overlay import load_mask_rgba

    mask = load_mask_rgba(None)
    assert mask.ndim == 3 and mask.shape[2] == 4
    assert mask.dtype == np.uint8
    alpha = mask[:, :, 3]
    assert alpha.max() == 255, "the mask has no opaque pixels"
    assert alpha.min() == 0, "the mask has no transparent pixels (eye holes?)"


def test_a_three_channel_png_gains_an_opaque_alpha(tmp_path) -> None:
    import cv2

    from zoomblur.overlay import load_mask_rgba

    path = tmp_path / "mask.png"
    cv2.imwrite(str(path), np.full((20, 40, 3), 128, dtype=np.uint8))
    mask = load_mask_rgba(str(path))
    assert mask.shape == (20, 40, 4)
    assert (mask[:, :, 3] == 255).all()


def test_a_missing_file_falls_back_to_the_placeholder(tmp_path, caplog) -> None:
    import logging

    from zoomblur.overlay import load_mask_rgba

    with caplog.at_level(logging.WARNING, logger="zoomblur.overlay"):
        mask = load_mask_rgba(str(tmp_path / "nope.png"))
    assert mask.shape[2] == 4
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_an_unreadable_file_falls_back_to_the_placeholder(tmp_path) -> None:
    from zoomblur.overlay import load_mask_rgba

    junk = tmp_path / "notanimage.png"
    junk.write_bytes(b"this is not a PNG")
    assert load_mask_rgba(str(junk)).shape[2] == 4


def test_loading_is_cached_by_path(tmp_path) -> None:
    from zoomblur.overlay import load_mask_rgba

    first = load_mask_rgba(None)
    second = load_mask_rgba(None)
    assert first is second, "the hot path must not re-decode every frame"
```

- [ ] **Step 2: Run to verify they fail**

Expected: FAIL — `ImportError: cannot import name 'load_mask_rgba'`

- [ ] **Step 3: Implement**

```python
#: Size of the drawn placeholder mask, in pixels.
PLACEHOLDER_MASK_SIZE: Final[tuple[int, int]] = (400, 160)

_mask_cache: dict[str | None, np.ndarray] = {}


def _placeholder_mask() -> np.ndarray:
    """Draw a generic domino/eye mask.

    Code, not artwork: this repository ships no third-party character art, and
    a drawn default means the feature works and is testable with no file on
    disk.  Point ``--face-mask-image`` at your own PNG to replace it.
    """
    width, height = PLACEHOLDER_MASK_SIZE
    mask = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.ellipse(mask, (width // 2, height // 2), (width // 2 - 4, height // 2 - 4),
                0, 0, 360, (20, 20, 20, 255), -1, cv2.LINE_AA)
    # Eye holes: fully transparent, so the wearer's eyes show through.
    for cx in (int(width * 0.31), int(width * 0.69)):
        cv2.ellipse(mask, (cx, height // 2), (int(width * 0.11), int(height * 0.20)),
                    0, 0, 360, (0, 0, 0, 0), -1, cv2.LINE_AA)
    return mask


def load_mask_rgba(path: "str | None") -> np.ndarray:
    """Return an HxWx4 BGRA mask image, cached by path.

    A missing, unreadable or non-image file logs a warning and falls back to
    the placeholder rather than raising: a cosmetic asset problem must never
    be able to stop the camera.
    """
    key = path or None
    cached = _mask_cache.get(key)
    if cached is not None:
        return cached
    image = None
    if key is not None:
        image = cv2.imread(key, cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning("Could not read mask image %s; using the built-in mask", key)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
        elif image.ndim != 3 or image.shape[2] != 4:
            logger.warning("Mask image %s is not BGR or BGRA; using the built-in mask", key)
            image = None
    if image is None:
        image = _placeholder_mask()
    _mask_cache[key] = image
    return image
```

`overlay.py` needs `import logging` and a module `logger` if it has none — check first.

- [ ] **Step 4: Run to verify they pass.** Report the full-suite figure.

- [ ] **Step 5: Commit**

```bash
git add zoomblur/overlay.py tests/test_overlay.py
git commit -m "feat(overlay): load a mask PNG, with a code-drawn default"
```

---

### Task 5: `draw_face_mask` — project and warp

**Files:**
- Modify: `zoomblur/overlay.py`
- Test: `tests/test_overlay.py` (append)

**Interfaces:**
- Consumes: `zoomblur.faces.FacePose`, `zoomblur.faces._camera_matrix`, `load_mask_rgba`
- Produces: `draw_face_mask(canvas, pose, mask_rgba, *, mirrored=False) -> np.ndarray`, `MASK_WIDTH_RATIO: Final[float]`, `MASK_FORWARD_OFFSET: Final[float]`

- [ ] **Step 1: Write the failing tests**

```python
def _front_pose():
    from zoomblur.faces import FacePose
    return FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6, score=1.0)


def _yawed_pose():
    from zoomblur.faces import FacePose
    return FacePose(rotation=(0.0, 0.6, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6, score=1.0)


def test_the_mask_is_drawn_onto_the_canvas() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None))
    assert (canvas != 90).any(), "nothing was drawn"


def test_the_mask_follows_head_rotation() -> None:
    """The whole point of the 3D path: a yawed head must not produce the same
    pixels as a front-facing one. A flat sticker would pass every other test
    in this file."""
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    mask = load_mask_rgba(None)
    front = _grey(640, 480)
    draw_face_mask(front, _front_pose(), mask)
    yawed = _grey(640, 480)
    draw_face_mask(yawed, _yawed_pose(), mask)
    assert not np.array_equal(front, yawed), "the mask ignored head rotation"


def test_a_none_pose_draws_nothing() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    before = canvas.copy()
    draw_face_mask(canvas, None, load_mask_rgba(None))
    assert np.array_equal(canvas, before)


def test_transparent_regions_leave_the_canvas_alone() -> None:
    """Alpha must be honoured -- an opaque paste would black out the eyes."""
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None))
    assert (canvas == 90).any(), "the whole canvas was overpainted"


def test_the_mask_respects_mirroring() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    mask = load_mask_rgba(None)
    plain = _grey(640, 480)
    draw_face_mask(plain, _yawed_pose(), mask)
    mirrored = _grey(640, 480)
    draw_face_mask(mirrored, _yawed_pose(), mask, mirrored=True)
    assert not np.array_equal(plain, mirrored), "the mirrored flag was ignored"
```

⚠️ That assertion proves the flag is *read*, not that it is read *correctly* — a mirror applied to the wrong axis would also pass. Add a second assertion pinning the actual geometry once you have implemented it: project a pose with a known horizontal offset and assert the drawn mask's centroid lands on the opposite side of the frame's midline when `mirrored=True`. Then verify it by hard-coding `mirrored=False` and watching the test fail. Mirroring has been the single most bug-prone parameter in this feature, because a wrong mirror still draws a perfectly plausible mask.

- [ ] **Step 2: Run to verify they fail** → `ImportError: cannot import name 'draw_face_mask'`

- [ ] **Step 3: Implement**

```python
#: Mask width as a multiple of the canonical eye-corner span (86.6mm).
#: Larger covers more of the face; too large and it detaches at the edges.
MASK_WIDTH_RATIO: Final[float] = 1.35

#: Millimetres to push the mask plane out along the face normal, so it sits
#: on the face rather than inside it. Too small and the nose pokes through.
MASK_FORWARD_OFFSET: Final[float] = 12.0


def draw_face_mask(canvas, pose, mask_rgba, *, mirrored: bool = False) -> np.ndarray:
    """Warp ``mask_rgba`` onto the face described by ``pose``.

    The mask's four corners are treated as a plane in canonical face space,
    projected through the pose, and the image is perspective-warped onto the
    resulting quadrilateral -- so turning the head foreshortens the far edge
    rather than sliding a flat sticker sideways.
    """
    if pose is None:
        return canvas
    from zoomblur.faces import _MODEL_POINTS, _camera_matrix  # noqa: PLC0415

    height, width = canvas.shape[:2]
    eye_span = float(_MODEL_POINTS[3][0] - _MODEL_POINTS[2][0])  # 33 -> 263
    half_w = eye_span * MASK_WIDTH_RATIO / 2.0
    mask_h, mask_w = mask_rgba.shape[:2]
    half_h = half_w * (mask_h / mask_w)
    cy = float(_MODEL_POINTS[2][1])                  # eye height
    cz = float(_MODEL_POINTS[2][2]) + MASK_FORWARD_OFFSET

    corners_3d = np.array(
        [(-half_w, cy + half_h, cz), (half_w, cy + half_h, cz),
         (half_w, cy - half_h, cz), (-half_w, cy - half_h, cz)],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        corners_3d,
        np.array(pose.rotation, dtype=np.float64),
        np.array(pose.translation, dtype=np.float64),
        _camera_matrix(width, height),
        np.zeros((4, 1), dtype=np.float64),
    )
    quad = projected.reshape(-1, 2).astype(np.float32)
    if mirrored:
        quad[:, 0] = (width - 1) - quad[:, 0]
    if not np.isfinite(quad).all():
        return canvas

    src = np.array([[0, 0], [mask_w - 1, 0], [mask_w - 1, mask_h - 1], [0, mask_h - 1]],
                   dtype=np.float32)
    transform = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(mask_rgba, transform, (width, height),
                                 flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0)
    canvas[:] = (warped[:, :, :3] * alpha + canvas * (1.0 - alpha)).astype(np.uint8)
    return canvas
```

⚠️ **Mirroring a quad flips its winding order.** After the x-flip the corners run anticlockwise, which `getPerspectiveTransform` accepts but which mirrors the mask's own content too. Decide whether that is what you want (it probably is — a mirrored preview should show a mirrored mask) and pin it with the test from Step 1.

- [ ] **Step 4: Run to verify they pass.** Report the full-suite figure.

- [ ] **Step 5: Verify the rotation test bites**

Replace `pose.rotation` with `(0.0, 0.0, 0.0)` in the `projectPoints` call, run `test_the_mask_follows_head_rotation`, confirm **FAIL**, restore, confirm **PASS**. Report both.

- [ ] **Step 6: Commit**

```bash
git add zoomblur/overlay.py tests/test_overlay.py
git commit -m "feat(overlay): warp the mask onto the face with full head pose"
```

---

### Task 6: The `face` pipeline stage

**Files:**
- Modify: `zoomblur/pipeline.py`, `zoomblur/cli.py` (the `_STAGES` copy), `zoomblur/config.py`
- Test: `tests/conftest.py` (add `FakeFaceTracker`), `tests/test_pipeline.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `_STAGES == ("capture", "segment", "track", "face", "blur", "send", "total")`, `StageTimings.face`, `Pipeline(..., face_tracker=None)`, `Pipeline.face_pose` (starts `None`), `Settings.face_mask: bool = False`, `Settings.face_mask_path: str = ""`

⚠️ **Three literal copies of `_STAGES` exist** — `pipeline.py:64`, `cli.py:75`, `tests/test_pipeline.py:17` — and `Stats.format_line` derives from it as `_STAGES[:-1]`. All three must change together. `tests/test_cli.py::test_cli_and_pipeline_stage_lists_do_not_drift` guards two of them and must stay green. A stale copy silently dropped a stage from `--benchmark` on the previous feature.

- [ ] **Step 1: Add `FakeFaceTracker` to `tests/conftest.py`**

```python
class FakeFaceTracker:
    """A :class:`zoomblur.faces.FaceTracker` stand-in.

    ``raises`` makes every :meth:`track` call fail, which is how the suite
    proves a broken tracker cannot stop the camera.
    """

    name = "fake"

    def __init__(self, pose: Any = None, *, raises: BaseException | None = None) -> None:
        self.pose = pose
        self.raises = raises
        self.calls = 0
        self.closes = 0

    def track(self, frame_bgr: np.ndarray) -> Any:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return self.pose

    def close(self) -> None:
        self.closes += 1
```

- [ ] **Step 2: Write the failing tests** (`tests/test_pipeline.py`)

```python
def test_face_is_a_timed_stage() -> None:
    from zoomblur.pipeline import _STAGES as PIPELINE_STAGES

    assert "face" in PIPELINE_STAGES
    assert PIPELINE_STAGES.index("face") == PIPELINE_STAGES.index("track") + 1
    assert PIPELINE_STAGES.index("face") < PIPELINE_STAGES.index("blur")


def test_the_face_tracker_is_called_once_per_frame() -> None:
    tracker = FakeFaceTracker(pose="a-pose")
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=True).clamped(),
        source=FakeSource(96, 64), sink=FakeSink(),
        segmenter=CountingSegmenter(), face_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=3)
    assert tracker.calls == 3
    assert pipeline.face_pose == "a-pose"


def test_face_tracking_disabled_never_calls_the_tracker() -> None:
    tracker = FakeFaceTracker(pose="a-pose")
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=False).clamped(),
        source=FakeSource(96, 64), sink=FakeSink(),
        segmenter=CountingSegmenter(), face_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=3)
    assert tracker.calls == 0
    assert stats.stage("face")["mean"] == 0.0


def test_a_broken_face_tracker_does_not_stop_the_camera() -> None:
    """Routing face faults through _log_frame_failure would abort the pipeline
    after _MAX_CONSECUTIVE_FAILURES frames -- a cosmetic bug becoming a
    dropped meeting."""
    from zoomblur.pipeline import _MAX_CONSECUTIVE_FAILURES

    frames = _MAX_CONSECUTIVE_FAILURES + 10
    sink = FakeSink()
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=True).clamped(),
        source=FakeSource(96, 64), sink=sink, segmenter=CountingSegmenter(),
        face_tracker=FakeFaceTracker(raises=RuntimeError("landmarker exploded")),
    )
    with pipeline:
        stats = pipeline.run(max_frames=frames)

    assert stats.total_frames == frames
    assert len(sink.frames) == frames
    assert pipeline.last_error is None
```

Also extend the existing `test_tracking_does_not_change_the_outgoing_frame` to cover `face_mask=True`, so the byte-identical guarantee holds with the new stage on.

- [ ] **Step 3: Run to verify they fail** → `TypeError: Pipeline.__init__() got an unexpected keyword argument 'face_tracker'`

- [ ] **Step 4: Implement**

Follow the `track` stage precisely (`pipeline.py`, added by commit `59eece1`): `_STAGES` gains `"face"` after `"track"`; `StageTimings` gains `face: float = 0.0` after `track`; `blur`'s timing is computed from `t_face`, and `t_face` initialises to `t_track` so the disabled path reports today's numbers exactly. Add `face_tracker`/`_owns_face_tracker`/`_face_pose`/`_last_face_log`, the `face_tracker` and `face_pose` properties, `_ensure_face_tracker`/`_rebuild_face_tracker` (retiring through `_retired`), `_face_quietly`, the `update_settings` rebuild gated on `new.face_mask`, and teardown in `_release`.

`Settings` gains `face_mask: bool = False` and `face_mask_path: str = ""`, clamped with `_to_bool` and a `str()` coercion respectively.

- [ ] **Step 5: Run and fix the existing stage assertions** → full suite green. Existing assertions about the stage list are expected to need updating; that is anticipated work, not breakage.

- [ ] **Step 6: Verify the fault-isolation test bites**

Route `_face_quietly`'s except branch through `_log_frame_failure`, confirm `test_a_broken_face_tracker_does_not_stop_the_camera` **FAILS** with `PipelineError`, restore, confirm **PASS**. Report both.

- [ ] **Step 7: Commit**

```bash
git add zoomblur/pipeline.py zoomblur/cli.py zoomblur/config.py tests/
git commit -m "feat(pipeline): add the face stage and publish face_pose"
```

---

### Task 7: Preview, CLI, installer and docs

**Files:**
- Modify: `zoomblur/ui.py`, `zoomblur/cli.py`, `setup.sh`, `setup.ps1`, `README.md`, `DECISIONS.md`
- Test: `tests/test_ui.py`, `tests/test_cli.py`

**Interfaces:** consumes everything above.

- [ ] **Step 1: Write the failing tests**

```python
def test_f_toggles_the_face_mask() -> None:
    from zoomblur.config import Settings
    from zoomblur.ui import PreviewWindow

    pipeline = _StubPipeline(Settings(face_mask=False).clamped())
    window = PreviewWindow(pipeline)
    assert window._handle_key(ord("f")) is True
    assert pipeline.settings.face_mask is True
    assert window._handle_key(ord("f")) is True
    assert pipeline.settings.face_mask is False


def test_the_legend_mentions_the_face_key() -> None:
    from zoomblur.ui import _LEGEND

    assert "f" in _LEGEND and "mask" in _LEGEND.lower()


def test_check_probes_face_backends_deeply(monkeypatch, capsys) -> None:
    """--check must use the deep probe: the cheap form can advertise a backend
    that aborts the process, which is exactly what --check exists to prevent."""
    from zoomblur import cli

    calls: list = []

    def _spy(*, deep=False):
        calls.append(deep)
        return ["none"]

    monkeypatch.setattr(cli, "available_face_backends", _spy, raising=False)
    cli._cmd_check()
    assert True in calls, "--check did not use deep=True"
```

- [ ] **Step 2: Run to verify they fail.**

- [ ] **Step 3: Implement**

`ui.py`: add `f` to `_handle_key` (verified unclaimed — current keys are `q`/ESC, `b`, `+`/`=`, `-`/`_`, `t`, `s`, `h`); extend `_LEGEND` with `f mask`; add `_draw_face_mask` calling `overlay.draw_face_mask(canvas, self.pipeline.face_pose, overlay.load_mask_rgba(settings.face_mask_path or None), mirrored=settings.mirror_preview)` inside a swallowed-exception guard; call it from `_compose` after the fingertips and before the HUD; add `fac` to `_timing_line` and `face` to the HUD when a pose is present.

⚠️ **The controls list exists in three places** — `ui._LEGEND` plus two strings in `cli.py` (the parser epilog and the startup banner). `tests/test_cli.py::test_preview_key_legend_stays_in_sync` guards them and must stay green; add `f` to all three.

`cli.py`: `--face-mask` / `--no-face-mask` via `argparse.BooleanOptionalAction`, `--face-mask-image PATH`, both wired in `_apply_overrides`; a `face mask` block in `--check` using `available_face_backends(deep=True)` and a `_face_hint` mirroring `_hand_hint`.

`setup.sh` / `setup.ps1`: fetch `face_landmarker.task` (3,758,596 bytes; min-size check 1000000) from
`https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`
following the existing hand-model block's shape exactly. Run `./setup.sh --no-backend` twice and confirm the second run skips.

`README.md`: a "Face mask" section — what `--face-mask` does, that it is preview-only, the `f` key, `--face-mask-image` for your own PNG, and that the shipped default is a drawn placeholder. Add the CLI rows and the `f` control row.

`DECISIONS.md`: a D12 entry recording (1) `solvePnP` over MediaPipe's transformation matrix and why, (2) the probe shipping despite the face graph working today, and (3) no third-party artwork in the repo — the mask is a setting.

- [ ] **Step 4: Run the full suite** → green. Report the figure.

- [ ] **Step 5: Live smoke test**

```bash
.venv/bin/python -m zoomblur --check
.venv/bin/python -m zoomblur --benchmark 60 --face-mask
```

`--check` must show a `face mask` block listing `mediapipe`. `--benchmark` must show a `face` row. Expect face ≈ 1-3 ms; report the table. **If total processing exceeds the 33 ms budget, stop and report the numbers** rather than tuning.

Then `.venv/bin/python -m zoomblur --face-mask` and confirm the mask tracks your head, including when you turn it.

- [ ] **Step 6: Commit**

```bash
git add zoomblur/ui.py zoomblur/cli.py setup.sh setup.ps1 README.md DECISIONS.md tests/
git commit -m "feat: surface the face mask in the preview, CLI and installer"
```

---

## Self-Review

**Spec coverage:**

| Spec section | Task |
|---|---|
| §3 `faces.py` shape, `FacePose`, protocol, null backend | 1 |
| §3 model discovery | 1 |
| §4 `solvePnP`, anchors, intrinsics | 2 |
| §2/§3 crash probe, never-raising factory | 3 |
| §5 asset loading and placeholder | 4 |
| §4 the warp, `MASK_WIDTH_RATIO`, `MASK_FORWARD_OFFSET` | 5 |
| §6 `face` stage, `_STAGES`, `Settings` | 6 |
| §6 CLI, preview, `f` key, installer, docs | 7 |
| §8 testing discipline | every task |
| §9 out of scope | not implemented, by design |

**Type consistency:** `FacePose(rotation, translation, anchors, score)` is used identically in Tasks 1, 2, 5, 6. `_camera_matrix(width, height)` is defined in Task 2 and consumed in Tasks 2 and 5. `load_mask_rgba(path)` defined in Task 4, consumed in Tasks 5 and 7. `draw_face_mask(canvas, pose, mask_rgba, *, mirrored)` defined in Task 5, called in Task 7. `create_face_tracker(name)` defined in Task 3, called by `_rebuild_face_tracker` in Task 6.

**A first draft of this plan planted two deliberate defects** as a trap for an inattentive implementer. That was removed: a planted bug that slips past its own warning is a shipped bug, and the review process is the right place to catch inattention, not booby-traps in the source of truth. Both spots now carry correct code plus a note on the hazard and why it matters.

**Known gap, stated rather than papered over:** Task 5's second mirroring assertion is left for the implementer to write, because the correct geometry depends on the winding-order decision made during implementation. The plan says what it must prove and requires break-and-restore verification of it.

**Test counts are deliberately relative, not absolute.** The previous plan in this repo quoted a baseline that was wrong by one and stale by the time tasks ran, which cost an implementer time verifying a non-regression.
