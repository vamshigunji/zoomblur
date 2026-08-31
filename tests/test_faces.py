"""Tests for :mod:`zoomblur.faces`.

Nothing here imports ``mediapipe``; the adapter tests install a fake into
``sys.modules`` exactly as ``tests/test_hands.py`` does, so the suite runs on
a machine that has never installed it.
"""

from __future__ import annotations

import dataclasses

from typing import Final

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
                    anchors=((0.5, 0.5),) * 6)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pose.rotation = (1.0, 0.0, 0.0)  # type: ignore[misc]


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


def test_anchor_landmarks_pair_with_the_correct_model_point() -> None:
    """Pins the *correspondence*, not just the shapes.

    ``test_solvepnp_recovers_a_known_pose`` synthesises its 2D landmarks by
    projecting ``_MODEL_POINTS`` positionally through ``_ANCHOR_LANDMARKS``,
    so the same (possibly wrong) ordering is used to build the test's input
    and to read the production code's output -- a transposition of the two
    arrays against each other is invisible to it; the round trip closes
    either way.

    This test instead ties each anchor to its *known MediaPipe semantics*:
    landmark 33 is the outer corner of the LEFT eye and 263 the RIGHT eye's;
    61 is the LEFT corner of the mouth and 291 the RIGHT. Whichever row of
    ``_MODEL_POINTS`` lines up with each landmark index must carry the
    matching sign of x -- independent of how ``_ANCHOR_LANDMARKS`` is
    ordered, so a swap of two rows (the most likely transcription slip) is
    caught here even though it fools the round-trip test.
    """
    left_eye = _MODEL_POINTS[_ANCHOR_LANDMARKS.index(33)]
    right_eye = _MODEL_POINTS[_ANCHOR_LANDMARKS.index(263)]
    left_mouth = _MODEL_POINTS[_ANCHOR_LANDMARKS.index(61)]
    right_mouth = _MODEL_POINTS[_ANCHOR_LANDMARKS.index(291)]

    assert left_eye[0] < 0 < right_eye[0], "landmark 33/263 model points are swapped"
    assert left_mouth[0] < 0 < right_mouth[0], "landmark 61/291 model points are swapped"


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


# --------------------------------------------------------------------------- #
# MediaPipeFaceTracker, against a fake mediapipe
# --------------------------------------------------------------------------- #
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


def test_track_after_close_returns_none(tmp_path, monkeypatch) -> None:
    """The post-close guard returns None, never an assertion that python -O
    would strip -- a call into a freed native graph must not raise."""
    from zoomblur.faces import MediaPipeFaceTracker

    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe_face(monkeypatch, _FakeFaceResult([]), box)

    tracker = MediaPipeFaceTracker(model_path=model)
    tracker.close()
    assert tracker.track(make_frame(96, 64)) is None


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


def test_the_pose_solve_puts_the_face_in_front_of_the_camera() -> None:
    """Pose recovery is accurate, across head poses, through the real code path.

    Scope, stated honestly: these image points are ``projectPoints`` of the
    canonical model, so they fit it perfectly and *every* solver recovers them.
    This checks that the tracker's arithmetic -- camera matrix, anchor order,
    units -- round-trips; it cannot see a solver choice going wrong.  The
    mirrored-solution regression is covered by
    :func:`test_a_real_turned_head_does_not_solve_behind_the_camera`, which
    needs real landmarks precisely because perfect ones hide it.
    """
    import cv2

    from zoomblur.faces import (
        _ANCHOR_LANDMARKS,
        MediaPipeFaceTracker,
        _camera_matrix,
        canonical_face_mesh,
    )

    width, height = 1280, 720
    anchors = canonical_face_mesh()[0][list(_ANCHOR_LANDMARKS)]
    camera = _camera_matrix(width, height)
    distortion = np.zeros((4, 1), dtype=np.float64)

    for name, rvec in (
        ("front", (0.0, 0.0, 0.0)),
        ("yaw", (0.0, 0.4, 0.0)),
        ("yaw back", (0.0, -0.4, 0.0)),
        ("pitch", (0.3, 0.0, 0.0)),
        ("roll", (0.0, 0.0, 0.3)),
    ):
        # A head one metre away, rotated, seen the way a camera sees it.
        truth_r = np.array(rvec, dtype=np.float64)
        truth_t = np.array([0.0, 0.0, 1000.0], dtype=np.float64)
        image_points = cv2.projectPoints(
            anchors, truth_r, truth_t, camera, distortion
        )[0].reshape(-1, 2)

        # Through _to_pose, not cv2.solvePnP directly: naming the solver flag
        # in the test means the test cannot see the flag change.
        pose = MediaPipeFaceTracker._to_pose(
            _fake_result(image_points, width, height), width, height
        )
        assert pose is not None, f"{name}: no pose recovered"
        depth = pose.translation[2]
        assert depth > 0, f"{name}: face solved {depth:.0f}mm BEHIND the camera"
        assert depth == pytest.approx(1000.0, rel=0.02), f"{name}: depth {depth:.0f}mm"
        assert np.allclose(pose.rotation, truth_r, atol=0.02), (
            f"{name}: rotation {np.round(pose.rotation, 3)} != {rvec}"
        )


#: Six anchor landmarks measured off a real 1280x720 webcam frame of a turned
#: head.  Synthetic points projected *through* the canonical model fit it
#: perfectly and every solver recovers them; only the mismatch between a real
#: face and the canonical one exposes the mirrored solution, so the regression
#: needs real numbers.
_REAL_ANCHORS_1280x720: Final = (
    (752.66, 459.69),   #   1 nose tip
    (741.71, 573.53),   # 152 chin
    (643.42, 413.65),   #  33 eye, left outer corner
    (727.69, 413.57),   # 263 eye, right outer corner
    (707.25, 516.80),   #  61 mouth, left corner
    (740.73, 510.53),   # 291 mouth, right corner
)


def _fake_result(points, width, height):
    """A landmarker result carrying ``points`` at the anchor indices."""
    from zoomblur.faces import _ANCHOR_LANDMARKS

    class _Landmark:
        def __init__(self, x, y):
            self.x, self.y, self.z = x, y, 0.0

    landmarks = [_Landmark(0.5, 0.5) for _ in range(max(_ANCHOR_LANDMARKS) + 1)]
    for slot, (x, y) in zip(_ANCHOR_LANDMARKS, points):
        landmarks[slot] = _Landmark(x / width, y / height)

    class _Result:
        face_landmarks = [landmarks]

    return _Result()


def test_a_real_turned_head_does_not_solve_behind_the_camera() -> None:
    """The regression, with the landmarks that actually caused it.

    A real face is not the canonical face, and that mismatch is what lets
    ``SOLVEPNP_ITERATIVE`` prefer the mirrored pose: on these points it returns
    a depth of about -873mm, at a *lower* reprojection error than the truth.
    Every draw downstream then quietly became a no-op -- no exception, no log,
    just no mask.

    This goes through :meth:`MediaPipeFaceTracker._to_pose` on purpose, so the
    solver flag under test is the one the app actually uses.
    """
    from zoomblur.faces import MediaPipeFaceTracker

    width, height = 1280, 720
    pose = MediaPipeFaceTracker._to_pose(
        _fake_result(_REAL_ANCHORS_1280x720, width, height), width, height
    )
    assert pose is not None, "no pose recovered from real landmarks"
    depth = pose.translation[2]
    assert depth > 0, f"face solved {depth:.0f}mm behind the camera"
    # A head at a desk, not in the next room.
    assert 200.0 < depth < 2000.0, f"implausible depth {depth:.0f}mm"


def test_a_pose_behind_the_camera_is_never_published(monkeypatch) -> None:
    """The guard itself, with a solver forced to return an impossible pose.

    Asserting ``if pose is not None`` against real landmarks does not test this
    at all: the shipped solver always returns positive depth there, so the
    assertion never runs.  The guard has to be handed the thing it exists to
    reject.
    """
    import cv2

    from zoomblur.faces import MediaPipeFaceTracker

    def _behind_the_camera(*_args, **_kwargs):
        return (
            True,
            np.zeros((3, 1), dtype=np.float64),
            np.array([[0.0], [0.0], [-845.0]], dtype=np.float64),
        )

    monkeypatch.setattr(cv2, "solvePnP", _behind_the_camera)
    pose = MediaPipeFaceTracker._to_pose(
        _fake_result(_REAL_ANCHORS_1280x720, 1280, 720), 1280, 720
    )
    assert pose is None, "a pose solved behind the camera was published"
