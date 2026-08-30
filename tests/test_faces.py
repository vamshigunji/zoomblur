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
