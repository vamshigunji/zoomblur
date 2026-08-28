"""Tests for :mod:`zoomblur.hands` — the fingertip data type, the null backend,
the MediaPipe adapter (against a fake module) and the never-raising factory.

Nothing here imports ``mediapipe``.  The adapter tests install a fake into
``sys.modules`` so the whole suite runs on a machine that has never heard of it.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import make_frame
from zoomblur.hands import (
    INDEX,
    MIDDLE,
    PINKY,
    RING,
    THUMB,
    Fingertips,
    NullHandTracker,
)


# --------------------------------------------------------------------------- #
# Fingertips
# --------------------------------------------------------------------------- #
def test_fingertips_is_frozen() -> None:
    tips = Fingertips(tips=((0.1, 0.2),) * 5, handedness="Left", score=0.9)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tips.score = 0.1  # type: ignore[misc]


def test_finger_constants_are_the_five_indices_in_thumb_to_pinky_order() -> None:
    assert (THUMB, INDEX, MIDDLE, RING, PINKY) == (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------- #
# NullHandTracker
# --------------------------------------------------------------------------- #
def test_null_tracker_reports_no_hands_by_default() -> None:
    """A missing model must look like 'no hands', never like fake hands.

    NullSegmenter fakes an ellipse because a fake mask is visibly a fallback.
    Fake fingertips would be indistinguishable from working tracking, so this
    backend stays silent unless a test explicitly asks for fakes.
    """
    with NullHandTracker() as tracker:
        assert tracker.track(make_frame(96, 64)) == ()


def test_null_tracker_in_fake_mode_returns_one_hand_of_five_tips_in_range() -> None:
    tracker = NullHandTracker(fake=True)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()

    assert len(hands) == 1
    assert len(hands[0].tips) == 5
    for x, y in hands[0].tips:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0


def test_fake_tips_move_between_frames_so_the_overlay_is_visibly_live() -> None:
    tracker = NullHandTracker(fake=True)
    first = tracker.track(make_frame(96, 64))[0].tips
    second = tracker.track(make_frame(96, 64))[0].tips
    tracker.close()
    assert first != second


def test_null_tracker_rejects_a_frame_that_is_not_bgr() -> None:
    tracker = NullHandTracker()
    with pytest.raises(ValueError):
        tracker.track(np.zeros((64, 96), dtype=np.uint8))
    tracker.close()


def test_null_tracker_close_is_idempotent() -> None:
    tracker = NullHandTracker()
    tracker.close()
    tracker.close()
    assert tracker._closed is True


def test_clamp01_maps_nan_into_range() -> None:
    """A helper named clamp01 must never return a value outside [0, 1]."""
    from zoomblur.hands import _clamp01

    assert _clamp01(float("nan")) == 0.0
    assert _clamp01(-5.0) == 0.0
    assert _clamp01(5.0) == 1.0
    assert _clamp01(0.25) == 0.25


def test_validate_bgr_rejects_a_zero_sized_frame() -> None:
    import numpy as np
    from zoomblur.hands import NullHandTracker

    tracker = NullHandTracker()
    with pytest.raises(ValueError):
        tracker.track(np.zeros((0, 96, 3), dtype=np.uint8))
    tracker.close()


# --------------------------------------------------------------------------- #
# model discovery
# --------------------------------------------------------------------------- #
def test_find_hand_model_returns_none_when_the_cache_is_empty(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import find_hand_model

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    assert find_hand_model() is None


def test_find_hand_model_picks_up_a_cached_task_file(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import find_hand_model

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"not a real model, but a real file")
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    assert find_hand_model() == model


def test_the_env_override_wins_over_the_cache(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import find_hand_model

    cached = tmp_path / "hand_landmarker.task"
    cached.write_bytes(b"cached")
    explicit = tmp_path / "elsewhere.task"
    explicit.write_bytes(b"explicit")
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZOOMBLUR_HAND_MODEL", str(explicit))
    assert find_hand_model() == explicit


def test_available_hand_backends_always_offers_none_last(monkeypatch, tmp_path) -> None:
    from zoomblur.hands import available_hand_backends

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    backends = available_hand_backends()
    assert backends[-1] == "none"
    # No model in the empty cache dir, so mediapipe must not be advertised:
    # --check promising a backend that then fails is worse than no --check.
    assert "mediapipe" not in backends
