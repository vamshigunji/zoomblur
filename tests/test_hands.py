"""Tests for :mod:`zoomblur.hands` — the fingertip data type, the null backend,
the MediaPipe adapter (against a fake module) and the never-raising factory.

Nothing here imports ``mediapipe``.  The adapter tests install a fake into
``sys.modules`` so the whole suite runs on a machine that has never heard of it.
"""

from __future__ import annotations

import dataclasses
import pathlib
import sys
import types

import numpy as np
import pytest

from conftest import make_frame
from zoomblur.hands import (
    INDEX,
    THUMB,
    Fingertips,
    NullHandTracker,
    _LANDMARK_TIPS,
)


# --------------------------------------------------------------------------- #
# Fingertips
# --------------------------------------------------------------------------- #
def test_fingertips_is_frozen() -> None:
    tips = Fingertips(tips=((0.1, 0.2),) * 5, handedness="Left", score=0.9)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tips.score = 0.1  # type: ignore[misc]


def test_finger_constants_index_tips_in_thumb_to_index_order() -> None:
    """The constants must stay aligned with _LANDMARK_TIPS's own order.

    Landmark 4 is the thumb tip and 8 the index tip, so THUMB/INDEX are the
    0th and 1st entries of every ``Fingertips.tips``.
    """
    assert (THUMB, INDEX) == (0, 1)
    assert _LANDMARK_TIPS == (4, 8)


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


def test_null_tracker_in_fake_mode_matches_the_real_tracker_s_tip_count() -> None:
    tracker = NullHandTracker(fake=True)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()

    # The fake must emit the same number of tips as the real backend, or code
    # exercised only against the fake would break on real hands.
    assert len(hands) == 1
    assert len(hands[0].tips) == len(_LANDMARK_TIPS) == 2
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


# --------------------------------------------------------------------------- #
# MediaPipeHandTracker, against a fake mediapipe
# --------------------------------------------------------------------------- #
class _FakeLandmark:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.z = 0.0


class _FakeCategory:
    def __init__(self, name: str, score: float) -> None:
        self.category_name = name
        self.score = score


class _FakeResult:
    def __init__(self, hand_landmarks, handedness) -> None:
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness


class _FakeLandmarker:
    """Records every call so tests can assert on timestamps and teardown."""

    def __init__(self, result) -> None:
        self.result = result
        self.timestamps: list[int] = []
        self.closed = 0

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(int(timestamp_ms))
        return self.result

    def close(self) -> None:
        self.closed += 1


def _install_fake_mediapipe(monkeypatch, result, landmarker_box: list) -> None:
    """Build a minimal fake ``mediapipe`` package and inject it into
    ``sys.modules``, so :class:`MediaPipeHandTracker` can be exercised without
    the real dependency installed.

    The fake deliberately provides only the handful of attributes the class
    actually touches: reaching for anything unexpected fails loudly here
    rather than silently passing against a permissive mock.
    """

    class _RunningMode:
        VIDEO = "VIDEO"

    class _HandLandmarkerOptions:
        """Mirrors the real dataclass's exact field set, nothing more."""

        _FIELDS = frozenset(
            {
                "base_options",
                "running_mode",
                "num_hands",
                "min_hand_detection_confidence",
                "min_hand_presence_confidence",
                "min_tracking_confidence",
                "result_callback",
            }
        )

        def __init__(self, **kwargs) -> None:
            unknown = set(kwargs) - self._FIELDS
            if unknown:
                raise TypeError(f"unexpected keyword argument(s): {sorted(unknown)}")
            self.kwargs = kwargs

    class _HandLandmarker:
        @staticmethod
        def create_from_options(options):
            landmarker = _FakeLandmarker(result)
            landmarker.options = options
            landmarker_box.append(landmarker)
            return landmarker

    vision = types.ModuleType("mediapipe.tasks.python.vision")
    vision.RunningMode = _RunningMode
    vision.HandLandmarkerOptions = _HandLandmarkerOptions
    vision.HandLandmarker = _HandLandmarker

    class _BaseOptions:
        def __init__(self, model_asset_path=None) -> None:
            self.model_asset_path = model_asset_path

    mp_python = types.ModuleType("mediapipe.tasks.python")
    mp_python.BaseOptions = _BaseOptions
    mp_python.vision = vision

    tasks = types.ModuleType("mediapipe.tasks")
    tasks.python = mp_python

    mp = types.ModuleType("mediapipe")

    class _ImageFormat:
        SRGB = "srgb"

    class _Image:
        def __init__(self, image_format=None, data=None) -> None:
            self.image_format = image_format
            self.data = data

    mp.ImageFormat = _ImageFormat
    mp.Image = _Image
    mp.tasks = tasks

    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", mp_python)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", vision)


def _twenty_one_landmarks(scale: float = 1.0) -> list:
    """21 landmarks whose coordinates encode their own index, so a test can
    prove exactly which five survived the reduction. ``scale`` lets a second
    hand in the same frame carry distinguishable coordinates."""
    return [_FakeLandmark(i / 100.0 * scale, i / 200.0 * scale) for i in range(21)]


def test_mediapipe_tracker_keeps_only_the_thumb_and_index_landmarks(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult(
        [_twenty_one_landmarks()],
        [[_FakeCategory("Left", 0.97)]],
    )
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    hands = tracker.track(make_frame(320, 240))
    tracker.close()

    assert len(hands) == 1
    # Only landmarks 4 (thumb tip) and 8 (index tip) survive the reduction;
    # 12/16/20 (middle/ring/pinky) must not appear. Coordinates encode their
    # own landmark index as (index / 100, index / 200), so a wrong landmark
    # shows up as a wrong number rather than a silently plausible point.
    assert hands[0].tips == (
        (0.04, 0.02),
        (0.08, 0.04),
    )
    assert hands[0].handedness == "Left"
    assert hands[0].score == pytest.approx(0.97)


def test_mediapipe_tracker_returns_empty_tuple_when_no_hand_landmarks(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([], [])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()
    assert hands == ()


def test_mediapipe_timestamps_are_strictly_increasing_across_frames(
    tmp_path, monkeypatch
) -> None:
    """MediaPipe's VIDEO mode rejects a timestamp that does not strictly increase."""
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([_twenty_one_landmarks()], [[_FakeCategory("Right", 0.5)]])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    frame = make_frame(96, 64)
    for _ in range(5):
        tracker.track(frame)
    tracker.close()

    stamps = box[0].timestamps
    assert len(stamps) == 5
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def test_mediapipe_handedness_falls_back_to_unknown(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([_twenty_one_landmarks()], [])  # no handedness reported
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()
    assert hands[0].handedness == "Unknown"


def test_mediapipe_handedness_falls_back_to_unknown_for_an_empty_entry(
    tmp_path, monkeypatch
) -> None:
    """A ``handedness`` entry present but empty (``[[]]``) must not raise IndexError."""
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([_twenty_one_landmarks()], [[]])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()
    assert hands[0].handedness == "Unknown"
    assert hands[0].score == 0.0


def test_mediapipe_tracker_handles_two_hands_in_one_frame(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult(
        [_twenty_one_landmarks(), _twenty_one_landmarks(scale=2.0)],
        [[_FakeCategory("Left", 0.9)], [_FakeCategory("Right", 0.8)]],
    )
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    hands = tracker.track(make_frame(96, 64))
    tracker.close()

    assert len(hands) == 2
    assert len(hands[0].tips) == 2
    assert len(hands[1].tips) == 2
    assert hands[0].tips != hands[1].tips
    assert hands[0].handedness == "Left"
    assert hands[0].score == pytest.approx(0.9)
    assert hands[1].handedness == "Right"
    assert hands[1].score == pytest.approx(0.8)


def test_mediapipe_tracker_returns_empty_tuple_after_close(tmp_path, monkeypatch) -> None:
    """The two backends must agree: track() after close() reports no hands, not a crash."""
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([_twenty_one_landmarks()], [[_FakeCategory("Left", 0.9)]])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    tracker.close()
    assert tracker.track(make_frame(96, 64)) == ()


def test_mediapipe_skips_a_hand_with_too_few_landmarks(tmp_path, monkeypatch) -> None:
    """A truncated result must be dropped, not indexed off the end."""
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([[_FakeLandmark(0.1, 0.1)] * 5], [[_FakeCategory("Left", 0.9)]])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    assert tracker.track(make_frame(96, 64)) == ()
    tracker.close()


def test_mediapipe_tracker_raises_importerror_without_a_model(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    result = _FakeResult([], [])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)

    with pytest.raises(ImportError):
        MediaPipeHandTracker()


def test_mediapipe_close_is_idempotent(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    result = _FakeResult([], [])
    box: list = []
    _install_fake_mediapipe(monkeypatch, result, box)

    tracker = MediaPipeHandTracker(model_path=model)
    tracker.close()
    tracker.close()
    assert box[0].closed == 1


# --------------------------------------------------------------------------- #
# create_hand_tracker
# --------------------------------------------------------------------------- #
def test_factory_falls_back_to_null_without_mediapipe(tmp_path, monkeypatch) -> None:
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    tracker = create_hand_tracker("mediapipe")
    assert isinstance(tracker, NullHandTracker)
    assert tracker.track(make_frame(96, 64)) == ()
    tracker.close()


def test_factory_never_raises_when_a_backend_blows_up(monkeypatch) -> None:
    """A backend that raises something other than ImportError must not escape.

    Deviation from the brief: also stub ``find_hand_model`` and
    ``mediapipe_hands_is_safe`` so the factory actually reaches the
    ``MediaPipeHandTracker`` call without touching disk or spawning the real
    (crashing) out-of-process probe.
    """
    import zoomblur.hands as hands_module
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    def _explode(**_kwargs):
        raise RuntimeError("native library segfaulted politely")

    monkeypatch.setattr(hands_module, "find_hand_model", lambda: pathlib.Path("/fake/hand_landmarker.task"))
    monkeypatch.setattr(hands_module, "mediapipe_hands_is_safe", lambda *_a, **_k: True)
    monkeypatch.setattr(hands_module, "MediaPipeHandTracker", _explode)
    tracker = create_hand_tracker("auto")
    assert isinstance(tracker, NullHandTracker)
    tracker.close()


def test_factory_honours_an_explicit_none_backend() -> None:
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    tracker = create_hand_tracker("none")
    assert isinstance(tracker, NullHandTracker)
    tracker.close()


def test_factory_falls_back_to_auto_on_an_unknown_backend_name(tmp_path, monkeypatch) -> None:
    """Deviation from the brief: isolate the model cache dir so the 'auto'
    chain this triggers cannot reach the real mediapipe probe on a machine
    that happens to have both mediapipe and a cached model installed."""
    from zoomblur.hands import create_hand_tracker

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    tracker = create_hand_tracker("banana")
    assert tracker is not None
    tracker.close()


def test_factory_clamps_max_hands(monkeypatch) -> None:
    """Deviation from the brief: NullHandTracker dropped its inert max_hands
    kwarg (track() never read it - see the refactor commit), so this now
    clamps against the mediapipe backend, the only one that actually uses the
    value, with mediapipe stubbed out so it never touches disk or the real
    out-of-process probe.
    """
    import zoomblur.hands as hands_module
    from zoomblur.hands import create_hand_tracker

    seen = []

    class _FakeTracker:
        name = "mediapipe"

        def __init__(self, **kwargs):
            seen.append(kwargs["max_hands"])

        def close(self) -> None:
            pass

    monkeypatch.setattr(hands_module, "find_hand_model", lambda: pathlib.Path("/fake/hand_landmarker.task"))
    monkeypatch.setattr(hands_module, "mediapipe_hands_is_safe", lambda *_a, **_k: True)
    monkeypatch.setattr(hands_module, "MediaPipeHandTracker", _FakeTracker)

    create_hand_tracker("mediapipe", max_hands=99).close()
    create_hand_tracker("mediapipe", max_hands=0).close()

    assert seen == [4, 1]


def test_the_null_fallback_is_not_the_fake_one() -> None:
    """The regression guard for the design's central choice: a machine with no
    model must show NO dots, not convincing fake ones."""
    from zoomblur.hands import create_hand_tracker

    tracker = create_hand_tracker("none")
    assert tracker.fake is False
    assert tracker.track(make_frame(96, 64)) == ()
    tracker.close()


# --------------------------------------------------------------------------- #
# mediapipe_hands_is_safe — the out-of-process crash-safety probe
#
# MediaPipe's hand graph is known to LOG(FATAL)-abort this whole process on
# some builds (a native abort, not a Python exception), so these tests never
# let a real mediapipe subprocess run: subprocess.run is always monkeypatched.
# --------------------------------------------------------------------------- #
@pytest.fixture
def _reset_probe_cache():
    """Ensure ``_probe_result`` cannot leak between tests in either direction."""
    import zoomblur.hands as hands_module

    hands_module._probe_result = None
    yield
    hands_module._probe_result = None


def test_probe_returns_true_on_clean_exit(monkeypatch, _reset_probe_cache) -> None:
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], returncode=0)
    )
    assert mediapipe_hands_is_safe("hand_landmarker.task") is True


def test_probe_returns_false_on_sigabrt(monkeypatch, _reset_probe_cache) -> None:
    """Exit -6 is SIGABRT: the exact death-by-native-LOG(FATAL) case this
    probe exists to catch."""
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], returncode=-6)
    )
    assert mediapipe_hands_is_safe("hand_landmarker.task") is False


def test_probe_logs_a_warning_when_it_reports_unsafe(monkeypatch, _reset_probe_cache, caplog) -> None:
    """This WARNING is the only signal a user gets explaining why they see no
    dots; nothing else catches it if it is ever silenced, so assert it exists
    (not its exact wording, which should stay free to change)."""
    import logging
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], returncode=-6)
    )
    with caplog.at_level(logging.WARNING, logger="zoomblur.hands"):
        assert mediapipe_hands_is_safe("hand_landmarker.task") is False
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_probe_returns_false_on_timeout(monkeypatch, _reset_probe_cache) -> None:
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    def _raise(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="python", timeout=30.0)

    monkeypatch.setattr(subprocess, "run", _raise)
    assert mediapipe_hands_is_safe("hand_landmarker.task") is False


def test_probe_returns_false_on_oserror(monkeypatch, _reset_probe_cache) -> None:
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    def _raise(*_a, **_k):
        raise OSError("no such interpreter")

    monkeypatch.setattr(subprocess, "run", _raise)
    assert mediapipe_hands_is_safe("hand_landmarker.task") is False


def test_probe_returns_false_without_a_spawnable_interpreter(monkeypatch, _reset_probe_cache) -> None:
    """A frozen/embedded build with no ``sys.executable`` cannot spawn itself;
    conservative (no dots) is correct, a dead camera is not."""
    import sys

    from zoomblur.hands import mediapipe_hands_is_safe

    monkeypatch.setattr(sys, "executable", "")
    assert mediapipe_hands_is_safe("hand_landmarker.task") is False


def test_probe_result_is_cached(monkeypatch, _reset_probe_cache) -> None:
    import subprocess

    from zoomblur.hands import mediapipe_hands_is_safe

    calls = {"n": 0}

    def _run(*_a, **_k):
        calls["n"] += 1
        return subprocess.CompletedProcess([], returncode=0)

    monkeypatch.setattr(subprocess, "run", _run)
    assert mediapipe_hands_is_safe("hand_landmarker.task") is True
    assert calls["n"] == 1

    def _explode(*_a, **_k):
        raise AssertionError("subprocess.run must not be called again: result is cached")

    monkeypatch.setattr(subprocess, "run", _explode)
    assert mediapipe_hands_is_safe("hand_landmarker.task") is True  # cached, no explosion

    monkeypatch.setattr(subprocess, "run", _run)
    assert mediapipe_hands_is_safe("hand_landmarker.task", force=True) is True
    assert calls["n"] == 2


def test_factory_falls_back_to_null_when_the_probe_says_unsafe(monkeypatch, _reset_probe_cache) -> None:
    """The regression test for the whole crash class: if the probe finds the
    hand graph unsafe, the factory must step down to NullHandTracker rather
    than ever constructing a HandLandmarker in this process.

    A raising mock is not enough here: create_hand_tracker's chain loop wraps
    every builder in a broad ``except Exception: ... continue``, so if the
    probe gate in ``_build_mediapipe`` were ever deleted, the mock would still
    get constructed, still raise, and that exception would just be absorbed
    and logged like any other backend failure -- the test would keep passing
    for the wrong reason. A call counter makes "never called" distinguishable
    from "called and its exception was swallowed".
    """
    import zoomblur.hands as hands_module
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    monkeypatch.setattr(hands_module, "find_hand_model", lambda: pathlib.Path("/fake/hand_landmarker.task"))
    monkeypatch.setattr(hands_module, "mediapipe_hands_is_safe", lambda *_a, **_k: False)

    calls = {"n": 0}

    def _record(**_kwargs):
        calls["n"] += 1
        raise AssertionError("MediaPipeHandTracker must not be constructed when the probe says unsafe")

    monkeypatch.setattr(hands_module, "MediaPipeHandTracker", _record)

    tracker = create_hand_tracker("mediapipe")
    assert calls["n"] == 0, "the probe gate was bypassed: MediaPipeHandTracker was constructed"
    assert isinstance(tracker, NullHandTracker)
    tracker.close()


def test_available_hand_backends_default_does_not_call_the_probe(monkeypatch) -> None:
    import importlib.util

    import zoomblur.hands as hands_module
    from zoomblur.hands import available_hand_backends

    # mediapipe is an optional extra; fake it "installed" so this test's
    # outcome doesn't depend on whether it's actually present on this machine.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "mediapipe" else None)
    monkeypatch.setattr(hands_module, "find_hand_model", lambda: pathlib.Path("/fake/hand_landmarker.task"))

    def _explode(*_a, **_k):
        raise AssertionError("the cheap default probe must never call mediapipe_hands_is_safe")

    monkeypatch.setattr(hands_module, "mediapipe_hands_is_safe", _explode)
    assert "mediapipe" in available_hand_backends()


def test_available_hand_backends_deep_calls_the_probe(monkeypatch) -> None:
    import importlib.util

    import zoomblur.hands as hands_module
    from zoomblur.hands import available_hand_backends

    # mediapipe is an optional extra; fake it "installed" so this test's
    # outcome doesn't depend on whether it's actually present on this machine.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "mediapipe" else None)
    monkeypatch.setattr(hands_module, "find_hand_model", lambda: pathlib.Path("/fake/hand_landmarker.task"))

    calls = {"n": 0}

    def _safe(*_a, **_k):
        calls["n"] += 1
        return False

    monkeypatch.setattr(hands_module, "mediapipe_hands_is_safe", _safe)
    backends = available_hand_backends(deep=True)
    assert calls["n"] == 1
    assert "mediapipe" not in backends
