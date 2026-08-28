# Fingertip Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fifth pipeline stage that detects hands and reports five fingertips each, drawn as coloured dots in the local preview only — the virtual-camera output stays untouched.

**Architecture:** A new `zoomblur/hands.py` mirrors the proven shape of `zoomblur/segmentation.py` (protocol + MediaPipe backend + null backend + never-raising factory). A new `zoomblur/overlay.py` holds a pure drawing function. `Pipeline` gains one injectable collaborator, a `track` stage and a `fingertips` property; `PreviewWindow` reads that property and draws. Nothing writes to the outgoing frame.

**Tech Stack:** Python 3.11+, numpy, opencv-python (`cv2`), mediapipe (optional extra), pytest.

**Spec:** `docs/superpowers/specs/2026-08-27-fingertip-tracking-design.md`

## Global Constraints

- Python **3.11+**. Use `from __future__ import annotations` at the top of every module, as every existing module does.
- **The test suite must pass on a machine with no camera, no virtual-camera backend and no mediapipe.** Never import `mediapipe` at test module scope; fake it via `sys.modules`.
- `hands.py` and `overlay.py` import only `numpy` and `cv2` at module scope. `mediapipe` is imported **inside** the constructor that needs it.
- **Nothing in this feature ever downloads anything.** Model files are used only if already on disk. `setup.sh`/`setup.ps1` do downloads; library code does not.
- `create_hand_tracker()` **never raises**, matching `create_segmenter()`.
- **A hand-tracking fault must never stop the camera.** Tracker exceptions are caught, logged and swallowed.
- The frame passed to `sink.send()` must be **byte-identical** to today whether tracking is on or off.
- Fingertip coordinates are **normalized floats in `[0, 1]`**, never pixels.
- Exactly **5** tips per hand, ordered thumb → pinky.
- Existing public signatures do not change. In particular, `on_frame(frame, timings)` keeps its two-argument shape.
- Match the surrounding style: module docstring with a "Design contract" section, `__all__`, `Final` constants, `# noqa: BLE001` on deliberate broad excepts, `# noqa: PLC0415` on deliberately-lazy imports.
- Run tests with `.venv/bin/python -m pytest` from the project root.

---

### Task 0: Put the project under version control

The project has a `.gitignore` but **no `.git` directory**, so none of the commit steps in this plan can run yet. This task fixes that first.

**If the user has said they do not want a git repository here, skip this task and skip every "Commit" step in the plan.** Nothing else depends on it.

**Files:**
- Create: `.git/` (via `git init`)

**Interfaces:**
- Consumes: nothing
- Produces: a working `git commit` for every later task

- [ ] **Step 1: Confirm there is no repository yet**

```bash
git rev-parse --is-inside-work-tree
```

Expected: `fatal: not a git repository`. If it instead prints `true`, this task is already done — skip to Task 1.

- [ ] **Step 2: Initialise the repository**

```bash
git init
git add -A
git status --short | head -20
```

Verify `.venv/`, `.pytest_cache/` and `zoomblur.egg-info/` are **not** listed. If they are, stop and check `.gitignore` before committing.

- [ ] **Step 3: Commit the existing tree**

```bash
git commit -m "chore: initial commit of existing ZoomBlur tree"
```

- [ ] **Step 4: Verify the baseline suite passes before changing anything**

```bash
.venv/bin/python -m pytest -q
```

Expected: all tests pass. **If anything fails here, stop and report it** — a red baseline makes every later task's result unreadable.

---

### Task 1: `Fingertips`, the `HandTracker` protocol and `NullHandTracker`

The data type and the always-available backend. No mediapipe, no model, no drawing.

**Files:**
- Create: `zoomblur/hands.py`
- Test: `tests/test_hands.py`

**Interfaces:**
- Consumes: `conftest.make_frame(width, height, seed)`
- Produces:
  - `Fingertips(tips: tuple[tuple[float, float], ...], handedness: str, score: float)` — frozen dataclass
  - `THUMB=0, INDEX=1, MIDDLE=2, RING=3, PINKY=4` — `Final[int]` indices into `.tips`
  - `HandTracker` — Protocol with `track(frame_bgr) -> tuple[Fingertips, ...]` and `close() -> None`
  - `NullHandTracker(*, fake: bool = False, max_hands: int = 2)` with `.name == "none"`
  - `HAND_BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "none")`
  - `_LANDMARK_TIPS: Final[tuple[int, ...]] = (4, 8, 12, 16, 20)`
  - `_MIN_HANDS = 1`, `_MAX_HANDS = 4`, `_INFERENCE_WIDTH = 256`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_hands.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'zoomblur.hands'`

- [ ] **Step 3: Write the minimal implementation**

Create `zoomblur/hands.py`:

```python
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
from typing import Any, Final, Protocol, Sequence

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
    return int(frame_bgr.shape[1]), int(frame_bgr.shape[0])


def _clamp01(value: float) -> float:
    """Clamp a coordinate into ``[0, 1]``."""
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add zoomblur/hands.py tests/test_hands.py
git commit -m "feat(hands): add Fingertips, HandTracker protocol and NullHandTracker"
```

---

### Task 2: Hand-model discovery

Find a cached `hand_landmarker.task`, and report whether the mediapipe backend is usable.

**Files:**
- Modify: `zoomblur/hands.py` (append to the helpers section)
- Test: `tests/test_hands.py` (append)

**Interfaces:**
- Consumes: `zoomblur.segmentation.cache_dir`, `zoomblur.segmentation._find_model`
- Produces:
  - `find_hand_model() -> pathlib.Path | None`
  - `available_hand_backends() -> list[str]`

**Note on the private import:** `_find_model(env_var, suffix, prefer)` in `segmentation.py` is a generic "find a model file on disk by suffix, preferring these name tokens" helper that already handles the env-var override, the unreadable-directory case and deterministic sort order. Reusing it from a sibling module in the same package is the DRY choice; duplicating those 30 lines to avoid one underscore is not. Import it with a comment saying so.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hands.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q -k "model or backends"`
Expected: FAIL — `ImportError: cannot import name 'find_hand_model'`

- [ ] **Step 3: Write the minimal implementation**

Append to `zoomblur/hands.py`, after the `_clamp_confidence` helper:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add zoomblur/hands.py tests/test_hands.py
git commit -m "feat(hands): locate a cached hand_landmarker.task and probe backends"
```

---

### Task 3: `MediaPipeHandTracker`

The real backend, tested against a fake `mediapipe` module so the suite never needs the real one.

**Files:**
- Modify: `zoomblur/hands.py`
- Test: `tests/test_hands.py` (append)

**Interfaces:**
- Consumes: `Fingertips`, `_LANDMARK_TIPS`, `_validate_bgr`, `find_hand_model`, `_clamp_hands`, `_clamp_confidence`, `_INFERENCE_WIDTH`, `_TIMESTAMP_STEP_MS`
- Produces: `MediaPipeHandTracker(*, max_hands=2, confidence=0.5, model_path=None, inference_width=_INFERENCE_WIDTH)` with `.name == "mediapipe"`, raising `ImportError` when mediapipe or the model is missing

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hands.py`:

```python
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


def _install_fake_mediapipe(monkeypatch, result, landmarker_box) -> None:
    """Put a minimal fake ``mediapipe`` into ``sys.modules``.

    Only the handful of attributes :class:`MediaPipeHandTracker` actually
    touches are provided; anything it starts using beyond these will fail
    loudly here rather than silently passing against a permissive mock.
    """
    import sys
    import types

    landmarker = _FakeLandmarker(result)
    landmarker_box.append(landmarker)

    vision = types.ModuleType("mediapipe.tasks.python.vision")

    class _RunningMode:
        VIDEO = "video"

    class _HandLandmarkerOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _HandLandmarker:
        @staticmethod
        def create_from_options(options):
            landmarker.options = options
            return landmarker

    vision.RunningMode = _RunningMode
    vision.HandLandmarkerOptions = _HandLandmarkerOptions
    vision.HandLandmarker = _HandLandmarker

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
            self.image_format = image_format
            self.data = data

    mp.ImageFormat = _ImageFormat
    mp.Image = _Image
    mp.tasks = tasks

    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", mp_python)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", vision)


def _twenty_one_landmarks() -> list:
    """21 landmarks whose coordinates encode their own index, so a test can
    prove exactly which five survived the reduction."""
    return [_FakeLandmark(i / 100.0, i / 200.0) for i in range(21)]


def test_mediapipe_tracker_keeps_only_the_five_fingertip_landmarks(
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
    # Landmarks 4, 8, 12, 16, 20 -> x == index/100, in that order.
    assert hands[0].tips == (
        (0.04, 0.02),
        (0.08, 0.04),
        (0.12, 0.06),
        (0.16, 0.08),
        (0.20, 0.10),
    )
    assert hands[0].handedness == "Left"
    assert hands[0].score == pytest.approx(0.97)


def test_mediapipe_tracker_reports_no_hands_when_the_model_finds_none(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe(monkeypatch, _FakeResult([], []), box)

    tracker = MediaPipeHandTracker(model_path=model)
    assert tracker.track(make_frame(96, 64)) == ()
    tracker.close()


def test_mediapipe_timestamps_strictly_increase(tmp_path, monkeypatch) -> None:
    """MediaPipe's VIDEO mode rejects a non-increasing timestamp, and a wall
    clock can repeat or go backwards.  A frame counter cannot."""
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

    box: list = []
    _install_fake_mediapipe(monkeypatch, _FakeResult([], []), box)
    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)

    with pytest.raises(ImportError):
        MediaPipeHandTracker()


def test_mediapipe_close_is_idempotent_and_releases_the_handle(
    tmp_path, monkeypatch
) -> None:
    from zoomblur.hands import MediaPipeHandTracker

    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"fake")
    box: list = []
    _install_fake_mediapipe(monkeypatch, _FakeResult([], []), box)

    tracker = MediaPipeHandTracker(model_path=model)
    tracker.close()
    tracker.close()
    assert box[0].closed == 1
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q -k mediapipe`
Expected: FAIL — `ImportError: cannot import name 'MediaPipeHandTracker'`

- [ ] **Step 3: Write the minimal implementation**

Append to `zoomblur/hands.py`, after `NullHandTracker`:

```python
class MediaPipeHandTracker:
    """MediaPipe ``tasks.vision.HandLandmarker`` in VIDEO mode, fingertips only.

    Needs a ``hand_landmarker.task`` file that is **already on disk**
    (``$ZOOMBLUR_HAND_MODEL`` or ``~/.cache/zoomblur``); nothing is ever
    downloaded.  The frame is downscaled to :data:`_INFERENCE_WIDTH` px wide
    *preserving aspect ratio*, which is what makes MediaPipe's normalized output
    equally valid against the full frame — no rescaling on the way out.

    Raises
    ------
    ImportError
        If ``mediapipe`` is not installed, no model file can be found, or the
        landmarker cannot be constructed.  :func:`create_hand_tracker` treats
        that as "step down the chain".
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

        model = pathlib.Path(model_path).expanduser() if model_path else find_hand_model()
        if model is None or not model.is_file():
            from zoomblur.segmentation import cache_dir  # noqa: PLC0415

            raise ImportError(
                "no hand landmarker model found; put hand_landmarker.task in "
                f"{cache_dir()} or point {ENV_HAND_MODEL} at one"
            )
        self.model_path = model
        self._landmarker = self._build(mp, model)
        logger.info("Hand tracker: mediapipe (%s, max_hands=%d)", model.name, self.max_hands)

    # -- construction ------------------------------------------------------ #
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

    # -- hot path ---------------------------------------------------------- #
    def track(self, frame_bgr: np.ndarray) -> tuple[Fingertips, ...]:
        _validate_bgr(frame_bgr)
        if self._landmarker is None:  # pragma: no cover - closed tracker
            return ()
        small = self._downscaled(frame_bgr)
        rgb = self._to_rgb(small)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # A frame counter, not a wall clock: MediaPipe's VIDEO mode rejects a
        # timestamp that does not strictly increase, and a wall clock can repeat
        # (coarse timer) or go backwards (NTP step).
        self._frame_index += 1
        result = self._landmarker.detect_for_video(
            image, self._frame_index * _TIMESTAMP_STEP_MS
        )
        return self._to_fingertips(result)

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
        """Reduce MediaPipe's 21 landmarks per hand to the five fingertips.

        This is where "just fingertips" stops being a rendering choice and
        becomes a contract: the other sixteen never leave this function, so no
        downstream code can quietly start depending on them.
        """
        landmarks = getattr(result, "hand_landmarks", None) or []
        handedness = getattr(result, "handedness", None) or []
        out: list[Fingertips] = []
        for position, hand in enumerate(landmarks):
            if len(hand) <= _LANDMARK_TIPS[-1]:
                # A truncated result is dropped rather than indexed off the end.
                logger.debug("Skipping a hand with only %d landmarks", len(hand))
                continue
            tips = tuple(
                (_clamp01(float(hand[i].x)), _clamp01(float(hand[i].y)))
                for i in _LANDMARK_TIPS
            )
            label, score = "Unknown", 0.0
            if position < len(handedness) and handedness[position]:
                category = handedness[position][0]
                label = str(getattr(category, "category_name", "") or "Unknown")
                score = float(getattr(category, "score", 0.0) or 0.0)
            out.append(Fingertips(tips=tips, handedness=label, score=score))
        return tuple(out)

    # -- teardown ---------------------------------------------------------- #
    def close(self) -> None:
        """Release the native graph.  Safe to call more than once."""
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

    def __enter__(self) -> "MediaPipeHandTracker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MediaPipeHandTracker(max_hands={self.max_hands}, width={self.inference_width})"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q`
Expected: PASS (18 tests)

- [ ] **Step 5: Commit**

```bash
git add zoomblur/hands.py tests/test_hands.py
git commit -m "feat(hands): add the MediaPipe HandLandmarker backend, fingertips only"
```

---

### Task 4: `create_hand_tracker` — the never-raising factory

**Files:**
- Modify: `zoomblur/hands.py`
- Test: `tests/test_hands.py` (append)

**Interfaces:**
- Consumes: `HAND_BACKENDS`, `MediaPipeHandTracker`, `NullHandTracker`, `_clamp_hands`, `_clamp_confidence`
- Produces: `create_hand_tracker(name="auto", *, max_hands=2, confidence=0.5) -> HandTracker`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_hands.py`:

```python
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
    """A backend that raises something other than ImportError must not escape."""
    import zoomblur.hands as hands_module
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    def _explode(**_kwargs):
        raise RuntimeError("native library segfaulted politely")

    monkeypatch.setattr(hands_module, "MediaPipeHandTracker", _explode)
    tracker = create_hand_tracker("auto")
    assert isinstance(tracker, NullHandTracker)
    tracker.close()


def test_factory_honours_an_explicit_none_backend() -> None:
    from zoomblur.hands import NullHandTracker, create_hand_tracker

    tracker = create_hand_tracker("none")
    assert isinstance(tracker, NullHandTracker)
    tracker.close()


def test_factory_falls_back_to_auto_on_an_unknown_backend_name() -> None:
    from zoomblur.hands import create_hand_tracker

    tracker = create_hand_tracker("banana")
    assert tracker is not None
    tracker.close()


def test_factory_clamps_max_hands() -> None:
    from zoomblur.hands import create_hand_tracker

    tracker = create_hand_tracker("none", max_hands=99)
    assert tracker.max_hands == 4
    tracker.close()

    tracker = create_hand_tracker("none", max_hands=0)
    assert tracker.max_hands == 1
    tracker.close()


def test_the_null_fallback_is_not_the_fake_one() -> None:
    """The regression guard for the design's central choice: a machine with no
    model must show NO dots, not convincing fake ones."""
    from zoomblur.hands import create_hand_tracker

    tracker = create_hand_tracker("none")
    assert tracker.fake is False
    assert tracker.track(make_frame(96, 64)) == ()
    tracker.close()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q -k factory`
Expected: FAIL — `ImportError: cannot import name 'create_hand_tracker'`

- [ ] **Step 3: Write the minimal implementation**

Append to `zoomblur/hands.py`:

```python
def create_hand_tracker(
    name: str = "auto",
    *,
    max_hands: int = 2,
    confidence: float = 0.5,
) -> HandTracker:
    """Build a hand tracker, **never raising**.

    ``"auto"`` walks ``mediapipe -> none``.  An explicit backend is tried first
    and, if it cannot be built (no mediapipe, no model, a native library that
    fails to load), the chain continues to the next one rather than propagating
    — the pipeline must keep streaming whatever happens here.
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

    builders = {
        "mediapipe": lambda: MediaPipeHandTracker(max_hands=hands, confidence=threshold),
        "none": lambda: NullHandTracker(max_hands=hands),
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
    return NullHandTracker(max_hands=hands)
```

Note: `builders["mediapipe"]` refers to `MediaPipeHandTracker` through the module globals, which is what lets `test_factory_never_raises_when_a_backend_blows_up` monkeypatch it.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_hands.py -q`
Expected: PASS (24 tests)

- [ ] **Step 5: Commit**

```bash
git add zoomblur/hands.py tests/test_hands.py
git commit -m "feat(hands): add the never-raising create_hand_tracker factory"
```

---

### Task 5: `overlay.py` — drawing the fingertips

**Files:**
- Create: `zoomblur/overlay.py`
- Test: `tests/test_overlay.py`

**Interfaces:**
- Consumes: `zoomblur.hands.Fingertips`
- Produces: `draw_fingertips(canvas, hands, *, mirrored=False, radius=6) -> np.ndarray`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_overlay.py`:

```python
"""Tests for :mod:`zoomblur.overlay` — the fingertip drawing function.

Drawing is pure and synchronous, so these tests assert on pixels directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from zoomblur.hands import Fingertips
from zoomblur.overlay import draw_fingertips


def _blank(width: int = 100, height: int = 100) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _one_hand(x: float, y: float) -> tuple[Fingertips, ...]:
    """A hand whose five tips are all at the same point, for unambiguous asserts."""
    return (Fingertips(tips=((x, y),) * 5, handedness="Right", score=1.0),)


def test_drawing_nothing_leaves_the_canvas_untouched() -> None:
    canvas = _blank()
    before = canvas.copy()
    result = draw_fingertips(canvas, ())
    assert np.array_equal(result, before)


def test_a_fingertip_changes_pixels_near_its_position() -> None:
    canvas = _blank()
    draw_fingertips(canvas, _one_hand(0.25, 0.5), radius=4)
    # 0.25 of 99 == column 25 (rounded), row 50.
    assert canvas[50, 25].any()


def test_mirroring_flips_x_and_only_x() -> None:
    """mirror_preview defaults to True, so the canvas arrives already flipped;
    drawing at the raw x would put every dot on the wrong side of the image."""
    plain = _blank()
    draw_fingertips(plain, _one_hand(0.25, 0.5), radius=4)

    mirrored = _blank()
    draw_fingertips(mirrored, _one_hand(0.25, 0.5), mirrored=True, radius=4)

    assert plain[50, 25].any()
    assert mirrored[50, 74].any()
    assert not mirrored[50, 25].any()


def test_out_of_range_points_are_skipped_not_clamped() -> None:
    """A clamped point renders a dot pinned to the frame edge, which reads as a
    tracked finger that is not there."""
    canvas = _blank()
    draw_fingertips(canvas, (Fingertips(tips=((1.8, 0.5),) * 5),), radius=4)
    assert not canvas.any()


def test_nan_coordinates_are_skipped() -> None:
    canvas = _blank()
    draw_fingertips(canvas, (Fingertips(tips=((float("nan"), 0.5),) * 5),), radius=4)
    assert not canvas.any()


def test_the_canvas_is_mutated_in_place_and_returned() -> None:
    canvas = _blank()
    result = draw_fingertips(canvas, _one_hand(0.5, 0.5))
    assert result is canvas


def test_each_finger_gets_a_distinct_colour() -> None:
    """Colour-coding is how you eyeball whether the thumb->pinky order is right."""
    canvas = _blank(200, 100)
    tips = tuple((0.1 + 0.15 * i, 0.5) for i in range(5))
    draw_fingertips(canvas, (Fingertips(tips=tips),), radius=3)

    colours = {tuple(int(c) for c in canvas[50, int(round(x * 199))]) for x, _ in tips}
    assert len(colours) == 5


def test_a_non_bgr_canvas_is_rejected() -> None:
    with pytest.raises(ValueError):
        draw_fingertips(np.zeros((10, 10), dtype=np.uint8), _one_hand(0.5, 0.5))


def test_two_hands_are_both_drawn() -> None:
    canvas = _blank()
    hands = (
        Fingertips(tips=((0.2, 0.2),) * 5),
        Fingertips(tips=((0.8, 0.8),) * 5),
    )
    draw_fingertips(canvas, hands, radius=4)
    assert canvas[20, 20].any()
    assert canvas[79, 79].any()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_overlay.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'zoomblur.overlay'`

- [ ] **Step 3: Write the minimal implementation**

Create `zoomblur/overlay.py`:

```python
"""Drawing fingertip markers onto a frame.

One pure function, no state, no imports beyond ``cv2``/``numpy``.  It lives in
its own module rather than inside :mod:`zoomblur.ui` because the planned AR work
will want to draw into the *outgoing* frame from :mod:`zoomblur.pipeline`, which
is then one call rather than a refactor.

Design contract
---------------
* :func:`draw_fingertips` mutates the canvas it is handed and returns it.
* Points outside ``[0, 1]`` — and NaN — are skipped, never clamped.  A clamped
  point renders a dot pinned to the frame edge, which reads as a tracked finger
  that is not there.
* ``mirrored`` exists because :class:`~zoomblur.ui.PreviewWindow` flips the
  canvas before the overlay runs.  Without it every dot lands on the wrong side.
"""

from __future__ import annotations

from typing import Final, Sequence

import cv2
import numpy as np

from zoomblur.hands import Fingertips

__all__ = ["draw_fingertips", "TIP_COLORS"]

#: One BGR colour per fingertip, thumb -> pinky.  Distinct hues are what let you
#: check the finger ordering at a glance instead of trusting it.
TIP_COLORS: Final[tuple[tuple[int, int, int], ...]] = (
    (80, 80, 255),    # thumb  - red
    (80, 200, 255),   # index  - orange
    (80, 255, 255),   # middle - yellow
    (120, 255, 120),  # ring   - green
    (255, 180, 80),   # pinky  - blue
)


def draw_fingertips(
    canvas: np.ndarray,
    hands: Sequence[Fingertips],
    *,
    mirrored: bool = False,
    radius: int = 6,
) -> np.ndarray:
    """Draw a colour-coded dot at every fingertip in ``hands``.

    Parameters
    ----------
    canvas:
        An HxWx3 BGR image, mutated in place.
    hands:
        Trackers' output; each :class:`~zoomblur.hands.Fingertips` carries five
        normalized ``(x, y)`` pairs.
    mirrored:
        Pass ``True`` when ``canvas`` has already been horizontally flipped, so
        ``x`` is drawn at ``1 - x``.  Note that handedness inverts under
        mirroring too — a hand the model called "Left" appears on the right —
        and this function deliberately does not relabel it.
    radius:
        Dot radius in pixels.  Each dot gets a black rim so it stays visible
        against a similarly-coloured background.
    """
    if not isinstance(canvas, np.ndarray) or canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError(
            f"canvas must be an HxWx3 BGR image; got shape "
            f"{getattr(canvas, 'shape', type(canvas).__name__)}"
        )
    if not hands:
        return canvas

    height, width = canvas.shape[:2]
    dot = max(1, int(radius))
    for hand in hands:
        for index, point in enumerate(getattr(hand, "tips", ())):
            x, y = float(point[0]), float(point[1])
            # NaN fails both comparisons, so this skips it too.
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            px = int(round((1.0 - x if mirrored else x) * (width - 1)))
            py = int(round(y * (height - 1)))
            colour = TIP_COLORS[index % len(TIP_COLORS)]
            cv2.circle(canvas, (px, py), dot + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), dot, colour, -1, cv2.LINE_AA)
    return canvas
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_overlay.py -q`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add zoomblur/overlay.py tests/test_overlay.py
git commit -m "feat(overlay): draw colour-coded fingertip markers"
```

---

### Task 6: Settings fields

**Files:**
- Modify: `zoomblur/config.py`
- Test: `tests/test_config.py` (append)

**Interfaces:**
- Consumes: nothing new
- Produces: `Settings.hand_tracking: bool = False`, `Settings.max_hands: int = 2`, `Settings.hand_confidence: float = 0.5`, plus `_MIN_HANDS = 1` / `_MAX_HANDS = 4` in `config.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_config.py`:

```python
# --------------------------------------------------------------------------- #
# hand tracking
# --------------------------------------------------------------------------- #
def test_hand_tracking_is_off_by_default() -> None:
    """Tracking is CPU an ordinary blur session should not pay for."""
    assert Settings().hand_tracking is False
    assert Settings().max_hands == 2
    assert Settings().hand_confidence == 0.5


def test_max_hands_is_clamped() -> None:
    assert Settings(max_hands=99).clamped().max_hands == 4
    assert Settings(max_hands=0).clamped().max_hands == 1
    assert Settings(max_hands="nonsense").clamped().max_hands == 2


def test_hand_confidence_is_clamped() -> None:
    assert Settings(hand_confidence=5.0).clamped().hand_confidence == 1.0
    assert Settings(hand_confidence=-1.0).clamped().hand_confidence == 0.0
    assert Settings(hand_confidence=float("nan")).clamped().hand_confidence == 0.5


def test_hand_tracking_coerces_loose_json_values() -> None:
    assert Settings(hand_tracking="yes").clamped().hand_tracking is True
    assert Settings(hand_tracking="off").clamped().hand_tracking is False


def test_hand_settings_round_trip_through_json(tmp_path) -> None:
    path = tmp_path / "config.json"
    original = Settings(hand_tracking=True, max_hands=3, hand_confidence=0.75)
    save_settings(original, path)
    loaded = load_settings(path)
    assert loaded.hand_tracking is True
    assert loaded.max_hands == 3
    assert loaded.hand_confidence == pytest.approx(0.75)


def test_a_config_written_before_this_feature_still_loads(tmp_path) -> None:
    """Old files have none of the three keys; they must load with defaults."""
    path = tmp_path / "config.json"
    path.write_text('{"blur_strength": 42, "camera_index": 1}', encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.blur_strength == 42
    assert loaded.hand_tracking is False
    assert loaded.max_hands == 2
```

Check the imports at the top of `tests/test_config.py` already cover `Settings`, `load_settings`, `save_settings` and `pytest`; add any that are missing.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_config.py -q -k hand`
Expected: FAIL — `TypeError: Settings.__init__() got an unexpected keyword argument 'hand_tracking'`

- [ ] **Step 3: Write the minimal implementation**

In `zoomblur/config.py`, add two constants next to the other range limits (after `_MAX_SMOOTHING`):

```python
_MIN_HANDS: Final[int] = 1
_MAX_HANDS: Final[int] = 4
```

Add three fields to the `Settings` dataclass, after `mirror_preview`:

```python
    # -- fingertip tracking (preview-only; see docs/superpowers/specs) ------
    hand_tracking: bool = False
    max_hands: int = 2
    hand_confidence: float = 0.5
```

And add three lines to the `Settings(...)` construction inside `clamped()`, after `mirror_preview=...`:

```python
            hand_tracking=_to_bool(self.hand_tracking, defaults["hand_tracking"]),
            max_hands=_clamp_int(self.max_hands, _MIN_HANDS, _MAX_HANDS, defaults["max_hands"]),
            hand_confidence=_clamp_float(
                self.hand_confidence, 0.0, 1.0, defaults["hand_confidence"]
            ),
```

No other change is needed: `to_dict`, `from_dict` and `replace` all derive from `fields(Settings)`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_config.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add zoomblur/config.py tests/test_config.py
git commit -m "feat(config): add hand_tracking, max_hands and hand_confidence settings"
```

---

### Task 7: Pipeline integration — the `track` stage

The largest task, and the only one that edits existing hot-loop code.

**Files:**
- Modify: `zoomblur/pipeline.py`
- Test: `tests/conftest.py` (add a fake tracker), `tests/test_pipeline.py` (append + fix existing stage assertions)

**Interfaces:**
- Consumes: `zoomblur.hands.create_hand_tracker`, `zoomblur.hands.Fingertips`, `Settings.hand_tracking` / `.max_hands` / `.hand_confidence`
- Produces:
  - `_STAGES == ("capture", "segment", "track", "blur", "send", "total")`
  - `StageTimings.track: float = 0.0`
  - `Pipeline(..., hand_tracker: Any | None = None)`
  - `Pipeline.fingertips -> tuple[Fingertips, ...]` (starts `()`)
  - `Pipeline.hand_tracker -> Any | None`

- [ ] **Step 1: Add the fake tracker to conftest**

Append to `tests/conftest.py`, in the "pipeline collaborators" section:

```python
class FakeHandTracker:
    """A :class:`zoomblur.hands.HandTracker` stand-in.

    ``raises`` makes every :meth:`track` call fail, which is how the suite
    proves a broken tracker cannot stop the camera.
    """

    name = "fake"

    def __init__(
        self,
        hands: tuple = (),
        *,
        raises: BaseException | None = None,
    ) -> None:
        self.hands = hands
        self.raises = raises
        self.calls = 0
        self.closes = 0
        self.frames: list[Any] = []

    def track(self, frame_bgr: np.ndarray) -> tuple:
        self.calls += 1
        self.frames.append(frame_bgr)
        if self.raises is not None:
            raise self.raises
        return self.hands

    def close(self) -> None:
        self.closes += 1
```

- [ ] **Step 2: Write the failing tests**

Append to `tests/test_pipeline.py`:

```python
# --------------------------------------------------------------------------- #
# fingertip tracking
# --------------------------------------------------------------------------- #
def _tracking_settings(**kwargs):
    """Base settings with tracking on and a tiny frame, for the tests below."""
    return Settings(
        width=96, height=64, fps=30, hand_tracking=True, **kwargs
    ).clamped()


def test_track_is_a_timed_stage() -> None:
    from zoomblur.pipeline import _STAGES

    assert "track" in _STAGES
    assert _STAGES.index("track") == _STAGES.index("segment") + 1
    assert _STAGES.index("track") < _STAGES.index("blur")


def test_the_tracker_is_called_once_per_frame() -> None:
    from zoomblur.hands import Fingertips

    tracker = FakeHandTracker((Fingertips(tips=((0.5, 0.5),) * 5),))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=3)
    assert tracker.calls == 3


def test_fingertips_are_published_on_the_pipeline() -> None:
    from zoomblur.hands import Fingertips

    hand = Fingertips(tips=((0.25, 0.75),) * 5, handedness="Left", score=0.9)
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=FakeHandTracker((hand,)),
    )
    assert pipeline.fingertips == ()  # valid before the first frame
    with pipeline:
        pipeline.run(max_frames=1)
    assert pipeline.fingertips == (hand,)


def test_the_tracker_sees_the_sharp_frame_not_the_blurred_one() -> None:
    """Tracking a blurred image would be slower to converge and simply wrong."""
    tracker = FakeHandTracker()
    sink = RecordingSink()
    pipeline = Pipeline(
        _tracking_settings(blur_strength=100),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
    # The frame handed to the tracker is not the one that reached the sink.
    assert not np.array_equal(tracker.frames[0], sink.frames[0])


def test_tracking_disabled_never_calls_the_tracker_and_costs_nothing() -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        Settings(width=96, height=64, hand_tracking=False).clamped(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=3)
    assert tracker.calls == 0
    assert stats.stage("track")["mean"] == 0.0


def test_tracking_runs_even_with_the_blur_off() -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        _tracking_settings(blur_enabled=False),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=2)
    assert tracker.calls == 2


def test_a_permanently_broken_tracker_does_not_stop_the_camera() -> None:
    """The regression test for the failure-counter hazard: routing tracker
    errors through _log_frame_failure would trip _MAX_CONSECUTIVE_FAILURES and
    abort the pipeline, which is the exact opposite of the rule."""
    from zoomblur.pipeline import _MAX_CONSECUTIVE_FAILURES

    frames = _MAX_CONSECUTIVE_FAILURES + 10
    sink = RecordingSink()
    tracker = FakeHandTracker(raises=RuntimeError("landmarker exploded"))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=frames)

    assert stats.total_frames == frames
    assert len(sink.frames) == frames
    assert pipeline.last_error is None


def test_a_failing_tracker_leaves_the_previous_fingertips_in_place() -> None:
    from zoomblur.hands import Fingertips

    hand = Fingertips(tips=((0.5, 0.5),) * 5)
    tracker = FakeHandTracker((hand,))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
        assert pipeline.fingertips == (hand,)
        tracker.raises = RuntimeError("gone")
        pipeline.run(max_frames=1)
        assert pipeline.fingertips == (hand,)


def test_close_closes_an_owned_tracker_but_not_an_injected_one() -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
    pipeline.close()
    assert tracker.closes == 0  # injected: the caller owns it


def test_turning_tracking_on_mid_run_builds_a_tracker() -> None:
    pipeline = Pipeline(
        Settings(width=96, height=64, hand_tracking=False).clamped(),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        assert pipeline.hand_tracker is None
        pipeline.update_settings(hand_tracking=True)
        assert pipeline.hand_tracker is not None
        pipeline.run(max_frames=1)


def test_changing_max_hands_retires_the_old_tracker() -> None:
    pipeline = Pipeline(
        _tracking_settings(max_hands=2),
        source=FakeSource(96, 64),
        sink=RecordingSink(),
        segmenter=FakeSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        first = pipeline.hand_tracker
        pipeline.update_settings(max_hands=4)
        pipeline.run(max_frames=1)
        assert pipeline.hand_tracker is not first
```

Add `FakeHandTracker` to the `from conftest import ...` line at the top of `tests/test_pipeline.py`, and `import numpy as np` if it is not already there.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -q -k "track or fingertip"`
Expected: FAIL — `TypeError: Pipeline.__init__() got an unexpected keyword argument 'hand_tracker'`

- [ ] **Step 4: Update `_STAGES`, `StageTimings` and `Stats.format_line`**

In `zoomblur/pipeline.py`:

```python
_STAGES: tuple[str, ...] = ("capture", "segment", "track", "blur", "send", "total")
```

Add a field to `StageTimings`, immediately after `segment`:

```python
    track: float = 0.0
```

In `Stats.format_line`, add `"track"` to the explicit tuple so `--benchmark` prints it:

```python
        for name in ("capture", "segment", "track", "blur", "send"):
```

(`name[:3]` renders it as `tra`, consistent with `cap`/`seg`.)

- [ ] **Step 5: Run the existing pipeline tests and fix the fallout**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -q`

Expected: some existing tests fail because they assert on the stage list or on `as_dict()` keys. **Fix each by adding `track` to the expected set — do not weaken an assertion into a subset check**, or the next stage added would slip through unnoticed. Re-run until only the new tracking tests fail.

- [ ] **Step 6: Add the tracker collaborator to `Pipeline.__init__`**

Add the parameter after `segmenter`:

```python
        hand_tracker: Any | None = None,
```

And in the body, next to the segmenter bookkeeping:

```python
        self._hand_tracker = hand_tracker
        self._owns_hand_tracker = hand_tracker is None
        #: Fingertips from the most recent tracked frame.  Read by the preview;
        #: an immutable tuple replaced by a single assignment, so a reader always
        #: sees one complete frame's worth of points.
        self._fingertips: tuple[Any, ...] = ()
        #: Throttle for tracker-failure logging.  Deliberately separate from
        #: _last_failure_log: tracker faults must not touch the frame-failure
        #: counter (see _track_quietly).
        self._last_track_log = 0.0
```

- [ ] **Step 7: Add the introspection properties**

Next to the existing `segmenter` property:

```python
    @property
    def hand_tracker(self) -> Any | None:
        """The hand tracker, once :meth:`start` has resolved it (or ``None``)."""
        return self._hand_tracker

    @property
    def fingertips(self) -> tuple[Any, ...]:
        """Fingertips from the most recent tracked frame; ``()`` when idle.

        Safe to read from any thread: the value is an immutable tuple swapped in
        by a single assignment.
        """
        return self._fingertips
```

- [ ] **Step 8: Build and rebuild the tracker**

Add next to `_ensure_segmenter` / `_rebuild_segmenter`:

```python
    def _ensure_hand_tracker(self, settings: Settings) -> None:
        """Build a tracker only when tracking is actually on.

        Loading the landmarker costs real time and memory, so a session that
        never enables tracking never pays for it.
        """
        if self._hand_tracker is not None or not settings.hand_tracking:
            return
        self._rebuild_hand_tracker(settings)

    def _rebuild_hand_tracker(self, settings: Settings) -> None:
        """Build a hand tracker for the current settings; never raises."""
        from zoomblur.hands import create_hand_tracker  # noqa: PLC0415

        new = create_hand_tracker(
            "auto",
            max_hands=settings.max_hands,
            confidence=settings.hand_confidence,
        )
        with self._lock:
            old = self._hand_tracker if self._owns_hand_tracker else None
            self._hand_tracker = new
            self._owns_hand_tracker = True
            if old is not None:
                self._retired.append(old)
        logger.debug(
            "Hand tracker rebuilt (max_hands=%d, confidence=%.2f)",
            settings.max_hands,
            settings.hand_confidence,
        )
```

Call it from `start()`, right after `self._ensure_segmenter(settings)`:

```python
            self._ensure_hand_tracker(settings)
```

- [ ] **Step 9: Track in the hot loop**

In `_process_one_frame`, extend the opening lock block to also snapshot the tracker:

```python
        with self._lock:
            settings = self._settings
            post = self._post
            segmenter = self._segmenter
            tracker = self._hand_tracker
```

Then insert this block between the segmentation block and the `if mask is not None:` block:

```python
        # Tracking reads the sharp captured frame and never writes to it, which
        # is what keeps the outgoing feed clean by construction.  It is
        # independent of blur_enabled: you can track with the blur off.
        t_track = t_segment
        if settings.hand_tracking and tracker is not None:
            self._fingertips = self._track_quietly(tracker, frame)
            t_track = time.perf_counter()
```

Update the timings construction at the end of the method:

```python
        timings = StageTimings(
            capture=(t_capture - t_start) * 1000.0,
            segment=(t_segment - t_capture) * 1000.0,
            track=(t_track - t_segment) * 1000.0,
            blur=(t_blur - t_track) * 1000.0,
            send=(t_send - t_blur) * 1000.0,
            total=(t_send - t_start) * 1000.0,
        )
```

Note that `blur` now measures from `t_track`, which equals `t_segment` when tracking is off — so the disabled path reports exactly the same numbers as today.

- [ ] **Step 10: Add `_track_quietly`**

Add next to `_invoke_callback`:

```python
    def _track_quietly(self, tracker: Any, frame: np.ndarray) -> tuple[Any, ...]:
        """Run the tracker; a failure degrades to 'no new points', never a stop.

        This deliberately does **not** go through :meth:`_log_frame_failure`.
        That path drives the ``_MAX_CONSECUTIVE_FAILURES`` counter, so a tracker
        that failed on every frame would abort the pipeline after 60 frames —
        the exact opposite of the rule that a hand-tracking fault must never
        stop the camera.  Losing the dots is acceptable; dropping the meeting is
        not.
        """
        try:
            result = tracker.track(frame)
        except Exception:  # noqa: BLE001 - a tracker bug must not stop the camera
            now = time.monotonic()
            if now - self._last_track_log >= _FAILURE_LOG_INTERVAL:
                self._last_track_log = now
                logger.exception("Hand tracking failed; keeping the previous fingertips")
            return self._fingertips
        return tuple(result) if result else ()
```

- [ ] **Step 11: Rebuild on a live settings change**

In `update_settings`, after the segmenter-rebuild block:

```python
        # max_hands and hand_confidence are baked into the tracker at
        # construction time, so honouring them means rebuilding it.  Turning
        # tracking on for the first time builds one lazily here rather than at
        # start(), so a session that never enables it never pays for the model.
        retrack = (
            old.max_hands != new.max_hands
            or old.hand_confidence != new.hand_confidence
            or (new.hand_tracking and not old.hand_tracking)
        )
        if retrack and self._owns_hand_tracker and self._started:
            self._rebuild_hand_tracker(new)
```

- [ ] **Step 12: Release the tracker**

In `_release`, next to the segmenter teardown:

```python
        if self._hand_tracker is not None and self._owns_hand_tracker:
            self._close_quietly(self._hand_tracker, "hand tracker")
            self._hand_tracker = None
        self._fingertips = ()
```

Also widen the label in `_drain_retired` from `"segmenter"` to `"retired collaborator"`, since it now closes trackers too:

```python
        for obj in retired:
            self._close_quietly(obj, "retired collaborator")
```

- [ ] **Step 13: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS, including all eleven new tracking tests.

- [ ] **Step 14: Verify the output frame is unchanged by tracking**

Run this ad-hoc check to confirm the byte-identical-output constraint:

```bash
.venv/bin/python - <<'PY'
import numpy as np
from conftest import FakeSource, FakeSegmenter, RecordingSink, FakeHandTracker
import sys; sys.path.insert(0, "tests")
from zoomblur.config import Settings
from zoomblur.hands import Fingertips
from zoomblur.pipeline import Pipeline

hand = (Fingertips(tips=((0.5, 0.5),) * 5),)
frames = {}
for tracking in (False, True):
    sink = RecordingSink()
    p = Pipeline(
        Settings(width=96, height=64, hand_tracking=tracking).clamped(),
        source=FakeSource(96, 64), sink=sink, segmenter=FakeSegmenter(),
        hand_tracker=FakeHandTracker(hand),
    )
    with p:
        p.run(max_frames=2)
    frames[tracking] = [f.copy() for f in sink.frames]

assert all(np.array_equal(a, b) for a, b in zip(frames[False], frames[True])), \
    "tracking changed the outgoing frame"
print("OK: outgoing frames are byte-identical with tracking on and off")
PY
```

Expected: `OK: outgoing frames are byte-identical with tracking on and off`

If `conftest` imports fail, run it as `.venv/bin/python -m pytest` with a temporary test file instead — the assertion is what matters, not the harness.

- [ ] **Step 15: Commit**

```bash
git add zoomblur/pipeline.py tests/conftest.py tests/test_pipeline.py
git commit -m "feat(pipeline): add the track stage and publish fingertips"
```

---

### Task 8: Preview integration

**Files:**
- Modify: `zoomblur/ui.py`
- Test: `tests/test_ui.py` (append)

**Interfaces:**
- Consumes: `Pipeline.fingertips`, `overlay.draw_fingertips`, `Settings.mirror_preview` / `.hand_tracking`
- Produces: `t` hotkey, `hands: N` in the HUD, `trk` in the timing line

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_ui.py`:

```python
# --------------------------------------------------------------------------- #
# fingertip overlay
# --------------------------------------------------------------------------- #
def test_t_toggles_hand_tracking() -> None:
    from zoomblur.config import Settings
    from zoomblur.ui import PreviewWindow

    class _StubPipeline:
        def __init__(self) -> None:
            self._settings = Settings(hand_tracking=False).clamped()
            self.fingertips = ()

        @property
        def settings(self):
            return self._settings

        def update_settings(self, **kwargs):
            self._settings = self._settings.replace(**kwargs)
            return self._settings

    pipeline = _StubPipeline()
    window = PreviewWindow(pipeline)
    assert window._handle_key(ord("t")) is True
    assert pipeline.settings.hand_tracking is True
    assert window._handle_key(ord("t")) is True
    assert pipeline.settings.hand_tracking is False


def test_compose_draws_the_fingertips_with_the_mirror_flag() -> None:
    """The canvas is already flipped when the overlay runs, so the mirror flag
    must be passed through or every dot lands on the wrong side."""
    import numpy as np

    import zoomblur.ui as ui_module
    from zoomblur.config import Settings
    from zoomblur.hands import Fingertips
    from zoomblur.ui import PreviewWindow

    hand = Fingertips(tips=((0.25, 0.5),) * 5)

    class _StubPipeline:
        settings = Settings(mirror_preview=True, hand_tracking=True).clamped()
        fingertips = (hand,)

        def update_settings(self, **kwargs):  # pragma: no cover - unused here
            return self.settings

    seen: dict = {}

    def _spy(canvas, hands, *, mirrored=False, radius=6):
        seen["hands"] = hands
        seen["mirrored"] = mirrored
        return canvas

    import zoomblur.overlay as overlay_module

    original = overlay_module.draw_fingertips
    overlay_module.draw_fingertips = _spy
    try:
        window = PreviewWindow(_StubPipeline())
        window.show_hud = False
        window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    finally:
        overlay_module.draw_fingertips = original

    assert seen["hands"] == (hand,)
    assert seen["mirrored"] is True


def test_compose_skips_drawing_when_tracking_is_off() -> None:
    import numpy as np

    from zoomblur.config import Settings
    from zoomblur.hands import Fingertips
    from zoomblur.ui import PreviewWindow

    class _StubPipeline:
        settings = Settings(hand_tracking=False, mirror_preview=False).clamped()
        fingertips = (Fingertips(tips=((0.5, 0.5),) * 5),)

        def update_settings(self, **kwargs):  # pragma: no cover - unused here
            return self.settings

    window = PreviewWindow(_StubPipeline())
    window.show_hud = False
    canvas = window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    assert not canvas.any()


def test_the_legend_mentions_the_tracking_key() -> None:
    from zoomblur.ui import _LEGEND

    assert "t" in _LEGEND and "track" in _LEGEND
```

Match the stub-pipeline style already used in `tests/test_ui.py`; if that file has a shared fake pipeline fixture, reuse it instead of redefining stubs.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ui.py -q -k "track or fingertip or legend"`
Expected: FAIL

- [ ] **Step 3: Update the legend constant**

In `zoomblur/ui.py`:

```python
_LEGEND = "q quit | b blur | +/- strength | t track | s save | h hud"
```

- [ ] **Step 4: Handle the `t` key**

In `_handle_key`, after the `s`/`S` branch:

```python
        elif key in (ord("t"), ord("T")):
            enabled = not bool(settings.hand_tracking)
            self._update(hand_tracking=enabled)
            logger.info("Fingertip tracking %s", "enabled" if enabled else "disabled")
```

- [ ] **Step 5: Draw in `_compose`**

Replace `_compose` with:

```python
    def _compose(self, frame_bgr: np.ndarray, timings: "StageTimings | None") -> np.ndarray:
        canvas = self._canvas(frame_bgr)
        settings = self._settings()
        if settings.hand_tracking:
            self._draw_fingertips(canvas, settings)
        if self.show_hud:
            self._draw_hud(canvas, timings)
        return canvas

    def _draw_fingertips(self, canvas: np.ndarray, settings: Settings) -> None:
        """Draw the tracker's latest points; never let a drawing bug kill the loop.

        ``_canvas`` has already mirrored the image when ``mirror_preview`` is on,
        so the flag is passed through and the overlay draws x at ``1 - x``.
        """
        from zoomblur import overlay  # noqa: PLC0415 - keeps ui importable without it

        try:
            overlay.draw_fingertips(
                canvas,
                getattr(self.pipeline, "fingertips", ()),
                mirrored=bool(settings.mirror_preview),
            )
        except Exception:  # noqa: BLE001 - an overlay bug must not stop the preview
            logger.debug("Fingertip overlay failed", exc_info=True)
```

The import is inside the function (rather than at module scope) so that the spy in `test_compose_draws_the_fingertips_with_the_mirror_flag` — which patches the attribute on the module — is picked up, and so `ui.py` still imports if `overlay` is ever unavailable.

- [ ] **Step 6: Add `track` to the timing line and `hands` to the HUD**

Replace `_timing_line` with:

```python
    def _timing_line(self, timings: "StageTimings | None") -> str:
        fps = min(999.9, self._fps(timings))
        if timings is None:
            return f"fps {fps:4.1f}"
        return (
            f"fps {fps:4.1f} | "
            f"cap {float(timings.capture):.1f} "
            f"seg {float(timings.segment):.1f} "
            f"trk {float(getattr(timings, 'track', 0.0)):.1f} "
            f"blur {float(timings.blur):.1f} "
            f"send {float(timings.send):.1f} ms"
        )
```

In `_draw_hud`, extend `line2` so the hand count is visible when tracking is on:

```python
        line2 = (
            f"blur {'ON ' if blur_on else 'OFF'} {strength:3d}/100  |  "
            f"{settings.segmentation_backend}  |  {width}x{height}"
        )
        if settings.hand_tracking:
            hands = len(getattr(self.pipeline, "fingertips", ()) or ())
            line2 += f"  |  hands {hands}"
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_ui.py -q`
Expected: PASS

- [ ] **Step 8: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add zoomblur/ui.py tests/test_ui.py
git commit -m "feat(ui): draw fingertips in the preview and add the t hotkey"
```

---

### Task 9: CLI flags and `--check`

**Files:**
- Modify: `zoomblur/cli.py`
- Test: `tests/test_cli.py` (append)

**Interfaces:**
- Consumes: `Settings.hand_tracking` / `.max_hands`, `zoomblur.hands.available_hand_backends`, `zoomblur.hands.ENV_HAND_MODEL`
- Produces: `--track-hands` / `--no-track-hands`, `--max-hands N`, a `hand tracking` block in `--check`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli.py`:

```python
# --------------------------------------------------------------------------- #
# hand tracking flags
# --------------------------------------------------------------------------- #
def test_track_hands_flag_turns_tracking_on() -> None:
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args(["--track-hands"])
    settings = _apply_overrides(Settings().clamped(), args)
    assert settings.hand_tracking is True


def test_no_track_hands_flag_turns_tracking_off() -> None:
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args(["--no-track-hands"])
    saved = Settings(hand_tracking=True).clamped()
    assert _apply_overrides(saved, args).hand_tracking is False


def test_tracking_is_untouched_when_neither_flag_is_given() -> None:
    """Like --preview, the flag is persisted, so absence must mean 'keep'."""
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args([])
    saved = Settings(hand_tracking=True).clamped()
    assert _apply_overrides(saved, args).hand_tracking is True


def test_max_hands_flag_is_range_checked() -> None:
    import pytest

    from zoomblur.cli import build_parser

    assert build_parser().parse_args(["--max-hands", "3"]).max_hands == 3
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--max-hands", "9"])


def test_check_reports_hand_tracking(capsys, tmp_path, monkeypatch) -> None:
    from zoomblur.cli import _cmd_check

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    _cmd_check()
    out = capsys.readouterr().out
    assert "hand tracking" in out
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_cli.py -q -k "hand or track"`
Expected: FAIL — `unrecognized arguments: --track-hands`

- [ ] **Step 3: Add the flags**

In `build_parser`, inside the `effect` group after `--backend`:

```python
    effect.add_argument(
        "--track-hands",
        dest="track_hands",
        default=None,
        action=argparse.BooleanOptionalAction,
        help=(
            "track fingertips and show them in the preview window (default: "
            "off). The dots are local only - they are never sent to the virtual "
            "camera, so nobody in the call sees them. Persisted like every "
            "other setting, so --no-track-hands is how you turn it back off"
        ),
    )
    effect.add_argument(
        "--max-hands",
        type=_ranged_int(1, 4),
        default=None,
        metavar="1-4",
        help="how many hands to track at once (default: 2)",
    )
```

`argparse.BooleanOptionalAction` gives both `--track-hands` and `--no-track-hands` from one declaration, matching how `--preview` is defined.

- [ ] **Step 4: Apply the overrides**

In `_apply_overrides`, before the `if overrides:` line:

```python
    if args.track_hands is not None:
        overrides["hand_tracking"] = args.track_hands
    if args.max_hands is not None:
        overrides["max_hands"] = args.max_hands
```

- [ ] **Step 5: Report in `--check`**

In `_cmd_check`, after the segmentation block and its trailing `_out("")`:

```python
    _out("hand tracking")
    try:
        from zoomblur.hands import ENV_HAND_MODEL, available_hand_backends  # noqa: PLC0415

        hand_backends = list(available_hand_backends())
    except Exception as exc:  # noqa: BLE001 - diagnosing this IS the job here
        logger.debug("available_hand_backends() failed", exc_info=True)
        _out(f"  backends    : unknown ({type(exc).__name__}: {exc})")
    else:
        _out(f"  backends    : {', '.join(hand_backends)}")
        if "mediapipe" not in hand_backends:
            from zoomblur.segmentation import cache_dir  # noqa: PLC0415

            _out("  note        : fingertip tracking is unavailable, so --track-hands")
            _out("                will show no dots at all (it never fakes any).")
            _out("  fix         : drop hand_landmarker.task into")
            _out(f"                {cache_dir()}")
            _out(f"                (or point {ENV_HAND_MODEL} at one), and make sure")
            _out(f'                mediapipe is installed: pip install "{PROG}[mediapipe]"')
    _out("")
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_cli.py -q`
Expected: PASS

- [ ] **Step 7: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add zoomblur/cli.py tests/test_cli.py
git commit -m "feat(cli): add --track-hands, --max-hands and a --check hand report"
```

---

### Task 10: Model download and documentation

**Files:**
- Modify: `setup.sh`, `setup.ps1`, `README.md`, `DECISIONS.md`

**Interfaces:**
- Consumes: everything above
- Produces: a cached `hand_landmarker.task` after setup, and docs that describe the feature

- [ ] **Step 1: Add the hand model to `setup.sh`**

Next to `MODEL_URL` at the top:

```sh
HAND_MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
HAND_MODEL_MIN_BYTES=1000000
```

After the existing segmentation-model block (around line 150), add the same shape of block for the hand model — guarded by `DO_MODEL`, skipping when the file already exists at the right size, downloading to a `.partial` and moving it into place, warning rather than failing when neither `curl` nor `wget` exists:

```sh
HAND_MODEL_PATH="$CACHE_DIR/hand_landmarker.task"

step "hand tracking model"
if [ "$DO_MODEL" = "0" ]; then
  skip "--no-model given"
elif [ -f "$HAND_MODEL_PATH" ] && [ "$(wc -c <"$HAND_MODEL_PATH" | tr -d ' ')" -ge "$HAND_MODEL_MIN_BYTES" ]; then
  skip "already present at $HAND_MODEL_PATH"
else
  TMP="$HAND_MODEL_PATH.partial"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 2 -o "$TMP" "$HAND_MODEL_URL" || rm -f "$TMP"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$TMP" "$HAND_MODEL_URL" || rm -f "$TMP"
  else
    warn "neither curl nor wget found; skipping the hand model download"
  fi
  if [ -f "$TMP" ] && [ "$(wc -c <"$TMP" | tr -d ' ')" -ge "$HAND_MODEL_MIN_BYTES" ]; then
    mv "$TMP" "$HAND_MODEL_PATH"
    ok "downloaded to $HAND_MODEL_PATH"
  else
    rm -f "$TMP"
    warn "could not fetch the hand model; --track-hands will show no dots"
    warn "fetch it later with:  curl -L -o $HAND_MODEL_PATH \\"
    warn "                        $HAND_MODEL_URL"
  fi
fi
```

**Read the surrounding lines first** and match the exact helper names (`step`, `skip`, `ok`, `warn`) and the `CACHE_DIR` variable as they are actually defined in the file.

- [ ] **Step 2: Mirror it in `setup.ps1`**

Add the equivalent block using the PowerShell idioms already in that file (`Invoke-WebRequest`, the existing `-NoModel` switch, and its own step/skip/ok/warn helpers). Read the existing model block and follow it exactly.

- [ ] **Step 3: Verify setup is still re-runnable**

```bash
./setup.sh --no-backend
./setup.sh --no-backend
```

Expected: the second run reports the hand model as *already present* and downloads nothing. Every step in this script is meant to skip itself when done.

- [ ] **Step 4: Update `README.md`**

Three edits:

1. In the pipeline ASCII diagram, add the `track` stage between segmentation and the compositor, with an arrow to the preview box only — the point of the diagram is that nothing reaches `vcam` from it.
2. Add a short **Fingertip tracking** section after the blur controls: what `--track-hands` does, that the dots are preview-only and never sent to the call, the `t` hotkey, `--max-hands`, and that a missing model means no dots (with the `curl` line to fetch it, matching the existing manual-install style).
3. Add a Troubleshooting row: *"`--track-hands` is on but I see no dots"* → the model is missing or mediapipe is not installed; run `zoomblur --check`, which now reports both.

- [ ] **Step 5: Update `DECISIONS.md`**

Add one entry in the file's existing format recording the three decisions a future reader would otherwise re-litigate:

- **Preview-only output.** The tracker never writes to the frame, so a clean virtual-camera feed is structural rather than a discipline. The alternative — drawing into the output — was rejected as a default because you would broadcast the overlay to every call.
- **`NullHandTracker` reports nothing rather than faking tips.** `NullSegmenter` fakes an ellipse because a fake mask is visibly a fallback; fake fingertips are indistinguishable from working tracking and would send people debugging the wrong thing.
- **Tracker faults bypass the frame-failure counter.** Routing them through `_log_frame_failure` would abort the pipeline after 60 consecutive failures, turning a cosmetic bug into a dropped meeting.

- [ ] **Step 6: Run the full suite one more time**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS

- [ ] **Step 7: Smoke-test against the real camera**

```bash
.venv/bin/python -m zoomblur --check
.venv/bin/python -m zoomblur --track-hands --dry-run
```

Expected: `--check` shows a `hand tracking` block listing `mediapipe` (assuming the model downloaded). The `--dry-run` window shows coloured dots on your fingertips that move with your hand and sit on the *correct* side of the mirrored image. Press `t` to toggle them off and on.

Then check the cost:

```bash
.venv/bin/python -m zoomblur --benchmark 300 --track-hands
```

Expected: a `tra` column in the output, and total processing comfortably under 33 ms. **If it is over budget, stop and report the numbers** rather than tuning — "track every Nth frame" is a follow-up change, and the spec (§8) says so.

- [ ] **Step 8: Commit**

```bash
git add setup.sh setup.ps1 README.md DECISIONS.md
git commit -m "docs: document fingertip tracking and fetch the hand model in setup"
```

---

## Self-Review

**Spec coverage** — every section of the spec maps to a task:

| Spec section | Task |
|---|---|
| §2 architecture, normalized coords, `fingertips` property | 1, 7 |
| §3 `hands.py`: `Fingertips`, protocol, `NullHandTracker` | 1 |
| §3 model discovery | 2 |
| §3 `MediaPipeHandTracker`, 21→5 reduction, VIDEO timestamps | 3 |
| §3 `create_hand_tracker` never raises | 4 |
| §4 `overlay.py`, mirroring, out-of-range skip | 5 |
| §5 `_STAGES`, `track` stage, `_track_quietly`, lifecycle | 7 |
| §6 `Settings` fields | 6 |
| §6 CLI flags and `--check` | 9 |
| §6 UI hotkey, HUD, compose | 8 |
| §6 install / model download | 10 |
| §7 `format_line` and benchmark output | 7 (steps 4-5) |
| §8 performance verification | 10 (step 7) |
| §9 testing | every task |
| §10 out of scope | not implemented, by design |

**Type consistency** — checked across tasks: `Fingertips.tips` / `.handedness` / `.score` used identically in Tasks 1, 3, 5, 7, 8. `track(frame_bgr) -> tuple[Fingertips, ...]` matches `FakeHandTracker.track` in conftest and `_track_quietly`'s call. `draw_fingertips(canvas, hands, *, mirrored, radius)` matches the spy signature in Task 8's test and the call in `_draw_fingertips`. `create_hand_tracker(name, *, max_hands, confidence)` matches `_rebuild_hand_tracker`. `available_hand_backends()` matches its `--check` use. `Settings.hand_tracking` / `.max_hands` / `.hand_confidence` are spelled identically in Tasks 6, 7, 8, 9.

**Two gaps found and fixed while reviewing:**

1. `blur` timing would have been computed from `t_segment` after `track` was inserted, silently folding the tracking cost into the blur figure. Task 7 step 9 now computes it from `t_track` and states why the disabled path still reports today's numbers.
2. Nothing verified the spec's central promise — that the outgoing frame is unchanged. Task 7 step 14 adds an explicit byte-identical check.
