# Fingertip Tracking — Design

**Date:** 2026-08-27
**Status:** Approved for planning
**Scope:** Track fingertips and show them in the local preview. Nothing else.

---

## 1. What this is

ZoomBlur gains a fifth pipeline stage that finds hands in each captured frame and
emits the five fingertip positions per hand. The positions are drawn as coloured
dots in the local preview window. The frame sent to the virtual camera is
untouched — nobody in the meeting sees anything.

This is a foundation. Gesture control and AR features will consume these points
later; they are explicitly out of scope here (§10). The design earns its keep by
making those later features additive rather than a rewrite: the tracker emits
data, and drawing is a separate replaceable function.

### Goals

- Detect up to N hands per frame and report five fingertips each.
- Render those fingertips in the preview, correctly positioned under mirroring
  and under any preview scaling.
- Cost nothing when disabled; stay inside the 33 ms frame budget when enabled.
- Degrade to "no tracking" — never a crash, never a fake — when MediaPipe or the
  model file is absent.
- Leave `vcam` output byte-identical to today when tracking is on.

### Non-goals

- Gestures, pinch detection, air-drawing, AR overlays, hand-aware masking.
- Drawing into the outgoing frame (the plumbing allows it; nothing uses it).
- Full 21-landmark skeletons. Fingertips only, enforced at the module boundary.
- A new inference backend chain. MediaPipe or nothing.

---

## 2. Architecture

```
capture ──► segment ──► track ──► blur/composite ──► send ──► vcam ──► Zoom
   │                      │                                   (clean output)
   │                      ▼
   │            tuple[Fingertips, ...]
   │                      │
   │                      ▼
   │              Pipeline.fingertips        (property, lock-guarded)
   │                      │
   └──── frame ──────────►│
                  ui.PreviewWindow._compose
                  overlay.draw_fingertips()  (local dots only)
```

Three properties define the design:

**The tracker reads, never writes.** It receives the frame and returns
coordinates. It cannot modify the outgoing image, so a clean virtual-camera feed
is a structural guarantee rather than a discipline.

**Tracking runs on the sharp captured frame,** before blur and composite, and
independently of `blur_enabled`. Tracking a blurred image would be both slower to
converge and wrong.

**Points are normalized, never pixels.** `Fingertips.tips` holds `(x, y)` in
`[0, 1]` relative to the full frame. Three consumers need this: the preview
resizes frames in `_canvas()`, capture resolution is user-settable, and later
gesture math wants resolution independence. Pixel coordinates would have to be
re-derived at each of them.

### How points reach the preview

Not by widening the `on_frame(frame, timings)` callback. That signature is used
in two places in `cli.py` (`_run_stream`, `_run_benchmark`) and throughout
`test_pipeline.py`; changing it breaks every caller for no benefit.

Instead `Pipeline` exposes a `fingertips` property, assigned once per frame as an
immutable tuple under the existing `self._lock` and read by `PreviewWindow`,
which already holds a `pipeline` reference for `_settings()` and `_update()`.
This mirrors the existing `Pipeline.settings` property exactly. Because the value
is an immutable tuple replaced by a single assignment, readers always observe a
complete, self-consistent frame's worth of points — including a UI thread, should
one ever read it off the loop thread.

---

## 3. `zoomblur/hands.py` (new, ~350 lines)

Deliberately shaped like `segmentation.py`, minus what hands do not need. Module
scope imports `numpy` and `cv2` only; `mediapipe` is imported inside the
constructor that needs it, so the module imports cleanly on a machine without it.

### Data type

```python
@dataclass(frozen=True)
class Fingertips:
    """The five fingertips of one detected hand, normalized to the frame."""
    tips: tuple[tuple[float, float], ...]  # exactly 5 × (x, y) in [0, 1]
    handedness: str                        # "Left" | "Right" | "Unknown"
    score: float                           # detection confidence, [0, 1]

THUMB:  Final[int] = 0
INDEX:  Final[int] = 1
MIDDLE: Final[int] = 2
RING:   Final[int] = 3
PINKY:  Final[int] = 4
```

`tips` is ordered thumb→pinky and always length 5. The named constants index into
it, so consumers never carry raw MediaPipe landmark numbers.

### Protocol

```python
class HandTracker(Protocol):
    def track(self, frame_bgr: np.ndarray) -> tuple[Fingertips, ...]: ...
    def close(self) -> None: ...
```

`track()` returns an empty tuple when no hand is found. That is the normal case,
not an error.

### `MediaPipeHandTracker`

Uses `mediapipe.tasks.vision.HandLandmarker` in `RunningMode.VIDEO`.

Per frame:

1. Downscale the BGR frame to `_INFERENCE_WIDTH = 256` px wide, preserving aspect
   ratio, with `INTER_AREA`, into a preallocated buffer — the same technique as
   `_BaseSegmenter._downscaled()`.
2. Convert BGR→RGB once and wrap in `mp.Image(image_format=SRGB, data=rgb)`.
3. Call `detect_for_video(image, timestamp_ms)` with a strictly monotonic
   millisecond timestamp derived from a frame counter, not the wall clock —
   MediaPipe rejects non-increasing timestamps, and a wall clock can repeat or go
   backwards.
4. For each detected hand, keep landmark indices **4, 8, 12, 16, 20** (thumb,
   index, middle, ring, pinky tips) and discard the other sixteen.

Step 4 is where "just fingertips" becomes a contract. The reduction happens at
the module boundary, so no downstream code can quietly start depending on
knuckles or wrist.

MediaPipe returns landmarks already normalized to the input image, and because
the downscale preserves aspect ratio, those values are equally valid against the
full frame. No rescaling is needed — this is a reason to keep the aspect ratio
rather than pad to a square.

Configured with `num_hands=max_hands`, `min_hand_detection_confidence` and
`min_tracking_confidence` from `hand_confidence`.

### `NullHandTracker`

Returns an empty tuple. With `fake=True` (tests and demos only) it returns
synthetic tips orbiting the frame centre so drawing and pipeline code can be
exercised with no model present.

**This is a deliberate divergence from `NullSegmenter`,** which fakes a centred
ellipse in production. A fake mask is visibly a fallback; fake fingertips drifting
across the preview would look exactly like working tracking and would be actively
misleading. A missing model produces no dots, one warning line, and a `--check`
entry saying why.

### `create_hand_tracker(backend="auto", *, max_hands, confidence)`

Follows `create_segmenter`'s contract: **never raises**. Tries `mediapipe`, logs a
warning and steps down to `none` if the import fails, the model file is missing,
or construction throws. Backends are `("mediapipe", "none")`; `auto` walks them in
order.

Model discovery mirrors `find_mediapipe_model()`: honours
`ZOOMBLUR_HAND_MODEL`, otherwise looks for `hand_landmarker.task` in the existing
`cache_dir()`. `hands.py` never downloads anything, consistent with the rest of
the app.

---

## 4. `zoomblur/overlay.py` (new, ~90 lines)

```python
def draw_fingertips(
    canvas: np.ndarray,
    hands: Sequence[Fingertips],
    *,
    mirrored: bool = False,
    radius: int = 6,
) -> np.ndarray:
```

A pure drawing function: mutates and returns the canvas it is handed, holds no
state, imports only `cv2`/`numpy`. Each of the five fingertips gets a distinct
colour so you can tell at a glance which finger is which and whether the mapping
is right.

**Mirroring is the subtle part.** `mirror_preview` defaults to `True`, so by the
time the overlay runs, the canvas is already flipped and `x` must be drawn at
`1 - x` or every dot lands on the wrong side of the image. The `mirrored`
parameter exists solely for this. Handedness also inverts under mirroring — a
mirrored "Left" appears on the right; the docstring states this and the function
does *not* silently relabel, because the tracker's own report should stay
authoritative.

Points outside `[0, 1]` are skipped rather than clamped: a clamped point would
render a dot pinned to the frame edge, which reads as a tracked finger that isn't
there.

The function lives in its own module rather than inside `ui.py` because the
planned AR work will draw into the *output* frame, which then becomes one call
from `pipeline.py` instead of a refactor.

---

## 5. Pipeline integration

`_STAGES` becomes `("capture", "segment", "track", "blur", "send", "total")` and
`StageTimings` gains a `track: float = 0.0` field.

`Pipeline.__init__` gains an injectable `hand_tracker` collaborator, built lazily
from `Settings` on `start()` when not supplied — the same lazy/injectable pattern
as `segmenter`, and what keeps the loop testable without a model.

`tracker` is read from the same `with self._lock` block at the top of
`_process_one_frame` that already snapshots `settings`, `post` and `segmenter`.
`Pipeline.fingertips` initialises to `()`, so it is a valid empty tuple before
the first frame and on a pipeline that never starts.

In `_process_one_frame`, between the segment block and the blur block:

```python
t_track = t_segment
if settings.hand_tracking and tracker is not None:
    self._fingertips = self._track_quietly(tracker, frame)
    t_track = time.perf_counter()
```

When tracking is disabled the stage records 0.0 ms and no work happens — the
disabled path must cost nothing measurable.

`_track_quietly` catches `Exception`, logs it, and returns the previous
fingertips unchanged. **A tracker fault must never stop the camera** — the same
rule the codebase already applies to the `on_frame` callback. A hand-tracking bug
degrading you to "no dots" is acceptable; dropping the meeting is not.

It must **not** route through `_log_frame_failure`. That path drives the
`_MAX_CONSECUTIVE_FAILURES` counter, so a tracker failing on every frame would
abort the pipeline after 60 frames — exactly the outcome this rule forbids.
`_track_quietly` gets its own throttled log, on the same
`_FAILURE_LOG_INTERVAL`, with no bearing on the failure counter.

Live toggling through `update_settings()` builds or retires the tracker using the
existing `_retired` hand-off, so a native MediaPipe graph is never closed while
the loop might be inside `track()` — precisely the hazard `_drain_retired()`
already exists to prevent. `_release()` closes the tracker alongside the
segmenter.

---

## 6. Surface

### `Settings`

| Field | Default | Clamp |
|---|---|---|
| `hand_tracking` | `False` | bool coercion |
| `max_hands` | `2` | 1–4 |
| `hand_confidence` | `0.5` | 0.0–1.0 |

Defaults keep `config.json` round-tripping and every existing config file valid —
unknown-key tolerance means old files load unchanged.

**Default off** is deliberate: it is CPU an ordinary blur session should not pay
for, and it pairs with `--check` being able to confirm availability before you
turn it on.

### `cli.py`

- `--track-hands` / `--no-track-hands`
- `--max-hands N`
- `--check` reports MediaPipe availability and whether `hand_landmarker.task` is
  cached, in the style of the existing model report.

### `ui.py`

- `t` toggles tracking live via `_update(hand_tracking=...)`, joining
  `b`/`+`/`-`/`s`/`h`/`q` in `_handle_key`.
- HUD gains `hands: N`.
- The timing line gains `track`.
- `_compose()` calls `overlay.draw_fingertips(canvas, self.pipeline.fingertips,
  mirrored=settings.mirror_preview)` after mirroring, before the HUD — dots sit
  under the HUD text, not over it.

### Install

`setup.sh` and `setup.ps1` fetch `hand_landmarker.task` into the existing cache
directory beside `selfie_segmenter.tflite`, from:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Skipped by `--no-model` / `-NoModel`, skipped when already present, consistent
with every other step being re-runnable.

---

## 7. Consequences

Adding `"track"` to `_STAGES` changes `StageTimings.as_dict()`, `Stats.summary()`,
`Stats.format_line()` and the `--benchmark` output. Existing assertions in
`test_pipeline.py` that pin those shapes need updating. This is the largest edit
outside the new files, and it is expected work rather than breakage.

`Stats.format_line()` currently iterates `("capture", "segment", "blur", "send")`
explicitly; `track` is added there so the benchmark prints it.

---

## 8. Performance

Measured baseline on a 12-core M-series MacBook at 1280×720: segment 4.42 ms,
blur 1.78 ms, send ~0 ms — 6.20 ms mean processing against a 33 ms budget.

MediaPipe hand landmarking at 256 px costs roughly 5–15 ms on CPU, putting
expected total processing at 12–18 ms with tracking on. That fits, with margin.

If it does not, the existing per-stage profiler surfaces it on the first
`--benchmark` run, and the remedy — track every Nth frame, reusing the last known
points — is a small additive change to this design, not a redesign. It is not
built now because the numbers do not yet justify the knob.

---

## 9. Testing

Test-driven, mirroring the existing suites' conventions.

**`tests/test_hands.py`** (new)
- `Fingertips` is frozen, `tips` is always length 5, ordered thumb→pinky.
- `MediaPipeHandTracker` against a fake `mediapipe` module injected into
  `sys.modules` — the technique `test_segmentation.py` already uses.
- The 21→5 reduction: a fake returning 21 landmarks yields exactly indices
  4/8/12/16/20, in that order.
- Coordinates come back normalized and survive a non-square frame.
- Timestamps passed to `detect_for_video` are strictly increasing.
- `NullHandTracker` returns empty by default; `fake=True` returns 5 tips in range.
- `create_hand_tracker` never raises: no mediapipe, no model, and a constructor
  that throws each fall through to `none`.
- `close()` is idempotent and releases the native handle.

**`tests/test_overlay.py`** (new)
- Drawing changes pixels; an empty sequence is a no-op leaving the canvas equal.
- `mirrored=True` puts the dot at `1-x`; `mirrored=False` at `x`.
- Out-of-range points are skipped, not clamped to the edge.
- The canvas is returned and mutated in place; non-BGR input raises.

**`tests/test_pipeline.py`** (additions)
- An injected tracker is called once per frame with the sharp pre-blur frame.
- `track` is timed and appears in `as_dict()`/`summary()`.
- `hand_tracking=False` never calls the tracker and records 0.0 ms.
- A tracker raising every frame does not stop the loop; frames keep flowing and
  the previous fingertips survive. Specifically, a tracker that raises on more
  than `_MAX_CONSECUTIVE_FAILURES` frames in a row still leaves the pipeline
  running — this is the regression test for the failure-counter hazard in §5.
- Tracking runs with `blur_enabled=False`.
- `update_settings` toggling tracking retires the old tracker through `_retired`.
- `close()` closes the tracker.

**`tests/test_config.py`** (additions) — clamping of all three fields, JSON
round-trip, old configs without the keys load with defaults.

**`tests/test_cli.py`** (additions) — flag parsing and precedence over config.

**`tests/test_ui.py`** (additions) — `t` toggles the setting; `_compose` passes
`mirror_preview` through as `mirrored`.

---

## 10. Out of scope

Named here so the boundary is explicit, not because they are unwanted:

- **Gestures** — pinch, point, swipe. Will consume `Pipeline.fingertips`; needs
  its own design covering gesture state machines and debouncing.
- **AR / air-drawing** — will call `overlay` functions against the *output* frame
  in `pipeline`, which this design leaves one line away.
- **Hand-aware masking** — using tips to fix the EMA trailing edge documented in
  `DECISIONS.md`.
- **Drawing into the outgoing feed** — reachable, deliberately unused.
