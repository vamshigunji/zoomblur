# Face Tracking and 3D Mask Overlay — Design

**Date:** 2026-08-30
**Status:** Awaiting review
**Scope:** Sub-project 1 of 3. Face tracking, and a mask image warped onto the face with full head pose. Preview only.

---

## 1. What this is

ZoomBlur gains a second landmark model. `zoomblur/faces.py` finds one face per frame and reports its pose; the preview warps a PNG onto that face so it turns, tilts and scales with the head. The frame sent to the virtual camera is untouched.

This is the first of three sub-projects for the "magic window" the user described: hands frame a quadrilateral, and inside it you appear masked against a themed background. That end state needs face tracking, asset loading, and a compositor. **This spec covers face tracking and the mask overlay only** — applied to the whole frame, with no interaction with the hand-framed panel. Building it standalone means it can be seen working before anything depends on it.

### Goals

- Detect one face per frame and report a stable pose (rotation and translation).
- Warp a mask PNG onto the face so it follows yaw, pitch and roll, not just position.
- Work out of the box with no asset file, via a procedurally drawn placeholder.
- Let the user point at their own PNG and swap it without touching code.
- Cost nothing when disabled; degrade to "no mask" — never a fake face, never a crash.
- Leave the outgoing frame byte-identical, as `DECISIONS.md` D10 requires.

### Non-goals

- The magic window (clipping the effect to the hand-framed quadrilateral). Sub-project 3.
- Themed background replacement inside the panel. Sub-project 3.
- Expression-following mesh warp. Considered and rejected below.
- More than one face. `num_faces=1`; multi-face is a later widening if ever wanted.
- Shipping any third-party character artwork. The repo carries only code-drawn geometry.

---

## 2. Verified facts this design rests on

Measured on this machine before designing, because the hand graph's native abort proved that assuming is expensive:

| Check | Result |
| --- | --- |
| `FaceLandmarker` construction (in a subprocess) | succeeds, exit 0 |
| `detect_for_video` inference | works, ~1.3 ms/frame at 256×256 |
| `facial_transformation_matrixes` available | yes |
| Model file | `~/.cache/zoomblur/face_landmarker.task`, 3,758,596 bytes |
| mediapipe version | 0.10.35 (pinned `<1.0` by D11) |

Face tracking is roughly five times cheaper than hand tracking's 7.1 ms. Current headroom with hands on is ~19 ms of a 33 ms budget, so adding a face stage is comfortable.

**The probe still ships.** One green result on one machine is not a guarantee: the hand graph runs fine on 0.10.35 and aborts the process on 1.0.1. `faces.py` gets the same out-of-process safety probe as `hands.py`, for the same reason — a native `LOG(FATAL)` is uncatchable, and a user on a different build must lose their mask, not their meeting.

---

## 3. Architecture

```
capture ──► segment ──► track ──► face ──► blur/composite ──► send ──► vcam
   │                      │         │                                  (clean)
   │                      ▼         ▼
   │              fingertips    FacePose
   │                      │         │
   │                      ▼         ▼
   │              Pipeline.fingertips / .face_pose
   │                                │
   └── frame ──────────────────────►│
                            ui.PreviewWindow
                       overlay.draw_fingertips + draw_face_mask
```

`faces.py` deliberately mirrors `hands.py`, which has been through six reviews and a fix round:

- `FacePose` — a frozen dataclass. Data only; nothing draws.
- `FaceTracker` — `Protocol` with `track(frame_bgr) -> FacePose | None` and `close()`.
- `MediaPipeFaceTracker` — the real backend, lazy mediapipe import, downscaled inference, monotonic VIDEO timestamps.
- `NullFaceTracker` — reports `None`. **Never a fake face**, for the reason D10 gives about `NullHandTracker`: a fake mask floating in frame is indistinguishable from working tracking, and sends people debugging the wrong thing.
- `create_face_tracker()` — never raises, probe-gated, steps down to null.
- `face_tracking_is_safe(model, *, force=False)` — the subprocess probe, cached.

Reusing `hands.py`'s shape is deliberate: its factory, probe, buffer reuse and fake-module test harness are all proven. Where the two modules would duplicate more than a few lines (`_validate_bgr` is already shared from `segmentation.py`), the shared helper is imported rather than copied — the `_STAGES` drift on the last feature cost a live benchmark run to catch.

---

## 4. `FacePose` and the warp

### The data type

```python
@dataclass(frozen=True)
class FacePose:
    """One detected face, as a pose plus the anchors the warp needs."""
    rotation: tuple[float, float, float]      # rvec, Rodrigues, radians
    translation: tuple[float, float, float]   # tvec, in canonical-model units
    anchors: tuple[tuple[float, float], ...]  # the six image-space landmarks used
    score: float
```

Rotation and translation are what the warp consumes; `anchors` is kept so tests and debugging can see what the solve was given, and so a future 2D fallback needs no new plumbing.

### How the pose is obtained

**Decision: `cv2.solvePnP` against a fixed subset of MediaPipe's canonical face model — not MediaPipe's own transformation matrix.**

Both were available. `solvePnP` wins because it is standard OpenCV with well-defined conventions, it returns `rvec`/`tvec` that feed `cv2.projectPoints` directly, and it is testable: feed known 3D points at a known pose and assert the recovered rotation. MediaPipe's matrix is defined against its own metric space, and decoding it into image space correctly is exactly the kind of convention-guessing that produces a mask which looks *almost* right — the hardest class of bug to notice or test.

Six anchors, chosen because they are far apart, rigid (unaffected by expression), and standard for this solve:

| MediaPipe index | Point |
| --- | --- |
| 1 | nose tip |
| 152 | chin |
| 33 | left eye, outer corner |
| 263 | right eye, outer corner |
| 61 | mouth, left corner |
| 291 | mouth, right corner |

Their canonical 3D coordinates are a module-level constant. Camera intrinsics are approximated the usual way for an uncalibrated webcam: focal length ≈ image width, principal point at image centre, zero distortion. That approximation is fine here because the mask only needs to look right, not to measure anything.

If `solvePnP` fails to converge, that frame reports `None` — no pose, no mask, no guess.

### Drawing the mask

`overlay.draw_face_mask(canvas, pose, mask_rgba, *, mirrored=False)`:

1. Take the mask image's four corners as 3D points on a plane in canonical face space. The plane is a module-level constant, not a magic number at the call site: its width spans the two outer eye-corner anchors (landmarks 33 and 263) scaled by a `MASK_WIDTH_RATIO`, its height follows from the PNG's own aspect ratio, and it is centred between the eyes and offset forward along the face normal by `MASK_FORWARD_OFFSET` so it sits on the face rather than inside it. Both constants are tunable in one place and documented with what they trade off.
2. `cv2.projectPoints` them through `rvec`/`tvec` and the intrinsics to get four image-space points.
3. `cv2.getPerspectiveTransform` from the image's own corners to those four points; `cv2.warpPerspective` the RGBA mask.
4. Alpha-composite onto the canvas.

Turning your head moves those four projected points unevenly — the far edge foreshortens — which is what makes the mask turn with you rather than slide.

`mirrored` applies the same way it does for fingertips: the preview canvas is already flipped, so projected x becomes `width - 1 - x`. This has been the single most bug-prone parameter in this feature — a wrong mirror still draws a perfectly plausible mask on the wrong side — so it gets an explicit test that fails when the flag is ignored.

---

## 5. The mask asset

`overlay.load_mask_rgba(path: str | None) -> np.ndarray` returns an HxWx4 BGRA image.

- `path is None` (the default) → a procedurally drawn placeholder: a black domino/eye-mask shape with eye holes, drawn with `cv2.ellipse` and `cv2.fillPoly`. It is code, not art, so the repo ships nothing it does not own, and the feature works and is testable with no file on disk.
- A path → loaded with `cv2.imread(..., cv2.IMREAD_UNCHANGED)`. A 3-channel image gets a fully opaque alpha channel added. A missing, unreadable or non-image file logs a warning and falls back to the placeholder — consistent with this project's rule that a cosmetic failure never stops the camera.
- The result is cached by path, so the hot path does no file I/O.

**No third-party artwork enters this repository.** Batman is DC's; the user supplies their own PNG via `--face-mask`, which is what makes the asset configurable — the requirement they stated directly.

---

## 6. Pipeline and surface

`_STAGES` becomes `("capture", "segment", "track", "face", "blur", "send", "total")`.

**Three literal copies of that tuple exist** — `pipeline.py:64`, `cli.py:75`, `tests/test_pipeline.py:17` — and `Stats.format_line` derives from it as `_STAGES[:-1]` rather than restating it. Verified by grep, not memory. One copy went stale on the last feature and silently dropped a stage from `--benchmark`; `tests/test_cli.py::test_cli_and_pipeline_stage_lists_do_not_drift` now guards two of the three, and `tests/test_pipeline.py` self-checks the third through `as_dict()`. All three must be updated together and that guard must stay green.

`tests/test_pipeline.py` also asserts `_STAGES.index("track") == _STAGES.index("segment") + 1` and `index("track") < index("blur")`. Inserting `face` between `track` and `blur` keeps both true; they need no change.

`Pipeline` gains `face_tracker` (injectable), `face_pose` (property, starts `None`), `_ensure_face_tracker`/`_rebuild_face_tracker`, and `_face_quietly` — which, like `_track_quietly`, **must not** route failures through `_log_frame_failure`, because that path drives `_MAX_CONSECUTIVE_FAILURES` and would turn a cosmetic bug into a dropped meeting.

| Where | What |
| --- | --- |
| `Settings` | `face_mask: bool = False`, `face_mask_path: str = ""` |
| `cli.py` | `--face-mask` / `--no-face-mask`, `--face-mask-image PATH`; `--check` gains a `face mask` block using the deep probe |
| `ui.py` | `f` toggles the mask live; HUD shows `face` when one is detected; timing line gains `fac` |
| `setup.sh` / `.ps1` | fetch `face_landmarker.task` beside the other two models |

`f` is unclaimed in `_handle_key` (currently `q`/ESC, `b`, `+`/`-`, `t`, `s`, `h`). The controls list exists in three places — `ui._LEGEND` and two strings in `cli.py` — and `test_preview_key_legend_stays_in_sync` already guards them; adding `f` must keep it green.

---

## 7. Rejected alternatives

**Mesh warp across all 468 landmarks** (Instagram-style, deforming with expression). Best possible fit, and rejected: it needs the mask authored with UV coordinates against the canonical mesh, which makes "supply your own PNG" no longer a simple thing a user can do — the requirement that motivated the asset design. Per-frame triangle warping at 720p30 is also an open performance question this project has no reason to take on yet.

**2D placement (position, scale, roll).** Simpler and cheaper, and the user explicitly chose the 3D warp over it after being shown the trade-off. Kept in mind as a fallback: `FacePose.anchors` carries what a 2D path would need, so retreating costs no new plumbing.

**MediaPipe's `facial_transformation_matrixes`.** See §4.

---

## 8. Testing

The discipline this project has settled into, because seven vacuous tests have reached review across the previous features:

- A fake `mediapipe` module injected into `sys.modules`, as `test_hands.py` does — the suite must pass with no camera, no display and no mediapipe.
- The probe is tested with `subprocess.run` monkeypatched; tests never spawn a real mediapipe subprocess.
- **`solvePnP` round-trip:** project known 3D points at a known rotation, feed the result back, assert the recovered `rvec` matches within tolerance. This is the one test that proves the pose is real rather than plausible.
- **The warp is pose-dependent:** the same mask at two different yaws must produce different corner projections. A test that only asserts "some pixels changed" would pass on a mask pasted flat, which is precisely the bug worth catching.
- **Mirroring:** fails when the flag is ignored, verified by hard-coding it.
- **Asset fallback:** a missing file, an unreadable file and a 3-channel PNG each produce a usable BGRA image rather than an exception.
- **Fault isolation:** a tracker that raises on every frame, run past `_MAX_CONSECUTIVE_FAILURES`, leaves the pipeline alive.
- **Byte-identical output:** the existing test extends to cover face tracking being on.

Every guard test must be verified by breaking the mechanism and watching it fail, then restoring. A regression test nobody has watched fail is not one to trust — this project has produced seven that proved that.

---

## 9. Out of scope, and what comes next

- **Sub-project 2 — asset loading beyond the mask:** the themed background image for the panel.
- **Sub-project 3 — the magic window:** clipping the themed composite to the hand-framed quadrilateral. This needs the person-segmentation mask reaching the preview, which `on_frame(frame, timings)` does not currently carry. The user has chosen to widen that interface and keep the effect local rather than compositing into the outgoing feed.

Sub-project 3 is where D10's preview-only guarantee gets its hardest test, and it should get its own spec.
