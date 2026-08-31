# Engineering decision log

Owner: gvvamshikrishna@gmail.com | Last updated: August 27, 2026

One entry per real decision made while building ZoomBlur v1. Each records what was
decided, why it was on the table, what it costs us, and the condition that should
make us re-open it.

---

## D1. Segmentation is a pluggable backend chain with a Null fallback

**Decision.** `zoomblur/segmentation.py` defines a `Segmenter` protocol and three
implementations - `MediaPipeSegmenter`, `OnnxSegmenter`, `NullSegmenter` - selected by
`create_segmenter(name="auto")` in the order `mediapipe -> onnx -> none`. Selection never
raises: an `ImportError`, a missing model file, or a runtime failure logs a warning and
falls through to the next backend. `NullSegmenter` produces a deterministic centered-ellipse
mask and has no dependencies beyond numpy.

**Context.** The PRD named MediaPipe Selfie Segmentation as the recommended model, but a
hard dependency on it makes the whole product uninstallable whenever the wheel does not
match the interpreter (this machine is Python 3.13 / arm64), and makes every test that
touches the pipeline require a model download. Users who want better hair edges also
asked for RobustVideoMatting-class models, which ship as ONNX rather than MediaPipe graphs.

**Consequence.** The pipeline is always runnable and the whole of `pipeline.py`,
`effects.py`, `ui.py`, and `cli.py` is testable with no model installed. The cost is a
third code path to maintain, plus a real risk that a user runs the ellipse mask without
noticing - mitigated by logging the chosen backend at startup and surfacing it in
`--check` and in the preview HUD.

**Revisit when.** A single backend becomes universally installable (e.g. MediaPipe wheels
track new Python releases reliably), or telemetry/bug reports show people shipping the
Null backend by accident often enough that it should become opt-in instead of automatic.

---

## D2. Run inference on a downscaled 256x144 frame

**Decision.** Segmentation runs at `inference_width x inference_height`, default 256x144.
`_BaseSegmenter` owns the downscale (one `INTER_AREA` resize into a reused buffer) and
`MaskPostProcessor.process()` owns the feather, the temporal EMA and the single upscale
back to full frame resolution. `Segmenter.mask_raw()` hands the small mask straight over
so the pipeline runs that post-processing exactly once, at inference scale.

**Context.** The 33ms frame budget has to cover capture, inference, blur, composite, and
send. Selfie-segmentation models are trained on small inputs anyway, and person masks are
low-frequency signals: the useful detail is at the silhouette, not per-pixel. 256x144
preserves the 16:9 aspect of the default 1280x720 capture, so the mask is not distorted
before upscaling.

**Consequence.** Inference cost drops roughly with the pixel count (about 25x fewer pixels
than 720p) and becomes nearly independent of capture resolution, so 1080p costs about the
same as 720p. The cost is edge precision: fine detail such as individual hair strands and
thin glasses frames is lost below the inference grid and cannot be recovered by upscaling.
Feathering hides the resulting staircase, but does not restore detail.

**Revisit when.** The `--benchmark` profile shows inference is no longer the dominant
stage, or a "high quality" mode is built out - `Settings.high_quality` and the
`create_segmenter(high_quality=...)` argument are already the hook for raising this.

---

## D3. Blur the background at 0.5 scale, not full resolution

**Decision.** `effects.blur_background(frame, strength, downscale=0.5)` downsamples,
blurs, and upsamples rather than running a full-resolution Gaussian.

**Context.** The PRD flagged full-resolution Gaussian blur as the single stage most likely
to eat the frame budget. A Gaussian is separable, so cost scales with pixels times kernel
width; halving each dimension quarters the pixel count, and the required kernel shrinks
too, because the same perceived blur needs a proportionally smaller radius at lower
resolution. Blur is also the one operation where resampling artifacts are invisible by
construction - the output is meant to be smooth.

**Consequence.** A large speedup on the heaviest stage for effectively no perceptual loss.
The cost is that the blur plate is slightly softer than a true full-resolution Gaussian at
the same nominal radius, which matters only if the plate is ever reused for something
sharp - notably, the v2 background *replacement* path must not inherit this downscale.

**Revisit when.** A user reports visible banding or shimmer on the background plate, or
the blur stage stops being a meaningful share of the profile.

---

## D4. Temporally smooth the mask with an EMA

**Decision.** `MaskPostProcessor` keeps the previous mask and blends
`new = alpha * prev + (1 - alpha) * current`, exposed as `Settings.mask_smoothing`
(default 0.6, 0 disables). `reset()` clears the history. Feathering (`mask_feather`, an
odd kernel at inference scale) is applied in the same object. An EMA was chosen over a
median-of-N or an optical-flow warp because it costs one fused multiply-add per pixel,
needs exactly one frame of state, and has no warm-up beyond the first frame.

**Context.** Per-frame segmentation flickers on a static subject: pixels near the
silhouette flip between person and background between frames, which reads as a shimmering
outline and is one of the most-cited complaints about background blur.

**Consequence.** Flicker on a still subject largely disappears. The cost is motion lag -
the mask trails fast movement, so a quickly waving hand briefly blurs at its leading edge.
0.6 is the compromise; it is user-tunable and live-updatable through
`Pipeline.update_settings`.

**Revisit when.** Users on fast-motion setups complain about smearing, or a motion-aware
smoother (per-pixel alpha driven by frame difference) proves cheap enough in the profile.

---

## D5. `Pipeline` takes its source, sink, and segmenter by injection

**Decision.** `Pipeline.__init__(settings, *, source=None, sink=None, segmenter=None,
on_frame=None)` constructs sensible defaults when an argument is omitted, but every
collaborator can be replaced by the caller.

**Context.** All three collaborators touch hardware or optional native dependencies: a
camera, a virtual-camera driver, an ML runtime. Without injection, testing the
orchestration logic - frame loop, timing, live settings updates, error handling on a bad
frame - would require all three to be present, which is exactly the situation this machine
is in.

**Consequence.** The pipeline is unit-testable with fake sources and `NullSink`, and
`--dry-run` and `--benchmark` are implemented by swapping the sink instead of branching
inside the loop. `ui.PreviewWindow` uses the same seam through the `on_frame` callback.
The cost is a slightly wider constructor and the discipline of keeping the default
construction path in sync with what the CLI does.

**Revisit when.** The constructor grows past these four seams, at which point a small
factory or config object should replace the keyword arguments.

---

## D6. pyvirtualcam instead of three per-platform backends

**Decision.** Virtual camera output goes through `pyvirtualcam`, imported lazily inside
`VirtualCameraSink.open()`. `backend_status()` and `install_hint()` handle detection and
per-platform guidance; a missing module or missing backend raises `VirtualCameraError`
carrying the install hint as its message.

**Context.** The alternative is writing directly against a DirectShow filter on Windows, a
CoreMediaIO DAL plugin on macOS, and v4l2loopback on Linux - three native integrations,
each with its own signing and permission story, for a v1 whose value is the blur, not the
plumbing.

**Consequence.** One API covers all three platforms and v1 shipped. The cost is a hard
prerequisite: OBS Studio must be installed on macOS and Windows before ZoomBlur works at
all, which the PRD itself identifies as the biggest onboarding cliff. We pay that down
with detection and actionable messaging rather than by removing the dependency.

**Revisit when.** OBS's DAL plugin is restricted further by a macOS release (the risk
already flagged in PRD section 10), or the install cliff shows up as the top reason people
bounce - either would justify shipping our own signed system extension.

---

## D7. OpenCV preview window instead of a GUI toolkit

**Decision.** `zoomblur/ui.py` builds the UI from `cv2.namedWindow`, one
`cv2.createTrackbar` for blur strength, and keyboard handling (q/ESC, b, +/-, s, h), with
an HUD drawn onto the frame. Any `cv2.imshow` failure disables the preview and lets the
pipeline keep running headless.

**Context.** OpenCV is already a required dependency for capture and image ops, so the
preview is free. Qt, Tk, or a web UI would add an install-size and packaging burden, and
on macOS a second event loop competing with the capture loop. PRD section 9 explicitly
sanctioned this for a first cut, and resolved decision 13.1 confirms it.

**Consequence.** Stories 2-4 (slider, live toggle, live preview) are satisfied with zero
new dependencies, and the same binary runs headless on a server. The costs: camera
selection could not be a dropdown and became `--list-cameras` plus `--camera N`; there is
no file picker, which is part of why background replacement stayed in v2 (see PRD 13.3);
and trackbar/HUD behavior varies across OpenCV's GUI backends.

**Revisit when.** A native GUI is justified by real user demand, or v2 background
replacement lands and needs a file picker anyway.

---

## D8. Config lives at `~/.config/zoomblur/config.json`

**Decision.** `config.config_path()` returns `$XDG_CONFIG_HOME/zoomblur/config.json`,
falling back to `~/.config/zoomblur/config.json`. `load_settings()` never raises - a
missing or corrupt file yields defaults, unknown keys are ignored, and every value is
clamped by `Settings.clamped()`. `save_settings()` writes atomically and creates parent
directories. CLI flags override the persisted file; the effective settings are written
back on clean exit.

**Context.** Story 6 requires persistence, and a config file the user can read and edit is
the least surprising mechanism. The XDG path is standard on Linux, honored by plenty of
macOS CLI tools, and keeps the location a single overridable environment variable - which
is what makes tests able to point at a temporary directory.

**Consequence.** Settings survive restarts, tests are hermetic, and a corrupt or
hand-edited file degrades to defaults instead of crashing at startup. The cost is that
`~/.config` is not the platform-native location on macOS (`~/Library/Application Support`)
or Windows (`%APPDATA%`), so a packaged build may look non-native to a platform purist.

**Revisit when.** ZoomBlur is packaged as a real app bundle or MSI, where matching platform
convention starts to matter more than cross-platform consistency; migration would be a
one-time move of the existing file.

## D9 — A setup script owns the install, not the README

**Decision.** Ship `setup.sh` (macOS/Linux) and `setup.ps1` (Windows) as the documented install path, and demote the hand-run steps to a collapsed fallback section.

**Context.** The install was five steps across three sections: venv, editable install with the right extra, a `curl` for the MediaPipe model (which mediapipe 1.x no longer bundles), an OS-specific virtual-camera backend, and a macOS permission grant. The PRD's success metric is "download to blurred feed in under five minutes"; reading five sections to work out which apply to you does not fit in five minutes, and the model step in particular is easy to miss — skipping it silently degrades the product to a fixed ellipse rather than failing loudly.

**Consequence.** One command covers everything and ends in `zoomblur --check`, so setup finishes by showing its own result. Every step is idempotent, which makes the script a repair tool as well as an installer. Two more files to keep in sync with the install docs, and the PowerShell path is unverified — no Windows machine here.

**Revisit when.** A real installer (signed `.app` / `.msi`) replaces it, or the backend prerequisite disappears (a bundled DAL plug-in or a native macOS virtual-camera API would remove the OBS dependency and most of the script's reason to exist).

---

## D10 — Fingertip tracking is preview-only, reports nothing rather than faking it, and is probed out-of-process

**Decision.** Four decisions made together while adding `--track-hands`:

1. Fingertip dots are drawn only on the preview window's own copy of the frame, in `ui.PreviewWindow`, never on the frame `pipeline.Pipeline` hands to `vcam.VirtualCameraSink`. Nothing the tracker produces is on a code path that reaches the virtual camera at all, so "dots never leak into the call" is structural, not a rule someone has to remember to follow.
2. Unlike `NullSegmenter`, which draws a deterministic placeholder ellipse when segmentation is unavailable, `NullHandTracker` reports no hands at all. A fake ellipse is visibly a placeholder; fake fingertips sitting still (or drifting with some heuristic) would look like real, if bad, tracking, and the user would have no way to tell "unavailable" from "working badly" apart.
3. A hand-tracker fault during a frame is logged and swallowed at the point `pipeline.Pipeline` calls `track()`, and does not touch the same frame-failure counter that governs when the pipeline gives up and exits. Fingertip dots are a cosmetic overlay; nothing about a bad frame from the tracker should be able to turn into a dropped meeting.
4. `zoomblur/hands.py` never constructs a `MediaPipeHandTracker` before first asking `mediapipe_hands_is_safe()`, which spawns a short-lived subprocess to actually try it. On this machine (macOS, mediapipe 1.0.1) the hand graph's palm detector aborts the whole process with an uncatchable native `LOG(FATAL)` when its `TensorsToDetectionsCalculator` asks for a Metal service that isn't available - not a Python exception, so no `try`/`except` in this process could ever catch it. A subprocess is the only way to find that out safely: it is a process we can afford to lose. The result is cached so this only costs a subprocess once, not once per frame.

**Context.** Story 9/10 asked for `--check` to report hand-tracking availability truthfully. The cheap check (`importlib.util.find_spec("mediapipe")` plus a model file on disk) said "available" on this machine while the real thing would abort the process the moment it ran - the worst possible thing for a diagnostic command to report, since it sends a confused user chasing a bug that is actually a known, working-as-designed absence.

**Consequence.** `--check` costs one extra subprocess spawn the first time hand backends are probed (cached after that), and a user who never asked for `--track-hands` never pays it - the probe only runs from `--check` and from `create_hand_tracker("auto", ...)`, both `deep=True` paths. In exchange, `--track-hands` either shows real fingertips or shows nothing, never something in between that looks real but isn't, and a crash that would otherwise kill the whole app is contained to a disposable subprocess instead.

**Revisit when.** A mediapipe release fixes the native abort (at which point the probe becomes pure overhead and could go back to the cheap check), or a second native-crash-prone dependency shows up elsewhere in the pipeline, which would be the signal to generalize `mediapipe_hands_is_safe()`'s subprocess-probe pattern into something shared rather than hand-tracking-specific.


---

## D11 — mediapipe is pinned below 1.0, because 1.x cannot do hand tracking here

**Decision.** `mediapipe>=0.10,<1.0` in both `pyproject.toml`'s `[mediapipe]` extra and `requirements.txt`, rather than the previous open-ended `mediapipe>=0.10`.

**Context.** D10 describes the native abort: on mediapipe 1.0.1 the hand graph's palm detector kills the process outright, and the out-of-process probe exists to contain that. What D10 does not say is that the *packaging* was still steering people straight into it. `>=0.10` resolves to the newest release, so a fresh `./setup.sh` installed 1.0.1 and hand tracking silently degraded to "no dots" on every new machine - the probe faithfully catching a problem the dependency spec kept handing it.

Verified directly, in a throwaway virtualenv so nothing working was risked:

| | mediapipe 1.0.1 | mediapipe 0.10.35 |
| --- | --- | --- |
| `HandLandmarker` construction | aborts the process (`Check failed: service_`) | succeeds |
| Hand inference (`detect_for_video`) | never reached | works, ~5.7 ms/frame |
| `ImageSegmenter` (the background blur) | works | works |

Measured in the real pipeline after pinning: the `track` stage costs 7.12 ms mean / 7.40 ms p95 at 1280x720, taking total processing to 13.84 ms against the 33 ms budget - comfortably inside it, and squarely in the 5-15 ms the design predicted.

**Consequence.** Fingertip tracking works out of the box instead of being available-but-inert. Background blur is unaffected; 0.10.x additionally still ships the legacy `solutions.selfie_segmentation` graph with its own bundled model, so segmentation degrades *less* badly there than on 1.x when no `.tflite` has been downloaded. The cost is that this project no longer tracks the newest mediapipe.

**Revisit when.** A 1.x release fixes the hand-graph abort. Test it the cheap way first - a throwaway virtualenv plus a subprocess that constructs a `HandLandmarker` and runs one `detect_for_video` - because construction succeeding does not prove inference does, which is exactly the limit `mediapipe_hands_is_safe()`'s docstring calls out. When it passes, lift the ceiling and the probe can go back to being cheap.

---

## D12 — Face mask: `solvePnP` over MediaPipe's matrix, the crash probe stays, no shipped artwork

**Decision.** Three decisions made together while adding `--face-mask`:

1. `MediaPipeFaceTracker` recovers head pose with `cv2.solvePnP` against a fixed subset of MediaPipe's canonical face model, not MediaPipe's own facial transformation matrix (also on offer from the same `FaceLandmarker` result). `solvePnP` returns an `rvec`/`tvec` pair in OpenCV's own well-defined convention, which feeds `cv2.projectPoints` directly and is testable on its own terms: feed it known 3D points at a known pose and assert it recovers that rotation. MediaPipe's matrix is defined against its own metric space, and decoding it correctly into image space is exactly the kind of convention-guessing whose failure mode is a mask that looks *almost* right - tilted a few degrees off, or drifting at the edge of a turn - which is the hardest class of bug to notice by eye or catch with a test. `solvePnP` failing to converge reports `None`: no pose, no mask, no guess.
2. `face_tracking_is_safe()` ships the same out-of-process crash probe as D10's `mediapipe_hands_is_safe()`, even though the face graph has not been observed to crash on this machine - only the hand graph has (D11: mediapipe 1.0.1's palm detector aborts the process; 0.10.35, the version this project pins to, does not). That the face graph works today on the pinned build proves nothing about a build it hasn't run on: the whole reason D11 exists is that a dependency bump silently swapped in a mediapipe release whose hand graph aborts the process, and there is no reason to trust the face graph would be exempt from a future regression of the same kind. One green result on one build is not a warranty; the probe is what turns "presumably fine" into "checked before it could take the camera down."
3. The repository ships no mask artwork. `Settings.face_mask_path` is a plain string setting - empty by default - and `overlay.load_mask_rgba(None)` falls back to a small mask drawn in code (a dark oval with eye holes), not a bundled PNG. This keeps the feature usable and testable with nothing on disk, and sidesteps any question of a third party's rights to art shipped in this repo. `--face-mask-image PATH` is how you wear your own.

**Context.** Task 5's overlay work and Task 7's CLI/docs work both needed an answer to "where does the mask picture come from," and the design doc had already settled the pose-source question (`docs/superpowers/specs/2026-08-30-face-mask-overlay-design.md`) before implementation started, the same way D6's transport choice was settled up front rather than discovered mid-build.

**Consequence.** The face pose solve is one small, independently testable function (`_to_pose`) rather than a black box trusted because MediaPipe supplied it. `--check`'s `face mask` block costs one cached subprocess spawn the first time it (or `create_face_tracker("auto")`) is asked, exactly like hand tracking. Anyone who wants a specific character or brand mask supplies their own PNG; none is shipped, reviewed, or licensed here.

**Revisit when.** A future mediapipe release is confirmed safe for both graphs on the same build (see D11's revisit condition) - at which point one probe could plausibly stand in for both, rather than each `*_is_safe()` re-verifying its own graph. Also revisit if `docs/superpowers/specs/2026-08-30-face-mask-overlay-design.md`'s solvePnP round-trip test is ever removed - it is the one test that proves the recovered pose is real rather than merely plausible.

---

## D13 — The face mask is clipped to the hand-framed window, and there is no window fill

**Decision.** The quadrilateral the two hands frame is a *window*, not a painted surface. `overlay.hand_quad()` builds it from the first two hands' thumb and index tips in perimeter order; `overlay.draw_face_mask()` renders only inside it. `hand_quad()` returns `None` — and the mask draws nothing at all — when there are fewer than two hands, or when any of the four fingertips is outside `[0, 1]` or NaN. The white `PANEL_COLOR` fill that previously filled the same quadrilateral is gone.

**Context.** The panel began as a way to prove the four corners could be tracked and filled. Once the face mask existed, the useful behaviour was the opposite: not painting the window, but showing the augmentation *through* it. "If there is no magic window then there is no augmentation" is the rule, so absence of a window is a first-class case rather than a degenerate one — three usable corners out of four would describe a confident triangle over the wrong part of the image, which is worse than describing nothing.

**Consequence.** Two things fell out that were not the motivation. Cost dropped sharply: `draw_face_mask` warps and composites inside the window's bounding box instead of the full frame, measured **6.73 ms → 1.92 ms** per frame at 1280x720, and **0.04 ms** when no window exists — which matters because preview drawing is not a timed pipeline stage and so never appears in `--benchmark`. And the mask is drawn *before* the fingertip dots and spans, so the window's own border stays crisp on top of it.

The clip is guarded by `test_nothing_is_drawn_outside_the_window`, which needed three attempts to write honestly: an axis-aligned window makes the test vacuous (the bounding-box crop alone satisfies it), and the excluded wedge has to overlap where the mask actually lands or the polygon mask is unobservable. It now uses a slanted window with the wedge in the lower half, and allows a 1.5px tolerance because `cv2.fillPoly` rasterises a diagonal edge by pixel centres — measured worst case 0.43px, against tens of pixels for a genuine spill.

**Revisit when.** Something other than a face wants to render into the window — a themed background, a second overlay — at which point `hand_quad()` is already the right seam and the clip logic should move out of `draw_face_mask` into a shared compositor.

## D14 — The window is whatever the caller says it is, not always the hand frame

**Decision.** `overlay.window_quad()` decides the region augmentations may touch:
the quadrilateral the fingers frame while `hand_tracking` is on, the whole frame
when it is off. `draw_face_mask`, `draw_face_mask_3d` and `draw_portal` still
refuse to draw without a window; they simply no longer assume what it is. This
supersedes D13's "no window, no augmentation" as an *absolute* — the rule now
holds only while hands are being tracked.

**Context.** D13's "Revisit when" called this: *"Something other than a face
wants to render into the window — a themed background, a second overlay — at
which point `hand_quad()` is already the right seam."* Both arrived. The portal
needed the same clip, and `--face-mask` alone was unusable as an alignment rig
because it could never draw: without hands there was no window, so nothing
rendered and nothing said why.

**Consequence.** `t` became a live toggle between two looks — effects filling
the frame, or collapsing into the portal you frame with your fingers. One
`PreviewWindow._window` feeds both the mask and the portal so they cannot
disagree. A startup warning telling users `--face-mask` "needs `--track-hands`"
was deleted; it had become the opposite of the truth, and the test pinning it
now asserts its absence.

**Revisit when.** A third window source appears (a face-sized ROI, a manual
crop) — `window_quad` is the seam, and it should take the window rather than
infer it from a setting.

## D15 — Augmentations can reach the virtual camera, but only when asked

**Decision.** `overlay.augment()` composites the portal, mask and fingertips,
and is called twice: by `PreviewWindow._compose` (mirrored) and, when
`augment_output` is set, by `Pipeline._augment_quietly` on a copy of the
outgoing frame (unmirrored). Default off. This supersedes D10's "preview-only,
never into the frame the virtual camera sends on".

**Context.** Preview-only was right while fingertip dots were a debugging aid.
It stopped being right once the effect *was* the product: a Batman cowl nobody
in the meeting can see is a private demo. It is also the one failure a user
cannot detect from their own screen — the preview looks perfect while the call
sees a plain face.

**Consequence.** One composition, so what a meeting sees and what you see cannot
drift apart; the only difference is `mirrored`, because a virtual camera sends
true orientation and the conferencing app mirrors self-view itself. The sink
path is guarded: a drawing bug mid-meeting costs an effect, never the video —
`test_a_broken_overlay_does_not_stall_the_outgoing_feed` fails with
`PipelineError: 60 consecutive frame failures` if that guard is removed. Cost
roughly doubles for the effects, since preview and output each composite; at
1280x720 with the 3D warp that is ~13.9 fps, and `--no-preview` buys it back.
Augmentation time is folded into the `blur` stage rather than getting its own,
because three copies of `_STAGES` would have to agree for one number.

**Revisit when.** The preview and the sink want to share one composited buffer
— possible only when `mirror_preview` is off, so it needs a real reason.
