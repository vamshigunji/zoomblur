# PRD: Virtual Camera with Background Blur

Status: Approved - v1 implemented | Owner: gvvamshikrishna@gmail.com | Last updated: August 27, 2026

## 1. Summary

A desktop utility that sits between the physical webcam and any video conferencing app. It captures the raw camera feed, separates the person from the background, applies a blur to everything behind them, and publishes the result as a virtual camera device that Zoom, Meet, Teams, or Discord can select. Zoom already ships background blur, but it is inconsistent across plans and platforms, offers no control over blur strength, and does nothing for the other five apps a person might use in a day. A single virtual camera solves the problem once, everywhere.

## 2. Problem statement

People join video calls from bedrooms, kitchens, and coffee shops. The background is often distracting or private. Existing solutions have three gaps:

- blur quality and availability vary by app, plan tier, and OS;
- no control over blur intensity (it's on or off);
- per-app settings mean reconfiguring the same preference in every tool.

## 3. Goals

- Publish a virtual camera any conferencing app can select without special integration.
- Blur the background in real time at 30fps with visually clean edges around hair, glasses, and hands.
- Give the user a single slider for blur strength and a toggle for on/off.
- Keep total CPU cost low enough that the video call itself is not degraded.

## 4. Non-goals

- Background replacement with images or video (candidate for v2).
- Face filters, AR overlays, or beautification.
- Mobile platforms.
- Recording, streaming, or any capture of the video feed.
- Audio processing of any kind.

## 5. Target users

- **Primary** - remote workers on 3+ video calls per day who want a consistent, private-looking background across whatever app the meeting happens to be in.
- **Secondary** - developers and tinkerers who want a working segmentation pipeline they can fork and extend.

## 6. User stories

1. Start the app and select "Virtual Camera" in Zoom's video settings so the background is blurred without configuring anything inside Zoom.
2. Drag a slider from light to heavy blur.
3. Toggle blur off mid-call without restarting.
4. See a live preview of the output.
5. Pick which physical webcam feeds the pipeline.
6. Settings persist between launches.

## 7. Functional requirements

**7.1 Capture** - enumerate available physical cameras and let the user select one; default 1280x720@30fps with fallback to the closest supported mode; handle camera disconnect gracefully with an error state rather than a crash.

**7.2 Segmentation** - per-pixel person/background mask per frame; feather the mask edge so the transition between sharp subject and blurred background is not a hard cutout; temporally smooth the mask across frames to prevent flicker on static subjects.

**7.3 Blur** - Gaussian blur on the background region only; strength adjustable across a defined range exposed as a 0-100 slider; blur applies to the composited background, not the subject's edges.

**7.4 Output** - publish frames to a virtual camera device visible to other applications; output resolution and frame rate match the configured capture settings; if the virtual camera backend is missing, show an actionable message telling the user what to install.

**7.5 Controls** - camera source dropdown; blur strength slider; blur on/off toggle; live preview pane; settings written to local config and restored on launch.

## 8. Non-functional requirements

| Requirement | Target |
| --- | --- |
| Frame rate | 30fps sustained on a 4-core laptop CPU |
| Per-frame latency | Under 33ms end to end |
| CPU usage | Under 25% of total available CPU |
| Memory | Under 500MB resident |
| Cold start to first frame | Under 3 seconds |
| Data handling | All processing local, no network calls, no frames written to disk |

## 9. Technical approach

**Pipeline:** physical webcam -> capture -> segmentation -> blur + composite -> virtual camera -> conferencing app.

**Segmentation model:** segmentation is a *pluggable backend chain* rather than a single hardcoded model. The resolution order is `mediapipe -> onnx -> null`, selected at startup by `create_segmenter("auto")` and overridable with `--backend`:

- **MediaPipe Selfie Segmentation** - the preferred backend (CPU, single-digit ms, landscape variant). mediapipe 1.0.1 publishes a `py3-none-macosx_11_0_arm64` wheel, so it installs on Python 3.13 / Apple silicon without a build step.
- **ONNX Runtime** - a second backend for anyone who would rather bring their own model (e.g. a RobustVideoMatting or BodyPix export for better hair edges at higher cost). The model path comes from `ZOOMBLUR_ONNX_MODEL` or `~/.cache/zoomblur/*.onnx`.
- **Null segmenter** - a deterministic centered-ellipse mask that requires no model at all, so the pipeline is always runnable and always testable. Backend selection never raises; a missing dependency or missing model logs a warning and falls through to the next backend.

**Performance strategy:** run segmentation on a downscaled frame (e.g. 256x144), upscale the mask to full resolution before compositing; blur the full-resolution frame and composite using the mask as an alpha channel.

**Virtual camera backend:** Windows - OBS Virtual Camera (DirectShow filter); macOS - OBS Virtual Camera (CoreMediaIO DAL plugin); Linux - v4l2loopback kernel module. pyvirtualcam wraps all three behind one API, making it the pragmatic choice for a first version, at the cost of OBS Studio becoming an install prerequisite on Windows and macOS.

**Stack:** Python with OpenCV for capture and image ops, MediaPipe for segmentation (with the ONNX and null backends behind the same `Segmenter` protocol), pyvirtualcam for output; UI can be a simple desktop window, and for a first cut a keyboard-driven OpenCV preview window is sufficient and removes a dependency.

## 10. Known risks

- **Frame budget is tight.** 33ms covers capture, inference, blur, composite, and send; a full-resolution Gaussian blur alone can consume a large share. Mitigate by downscaling for both inference and blur and profiling each stage from day one.
- **Virtual camera setup is a real onboarding cliff.** Requiring an OBS install before the app works at all will lose users. Mitigate by detecting the missing backend and linking directly to the installer with per-platform instructions.
- **Conferencing apps enumerate cameras at launch.** If the app starts after Zoom, the virtual camera will not appear. Document clearly and consider an autostart option.
- **Edge quality on hair and glasses.** Fast models produce visible artifacts, the most common complaint about background blur. Mitigate with mask feathering and temporal smoothing; evaluate a heavier model behind a "high quality" option if the budget allows.
- **macOS camera permissions** must be granted to the app itself, and the DAL plugin approach has been progressively restricted across OS versions. Verify against the current macOS release early. **Verified on macOS 26 (Darwin 25.5) with OBS 32.2.2:** the DAL path is gone in practice — OBS now ships `com.obsproject.obs-studio.mac-camera-extension`, a CoreMediaIO camera extension activated on first 'Start Virtual Camera' and approved under System Settings > General > Login Items & Extensions. `vcam.backend_status()` detects the camera extension first and the legacy DAL plug-in second; detecting only the DAL directory reported 'no backend' on a fully working setup.

## 11. Milestones

- **M1 Passthrough** - capture from webcam, publish unmodified frames to virtual camera, confirm Zoom sees it. Proves the hardest integration point first.
- **M2 Blur working** - segmentation and blur in the pipeline, hardcoded settings, correctness over speed.
- **M3 Performance** - downscaled inference, profiling, hit 30fps on the reference machine.
- **M4 Controls** - preview window, slider, toggle, camera selection, persisted config.
- **M5 Packaging** - single-command install, backend detection with helpful errors, setup docs.

## 12. Success metrics

- Sustains 30fps on the reference laptop with CPU under 25%.
- Works end to end in Zoom, Google Meet, and Teams without app-specific code.
- A new user gets from download to blurred feed in under five minutes.
- No frame drops or crashes across a 60-minute continuous session.

## 13. Resolved decisions

1. **Is a GUI needed for v1, or is a keyboard-driven preview window enough?** No GUI. An OpenCV preview window with a trackbar plus keyboard controls ships in v1; it satisfies stories 2-4 with zero extra dependencies. A native GUI is v2, gated on real user demand.
2. **What units should blur strength use?** An abstract 0-100 scale, mapped internally to a kernel radius proportional to frame width so the perceived blur is resolution-independent. Kernel radius is an implementation detail users should not have to reason about.
3. **Should background replacement be folded into v1?** No. The mask + composite path already supports it (swap the blurred plate for an image), so the marginal cost is small, but it adds asset management, aspect-ratio fitting, and a file picker to the UI - all scope that competes with hitting the frame budget. It stays v2, and `effects.composite()` is written so that v2 is a small change.
4. **Should the app auto-launch on login so it beats the conferencing app to camera enumeration?** Not in v1. Ship it as documented guidance ("start ZoomBlur before your meeting app") plus a `--check` preflight. A login item is a packaging/permissions problem per OS and belongs with M5+ installers.

## 14. Implementation status

The v1 package lives in `zoomblur/` and is ten modules: `__init__.py` (a PEP 562 lazy loader, so `import zoomblur` costs nothing but the standard library), `config.py`, `capture.py`, `segmentation.py`, `effects.py`, `vcam.py`, `pipeline.py`, `ui.py`, `cli.py` and `__main__.py`. Mapping the milestones to what actually shipped:

| Milestone | Shipped as | Status |
| --- | --- | --- |
| M1 Passthrough | `zoomblur/capture.py` (`CameraSource`, `list_cameras`, `CameraInfo`, `CameraError`) -> `zoomblur/vcam.py` (`VirtualCameraSink`, `NullSink`, `backend_status`, `install_hint`), wired by `zoomblur/pipeline.py` (`Pipeline`). Blur off (`--no-blur`) is the passthrough path. | Code complete; **Zoom/Meet/Teams enumeration not verified on this machine** - see below. |
| M2 Blur working | `zoomblur/segmentation.py` (`Segmenter` protocol, `MediaPipeSegmenter`, `OnnxSegmenter`, `NullSegmenter`, `MaskPostProcessor`, `create_segmenter`, `available_backends`, `cache_dir`, `find_mediapipe_model`, `find_onnx_model`) and `zoomblur/effects.py` (`blur_radius_for`, `blur_background`, `composite`, `process_frame`). | Complete. |
| M3 Performance | Downscaled inference (default 256x144) in `_BaseSegmenter`, which resizes the frame with `INTER_AREA` before calling the network and hands the raw small mask to a single `MaskPostProcessor` (feather -> temporal EMA -> one upscale); downscaled blur (`blur_background(..., downscale=0.5)`); per-stage profiling via `pipeline.StageTimings` / `pipeline.Stats`; `zoomblur --benchmark N` prints the per-stage profile. | Complete and measured on a 12-core M-series MacBook (1280x720, `mediapipe` backend, blur 50, real webcam): segment 4.42 ms, blur 1.78 ms, send ~0 ms - **6.20 ms mean / 7.45 ms p95 of processing** against the 33 ms budget, 25.5 ms of headroom. CPU 6.9 s over an 11.8 s 300-frame run (59% of one core, ~5% of the machine, well under the 25% target); 368 MB resident, under the 500 MB target. The `--benchmark` verdict judges processing time, not `total`, because `capture` (22.9 ms mean) is dominated by blocking on the camera's own 30 fps clock rather than by work this process does. |
| M4 Controls | `zoomblur/ui.py` (`PreviewWindow`: "Blur" trackbar 0-100; keys q/ESC quit, b toggle, +/- adjust by 5, s save, h toggle HUD; HUD shows fps + per-stage ms + blur state) and `zoomblur/config.py` (`Settings`, `Settings.clamped`, `config_path`, `load_settings`, `save_settings`). Camera selection is `--camera N` plus `--list-cameras` rather than a dropdown. | Complete, with the dropdown from 7.5 delivered as a CLI flag. |
| M5 Packaging | `pyproject.toml`, `requirements.txt`, `zoomblur/cli.py` + `zoomblur/__main__.py` (`build_parser`, `main`), `zoomblur --check` for backend detection, `zoomblur/vcam.py::install_hint()` for per-platform install instructions, and `setup.sh` / `setup.ps1` for one-command install, and `README.md` for setup docs. | Complete. `setup.sh` (macOS/Linux) and `setup.ps1` (Windows) are the single-command install: venv, packages, model fetch, backend detection, then `--check`. Idempotent, and verified on this machine from both a cold start (fresh venv + empty model cache) and a re-run. |

### Not verified on this machine

Be honest about the gap between "implemented" and "proven":

- **End-to-end conferencing check (M1, success metric 2).** `pyvirtualcam` 0.15.0 *is* installed here, but confirming that Zoom, Google Meet, and Teams enumerate the ZoomBlur device also needs OBS Studio (for the CoreMediaIO DAL plug-in on macOS), which is not installed. `VirtualCameraSink` has therefore only been exercised through `NullSink` and `--dry-run`; `--check` correctly reports the missing DAL plug-in with an install URL.
- **Performance targets (M3, section 8, success metric 1).** Measured on this machine (M-series macOS, Python 3.13, 1280x720, blur 50, inference 256x144), against a synthetic source and the null sink at 120 frames: `none` sustains 527 fps, `mediapipe-tasks` 244 fps unpaced, both holding an exact 30.0 fps when paced. Against the real camera, `--benchmark 60 --dry-run` gives capture 26.1 ms, segment 1.1 ms, blur 2.1 ms, total 29.3 ms mean / 35.0 ms p95 - so the *pipeline's own* share of the 33 ms budget is comfortable and capture dominates. The **<25% CPU and <500MB numbers remain unmeasured**, as does cold-start-to-first-frame, and the reference 4-core laptop has not been used.
- **60-minute soak (success metric 4).** No long-running session has been executed.
- **MediaPipe backend out of the box.** The `MediaPipeSegmenter` tasks path has now been run against a real `selfie_segmenter.tflite` and works. But mediapipe 1.0.1 ships **neither** a bundled `.tflite` **nor** the legacy `solutions.selfie_segmentation` graph, so `pip install "zoomblur[mediapipe]"` alone still lands on `NullSegmenter` until the user supplies a model. `available_backends()` and `--check` report this honestly rather than advertising a backend that would silently fall back.
- **Time-to-first-blurred-feed under five minutes (success metric 3).** Not user-tested, and the mediapipe model gap above works against it.
