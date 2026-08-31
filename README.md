# ZoomBlur

ZoomBlur is a virtual webcam that blurs your background. It opens your real camera, runs a person-segmentation model on each frame, blurs everything that is not you, and republishes the result as a *second* camera device that Zoom, Google Meet, Teams, Discord or OBS can select. It exists because most conferencing apps either lack background blur, hide it behind a paid tier, or burn CPU doing it badly — ZoomBlur does it once, in one place, at 720p30, and every app gets it for free. It runs with nothing but `opencv-python` and `numpy` installed; `mediapipe` and a virtual-camera backend are what turn it from a demo into something you actually take a meeting on.

## Pipeline

```
  ┌────────────┐   BGR frame    ┌──────────────────────────────────┐
  │  webcam    │ ─────────────► │  capture.CameraSource            │
  │ /dev/video │  1280x720      │  negotiates the closest mode     │
  └────────────┘                └──────────────┬───────────────────┘
                                               │ full-res frame
                 ┌─────────────────────────────┼─────────────────────────────┐
                 │                             │                             │
                 ▼ downscale to 256x144        ▼                             ▼ downscale to 256px wide
  ┌──────────────────────────────┐  ┌────────────────────────────┐  ┌───────────────────────────┐
  │ segmentation.Segmenter       │  │ effects.blur_background    │  │ hands.HandTracker          │
  │  mediapipe → onnx → null     │  │  downscale 0.5 → gaussian  │  │  mediapipe → none          │
  └──────────────┬───────────────┘  │  → upscale (8x cheaper)    │  └──────────────┬─────────────┘
                 │ raw mask 256x144  └──────────────┬─────────────┘                 │ fingertips —
                 ▼                                  │ blurred frame                 │ preview only,
  ┌──────────────────────────────┐                  │                              │ never reaches
  │ segmentation.MaskPostProcessor│                 │                              │ vcam below
  │  feather → temporal EMA       │                 │                              │
  │  → upscale to full res        │                 │                              │
  └──────────────┬───────────────┘                  │                              │
                 │ alpha mask, float32 [0,1]        │                              │
                 └──────────────┬─────────────────────┘                            │
                                ▼                                                   │
                  ┌──────────────────────────────┐                                 │
                  │ effects.composite            │                                 │
                  │  sharp*α + blurred*(1-α)     │                                 │
                  └──────────────┬───────────────┘                                 │
                                 │                                                  │
              ┌──────────────────┴──────────────────┐                              │
              ▼                                     ▼                              │
 ┌─────────────────────────┐          ┌──────────────────────────┐                 │
 │ vcam.VirtualCameraSink  │          │ ui.PreviewWindow         │◄─────────────────┘
 │  OBS DAL / DirectShow / │          │  HUD + trackbar + keys   │
 │  v4l2loopback           │          │  + fingertip dots        │
 └───────────┬─────────────┘          └──────────────────────────┘
             ▼
    Zoom / Meet / Teams
```

The `track` stage's only arrow goes to the preview box — that is the whole point of it: nothing it produces ever reaches the virtual camera, so a clean outgoing feed is structural, not a discipline anyone has to remember.

`pipeline.Pipeline` owns that loop and times every stage; `cli.py` wires it together.

---

## Install

One command. It needs Python 3.11+ and nothing else.

```bash
git clone <your-fork> zoomblur && cd zoomblur
./setup.sh                      # Windows: .\setup.ps1
```

That creates a `.venv`, installs ZoomBlur and MediaPipe into it, fetches the segmentation model, points you at a virtual-camera backend if you have none, and finishes by running `zoomblur --check` so you can see exactly what is and is not ready.

It is safe to re-run — every step skips itself if it is already done, which also makes it the fastest way to repair a half-finished install.

| Flag | |
| --- | --- |
| `--yes` / `-Yes` | Assume yes to the prompts (installing OBS, `sudo modprobe`). For CI or unattended setup. |
| `--no-model` / `-NoModel` | Skip the model download. You will get the placeholder mask. |
| `--no-backend` / `-NoBackend` | Skip the virtual-camera backend step. `--dry-run` still works. |
| `--help` | Print the above. |

The script asks before doing anything that needs `sudo` or installs software system-wide, and never touches anything outside the project directory, the model cache, and (only with your say-so) the camera backend. Answer no to everything and you still get a working `--dry-run` setup.

<details>
<summary><b>Manual install</b> — if you would rather run the steps yourself, or the script fails</summary>

ZoomBlur needs Python **3.11+**.

#### 1. Install the package

```bash
git clone <your-fork> zoomblur && cd zoomblur
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[mediapipe]"
```

The `[mediapipe]` extra is what gives you real person segmentation. Without it ZoomBlur still starts, but falls back to a placeholder mask — see [Troubleshooting](#troubleshooting). Other extras: `.[onnx]` for the ONNX Runtime backend, `.[dev]` for pytest.

**You also need a model file.** The app itself never downloads anything (`setup.sh` does this step for you), and mediapipe 1.x no longer bundles a selfie-segmentation model of its own, so the extra alone leaves you on the placeholder mask. One command fixes it permanently:

```bash
mkdir -p ~/.cache/zoomblur
curl -L -o ~/.cache/zoomblur/selfie_segmenter.tflite \
  https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite
```

`zoomblur --check` tells you which of the two pieces is missing, and prints nothing about mediapipe once both are in place.

#### 2. Install a virtual-camera backend

`pyvirtualcam` (a hard dependency, installed for you) does not create the camera device itself — the operating system does. You need one of these:

| Platform | What to install | How to activate |
| --- | --- | --- |
| **macOS** | [OBS Studio](https://obsproject.com/download) | Launch OBS **once** and click **Start Virtual Camera**, then approve the extension when macOS asks (**System Settings → General → Login Items & Extensions → Camera Extensions**). You can quit OBS afterwards — the camera stays. OBS 29+ on macOS 12.3+ installs a CoreMediaIO *camera extension*; older pairings install a DAL plug-in into `/Library/CoreMediaIO/Plug-Ins/DAL`. ZoomBlur detects either. |
| **Windows** | [OBS Studio](https://obsproject.com/download) | Launch OBS once and click **Start Virtual Camera** so it registers its DirectShow filter. |
| **Linux** | `v4l2loopback` (e.g. `sudo apt install v4l2loopback-dkms`) | `sudo modprobe v4l2loopback devices=1 card_label="ZoomBlur" exclusive_caps=1` |

The Linux `modprobe` line is not optional and does not survive a reboot — put it in `/etc/modules-load.d/` with the options in `/etc/modprobe.d/` if you want it permanent. `exclusive_caps=1` is what makes Chrome and Zoom recognise the node as a real camera.

#### 3. macOS only: grant camera permission to your terminal

macOS grants camera access to the **application that hosts the process**, not to Python. That is your terminal — Terminal.app, iTerm2, VS Code, whatever you type `zoomblur` into. The first run should trigger a prompt; if it does not, or you dismissed it, go to **System Settings → Privacy & Security → Camera** and enable your terminal app. If you switch terminals you have to grant it again for the new one.

---

</details>

## Quickstart

If you ran `setup.sh` the first of these has already happened; run it again any time you want to re-check.

```bash
zoomblur --check          # is the virtual camera ready? which segmenter will I get?
zoomblur --list-cameras   # which index is my webcam?
zoomblur                  # go
zoomblur --batman-mode    # ...or go as Batman
zoomblur --jerry-mode     # ...or as Jerry
```

`--check` prints the detected virtual-camera backend, an actionable message if it is missing, and the list of segmentation backends that look usable. `--list-cameras` prints an `INDEX / BACKEND / NAME` table; pass the index you want as `--camera N` if it is not `0`.

Then, **while ZoomBlur is still running**, open Zoom and go to **Settings → Video → Camera** and pick **OBS Virtual Camera** (macOS/Windows) or **ZoomBlur** (Linux, the `card_label` you set in the `modprobe` line). Same idea in Meet (gear icon → Video), Teams (Settings → Devices) and Discord (Voice & Video).

Press `q` in the preview window to stop.

### The gotcha: start ZoomBlur *before* Zoom

Conferencing apps enumerate camera devices **once, at launch**. If Zoom is already open when the virtual camera appears, ZoomBlur will not be in its dropdown, and no amount of reopening the Settings pane will fix it. The order is always:

1. Start ZoomBlur (and, on macOS/Windows, make sure the OBS virtual camera device exists).
2. *Then* launch Zoom / Meet / Teams.
3. Select the virtual camera.

If you forgot, just quit the conferencing app completely and reopen it — ZoomBlur can keep running.

---

## Command line reference

Every flag overrides the persisted config file for that run. On a clean exit the effective settings are written back, so `zoomblur --blur 70` once means 70 is your new default.

| Flag | Value | Meaning |
| --- | --- | --- |
| `--list-cameras` | — | Print the capture devices this machine exposes, then exit. |
| `--check` | — | Print virtual-camera and segmentation backend status, then exit. |
| `--benchmark N` | 1–100000 | Process N frames with no preview, print a per-stage latency profile, then exit. |
| `--camera N` | 0–1000000 | Camera index to open. |
| `--width N` | 160–3840 | Requested capture width. |
| `--height N` | 160–3840 | Requested capture height. |
| `--fps N` | 1–60 | Requested capture frame rate. |
| `--blur N` | 0–100 | Background blur strength. |
| `--no-blur` | — | Start with the blur disabled (pass-through video). Toggle it back with `b`. |
| `--backend B` | `auto`, `mediapipe`, `onnx`, `none` | Segmentation backend. `auto` walks mediapipe → onnx → none. |
| `--track-hands` / `--no-track-hands` | — | Track thumb + index fingertips and show them in the preview (default: off). Preview-only — never sent to the virtual camera. Toggle back off with `--no-track-hands`. |
| `--max-hands N` | 1–4 | How many hands to track at once (default: 2). |
| `--face-mask` / `--no-face-mask` | — | Warp a mask onto your tracked face (default: off). Preview-only unless `--augment-output`. Toggle back off with `--no-face-mask`. |
| `--face-mask-image PATH` | path | PNG (with alpha) to use as the mask instead of the built-in drawn placeholder. |
| `--face-mask-3d` / `--no-face-mask-3d` | — | Warp the mask across the tracked face *mesh* rather than a flat plane, so it bends over your nose and foreshortens when you turn. Costs several times more per frame. |
| `--face-mask-scale N` | 0.2–6.0 | Fine-tune the fit (default 1.0). The mask is auto-sized from its own artwork, so 1.0 is the measured fit and this only nudges it. |
| `--face-mask-debug` / `--no-face-mask-debug` | — | Mark the six landmarks the head pose is solved from, so you can see whether the mask's eye holes sit on your eyes. |
| `--portal-scene PATH` | path | Image to show behind you, replacing your real background. With `--track-hands` it appears only inside the window your hands frame; without it, across the whole picture. |
| `--augment-output` / `--no-augment-output` | — | Send the mask, portal and fingertips to the virtual camera too (default: off — the preview shows the effects, the meeting sees only the blur). |
| `--batman-mode` | — | The whole stack in one flag: bundled cowl warped in 3D, Gotham behind you, sent to the call. Any flag you give explicitly still wins. |
| `--jerry-mode` | — | Same, wearing Jerry's whole head with a mouse-height house behind you. |
| `--no-preview` | — | Do not open the local preview window (stop with Ctrl-C). |
| `--dry-run` | — | Run the whole pipeline but discard frames instead of publishing them. Needs no virtual-camera backend. |
| `--config PATH` | path | Config file to read and write instead of the default. |
| `-v`, `-vv` | — | Increase log verbosity (`-v` info, `-vv` debug). Repeatable. |
| `--version` | — | Print the version and exit. |
| `-h`, `--help` | — | Full help. |

`python -m zoomblur` is equivalent to the `zoomblur` script.

**Exit codes:** `0` success (including `q` and Ctrl-C) · `1` unexpected error · `2` camera problem · `3` virtual-camera problem. Expected failures print one actionable line, never a traceback.

### Preview window controls

| Input | Action |
| --- | --- |
| `q` / `Q` / `Esc` | Quit. |
| `b` / `B` | Toggle blur on/off. |
| `+` or `=` | Increase blur strength by 5. |
| `-` or `_` | Decrease blur strength by 5. |
| `t` / `T` | Toggle fingertip tracking on/off. |
| `f` / `F` | Toggle the face mask on/off. |
| `s` / `S` | Save the current settings to the config file. |
| `h` / `H` | Toggle the HUD overlay. |
| **"Blur" trackbar** | Drag to set strength 0–100 live. |
| Window close button | Quit. |

The HUD shows measured fps, per-stage milliseconds (`cap` / `seg` / `trk` / `fac` / `blur` / `send`), the blur state and strength, and the active segmentation backend. The preview is mirrored by default (it is a mirror, not the outgoing feed — what Zoom sees is un-mirrored); set `mirror_preview` to `false` in the config to turn that off.

### Fingertip tracking

`--track-hands` tracks the **thumb and index fingertip** of each detected hand and draws a colour-coded dot on each in the preview window, up to `--max-hands` hands (default 2, 1–4). Each hand is also drawn with its own thumb-to-index span, fading from the thumb's red to the index's orange. When two hands are visible, they are additionally joined thumb-to-thumb and index-to-index in those same colours, closing a quadrilateral. That quadrilateral is the **window**: with `--face-mask` on, the face mask is drawn only inside it, so the augmentation appears where your hands frame it and nowhere else. No window — fewer than two hands, or a fingertip the tracker cannot place — means no mask at all. It is preview-only: the dots are drawn on the window's own copy of the frame, never on the frame that reaches the virtual camera, so nobody in the call ever sees them. Toggle it live with the `t` key, or persist it with `--track-hands` / `--no-track-hands` (same on/off/leave-as-is convention as `--blur`).

It needs both mediapipe and a hand landmark model on disk:

```
curl -L -o ~/.cache/zoomblur/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

`setup.sh` / `setup.ps1` fetch this automatically, the same way they fetch the segmentation model. If the model is missing, or this build of mediapipe can't run the hand graph at all, `--track-hands` shows no dots at all — it never fakes any. Run `zoomblur --check` to see which case you're in.

### Face mask

`--face-mask` tracks your head pose (position, rotation) and warps a mask image onto your face, so it turns and tilts with your head instead of sliding across it flat. Toggle it live with the `f` key, or persist it with `--face-mask` / `--no-face-mask` (same on/off/leave-as-is convention as `--blur` and `--track-hands`).

By default it is **preview-only** — drawn on the window's own copy of the frame, so nobody in the call sees it. `--augment-output` sends it to the virtual camera as well. That default is deliberate: what a meeting sees is not a thing to change by accident, and a mask visible only to you is the one failure you cannot spot from your own screen.

**Where it goes.** With `--track-hands` on, the mask (and the portal) are confined to the quadrilateral your thumbs and index fingers frame — no window, no augmentation. With hand tracking off, the whole frame is the window and the effects apply everywhere. The `t` key toggles between the two live.

**How it is fitted.** Placement is solved from the artwork itself rather than guessed: its eye holes say where the mask goes, and how wide it is at that eye row says how big. Sizing deliberately does *not* come from the eye holes — a cowl's eye slits are far wider than eyes, and sizing by them inflates the whole mask. Head-on, the shipped cowl lands within about 1% of your eye midpoint. `--face-mask-debug` draws the landmarks so you can check that on your own face.

The shipped default is not third-party artwork — it's a small domino-style mask drawn in code (a dark oval with eye holes) so the feature works and is testable with nothing on disk. Point `--face-mask-image PATH` at your own PNG (with an alpha channel; a plain BGR image gets treated as fully opaque) to wear that instead — a plain, unreadable, or wrong-format file falls back to the placeholder with a logged warning rather than stopping the camera.

It needs both mediapipe and a face landmark model on disk:

```
curl -L -o ~/.cache/zoomblur/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

`setup.sh` / `setup.ps1` fetch this automatically, the same way they fetch the segmentation and hand models. If the model is missing, or this build of mediapipe can't run the face graph at all, `--face-mask` shows no mask at all — it never fakes one. Run `zoomblur --check` to see which case you're in.

### Bundled looks

```bash
zoomblur --batman-mode    # cowl + rain-soaked Gotham
zoomblur --jerry-mode     # Jerry's head + a mouse-height house
```

One flag for the whole stack: the mask warped across your face mesh in 3D, a scene replacing your background, and all of it sent to the virtual camera so the call sees it too. Each expands to `--face-mask --face-mask-3d --face-mask-image <mask> --portal-scene <scene> --augment-output --no-blur`, and **any flag you pass explicitly still wins** — `--batman-mode --no-augment-output` really does keep it off the call, so you can try the look privately first. Add `--track-hands` to shrink the whole effect into a portal your fingers frame.

The artwork ships with the package (`zoomblur/data/`), so it works from a fresh clone with no downloads. `zoomblur --check` lists the bundled assets and names any that are missing.

**Adding your own look** is one entry in `_PRESETS` (`zoomblur/cli.py`) plus two images; the `--<name>-mode` flag, the `--check` listing and the startup banner all generate from that table.

#### Telling ZoomBlur where a mask's eyes are

Placement is normally measured from the artwork's *transparent eye holes* — a cut-out mask states where its eyes are by having holes there, which is how the Batman cowl works. A **solid** mask has its own eyes painted on and no holes at all, and that cannot be inferred from pixels (on the Jerry artwork the two largest bright regions are its ears). Such a mask declares them instead, in a `.json` beside the image:

```json
{"eye_left": [253.6, 341.9], "eye_right": [483.4, 341.7]}
```

Pixel coordinates in that image, left and right as you look at it. Everything else is still measured — how wide the artwork is at that eye row is what sizes the mask, and the alpha channel already says that. A missing sidecar means "measure it"; a broken one logs a warning and falls back to measuring, never to a stalled camera.

It also turns hand tracking **off** explicitly. A saved config with hands tracked would otherwise leave every effect windowless and invisible until you raised both hands — indistinguishable from the feature being broken.

Expect roughly 11–16 fps at 720p depending on whether the preview is open; the 3D warp composites once for the preview and once for the outgoing frame, so `--no-preview` buys back about half of it once you are happy with the look.

---

## Configuration file

JSON, written atomically, at:

```
$XDG_CONFIG_HOME/zoomblur/config.json      # if XDG_CONFIG_HOME is set to an absolute path
~/.config/zoomblur/config.json             # otherwise (all platforms)
```

A missing, unreadable or corrupt file silently yields defaults — ZoomBlur never refuses to start over its own config. Unknown keys are ignored and every value is clamped into its legal range on both load and save.

| Field | Default | Range | Meaning |
| --- | --- | --- | --- |
| `camera_index` | `0` | 0–1000000 | Which capture device to open. |
| `width` | `1280` | 160–3840, rounded down to even | Requested capture width. |
| `height` | `720` | 160–3840, rounded down to even | Requested capture height. |
| `fps` | `30` | 1–60 | Requested capture frame rate. |
| `blur_strength` | `50` | 0–100 | User-facing blur amount. 100 maps to a Gaussian kernel of ~8% of the frame width (~101 px at 720p). |
| `blur_enabled` | `true` | bool | Start with blur on. |
| `segmentation_backend` | `"auto"` | `auto` / `mediapipe` / `onnx` / `none` | Which segmenter to prefer; failures fall through to the next one in that order. |
| `inference_width` | `256` | 64–640 | Width the segmentation network runs at. |
| `inference_height` | `144` | 64–640 | Height the segmentation network runs at. |
| `mask_feather` | `9` | 1–31, forced odd | Blur kernel applied to the mask *at inference scale*, in px. Higher = softer, more forgiving edge. |
| `mask_smoothing` | `0.6` | 0.0–0.95 | Temporal EMA weight across frames. `0` disables smoothing (crisp but flickery); higher is steadier but lags fast movement. |
| `high_quality` | `false` | bool | Blur at full resolution instead of half. Noticeably prettier at high strength, roughly 3x the blur cost. No CLI flag — set it here. |
| `show_preview` | `true` | bool | Open the local preview window. `--no-preview` overrides it for one run. |
| `mirror_preview` | `true` | bool | Mirror the *preview only*. Does not affect the published stream. |

### Environment variables

| Variable | Purpose |
| --- | --- |
| `ZOOMBLUR_ONNX_MODEL` | Path to a segmentation `.onnx` model for the `onnx` backend. |
| `ZOOMBLUR_MEDIAPIPE_MODEL` | Path to a `.tflite` MediaPipe segmenter model (used by the tasks API path). |
| `ZOOMBLUR_CACHE_DIR` | Where ZoomBlur looks for models. Defaults to `$XDG_CACHE_HOME/zoomblur`, else `~/.cache/zoomblur`. |
| `XDG_CONFIG_HOME` | Moves the config file (see above). |

ZoomBlur never downloads anything at runtime — `setup.sh` fetches the MediaPipe model once, at install time, and that is the only network access involved. If you want the `onnx` backend, drop a model into the cache directory yourself or point `ZOOMBLUR_ONNX_MODEL` at one.

---

## Performance

The whole design follows from one number: at 720p30 you get **33.3 ms per frame** for capture, segmentation, blur, composite and send combined. Two tricks buy that budget back. First, segmentation runs on a **256x144 downscale** of the frame — the mask is a soft alpha map, so the detail you would gain at full resolution is detail that feathering throws away anyway; the mask is then feathered, blended with the previous frame's mask (temporal EMA, to stop edges shimmering) and upscaled to full resolution. Second, the **blur runs at half resolution** with a proportionally reduced kernel and sigma, then upscales: Gaussian blur is separable and costs `O(w·h·k)`, so halving each linear dimension quarters the pixels *and* halves the kernel, about 8x cheaper, and since the output is low-pass by construction the discarded detail is exactly what the blur was going to destroy. That takes a ~20–25 ms full-resolution blur down to ~3 ms.

### Measuring it

```bash
zoomblur --benchmark 300
```

That runs 300 frames with no preview and prints mean / p50 / p95 / max milliseconds for `capture`, `segment`, `blur`, `send` and `total`, plus a verdict against the 33.3 ms budget.

The verdict is measured on **processing time** (`total` minus `capture`), not on `total`. That distinction matters: `capture` is mostly time spent *blocked on the camera's own frame clock*, so at 30 fps a perfectly healthy webcam still contributes ~33 ms to `total`. Judging the budget on `total` would tell you to lower your resolution to fix your webcam's frame rate.

- **PASS** — p95 processing fits inside the budget, with the headroom printed.
- **MARGINAL** — mean processing fits but p95 overshoots; you will drop occasional frames.
- **FAIL** — mean processing itself exceeds the budget.

Measured on a 12-core M-series MacBook, 1280x720, `mediapipe` backend, blur strength 50:

```
stage           mean       p50       p95       max   (ms)
capture        22.88     24.98     29.97     41.15
segment         4.42      4.56      5.33      5.88
blur            1.78      1.76      2.22      4.52
send            0.00      0.00      0.00      0.01
total          29.09     31.41     35.66     45.51

processing  : 6.20 ms mean, 7.45 ms p95
verdict     : PASS - headroom of 25.5 ms
```

Over a 300-frame run that costs **6.9 s of CPU across 11.8 s of wall clock** — 59% of one core, ~5% of a 12-core machine — at **368 MB** resident.

Add `--dry-run` to benchmark the pipeline without a virtual-camera backend installed (ZoomBlur does this automatically if no backend is available, and says so).

### If you miss 30 fps

Read the table before you change anything — the fix depends on which stage is fat.

| Fat stage | What to do |
| --- | --- |
| `segment` | Lower `inference_width` / `inference_height` (e.g. `192x108`). This is the single biggest lever. If you are on `onnx`, try `--backend mediapipe`. |
| `blur` | Make sure `high_quality` is `false`. Lower `blur_strength` — cost scales with kernel size. |
| `capture` | Usually not a problem: most of this is blocking on the camera's frame clock, which is why the verdict excludes it. Only act if it is *above* ~1000/`fps` ms — then drop the capture resolution (`--width 960 --height 540`, or `--width 640 --height 480`). Some webcams are also just slow at their top mode; try `--fps 30` explicitly rather than letting the driver pick 60. |
| `send` | Reduce output resolution (it follows capture resolution). Little else is tunable here. |
| Everything, uniformly | `--width 1280 --height 720` is the sweet spot; 1080p roughly doubles every pixel stage. Close other camera-hungry apps. |

`mask_smoothing` and `mask_feather` are effectively free — they operate on a 256x144 buffer — so tune them for looks, not speed.

---

## How it is structured

| Module | Responsibility |
| --- | --- |
| `zoomblur/config.py` | `Settings` dataclass, clamping, atomic JSON load/save. Standard library only. |
| `zoomblur/capture.py` | `CameraSource` and `list_cameras()`. Negotiates the closest supported camera mode and reports it in `negotiated_note`. |
| `zoomblur/segmentation.py` | `MediaPipeSegmenter`, `OnnxSegmenter`, `NullSegmenter`, the `MaskPostProcessor` (feather + EMA + upscale), and `create_segmenter()` which never raises. |
| `zoomblur/effects.py` | `blur_radius_for`, `blur_background`, `composite`, `process_frame`. Pure functions, validated shapes. |
| `zoomblur/vcam.py` | `VirtualCameraSink`, `NullSink`, `backend_status()`, `install_hint()`. The only module that knows about OBS / v4l2loopback. |
| `zoomblur/pipeline.py` | The hot loop, `StageTimings`, rolling `Stats`, and live `update_settings()`. Every collaborator is injectable. |
| `zoomblur/ui.py` | `PreviewWindow`: HUD, trackbar, keys. Disables itself permanently on the first GUI failure and lets the stream keep running. |
| `zoomblur/cli.py` | Argument parsing, config layering, the informational sub-commands, and exit codes. |
| `zoomblur/__main__.py` | Two lines, so `python -m zoomblur` is the `zoomblur` script. |
| `zoomblur/__init__.py` | PEP 562 lazy loader for the public names (`Settings`, `CameraSource`, `Pipeline`, …). Standard library only. |

Optional dependencies (`cv2` aside) are imported lazily *inside functions*, and `import zoomblur` itself imports nothing heavier than the standard library — so every module imports cleanly on a machine with only numpy and OpenCV.

### Running the tests

```bash
pip install -e ".[dev]"
pytest
```

The suite needs no camera and no virtual-camera backend: `NullSink` and `NullSegmenter` stand in for the hardware, and the preview is never constructed.

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `zoomblur --check` says the virtual camera sink is not usable; exit code 3 | No OBS DAL plug-in / DirectShow filter / `v4l2loopback` module. | Follow the message `--check` prints — it names the exact missing piece. macOS & Windows: install OBS Studio and click **Start Virtual Camera** once. Linux: `sudo modprobe v4l2loopback devices=1 card_label="ZoomBlur" exclusive_caps=1`. Meanwhile `zoomblur --dry-run` exercises everything else. |
| Blur is a fixed oval in the middle of the frame and does not follow you; the log warns "Using the null segmenter" and the HUD shows `null-ellipse` | Either `mediapipe` is not installed, or it is installed but has **no model file** — mediapipe 1.x bundles none — and no ONNX model was found, so `create_segmenter` fell through to `NullSegmenter`. It is a deliberate placeholder, not a broken model. | Run `zoomblur --check`: it says which of the two is missing. Install with `pip install -e ".[mediapipe]"`, then fetch the `.tflite` with the `curl` in [Install](#1-install-the-package). `mediapipe` should then appear under `segmentation backends`. |
| `Camera N opened but delivered no frames`, or the device will not open at all; exit code 2 | Another application is holding the camera exclusively, or the index is wrong. | Quit Zoom/Meet/Teams/Photo Booth/OBS and try again — most OSes hand a webcam to one process at a time. Run `zoomblur --list-cameras` and use the index it reports. |
| Preview window is black, but Zoom shows video | The camera is warming up, or an auto-exposure driver needs a second. | Give it a couple of seconds. If it stays black, it is a capture problem, not a preview problem — check the two rows above. |
| Preview never appears at all, ZoomBlur keeps streaming | Headless environment, no display server, or an OpenCV build without GUI support. This is by design: the preview disables itself and logs one warning. | Run with `-v` to see the warning, or just use `--no-preview` and stop with Ctrl-C. |
| macOS: opening the camera fails, or it opens and delivers nothing, right after a fresh install | The camera permission belongs to your **terminal app**, not to Python. | **System Settings → Privacy & Security → Camera** → enable Terminal / iTerm2 / VS Code — whichever you launched `zoomblur` from. Restart the terminal afterwards. Grant it again if you switch terminals. |
| Linux: `--check` says v4l2loopback is loaded but no `/dev/video*` node exists | The module was loaded without `devices=1`. | Reload it: `sudo rmmod v4l2loopback && sudo modprobe v4l2loopback devices=1 card_label="ZoomBlur" exclusive_caps=1`. |
| Linux: the device exists but Chrome/Zoom will not list it | Missing `exclusive_caps=1`. | Reload the module with that option — browsers reject loopback nodes that advertise both capture and output. |
| Linux: `/dev/video*` exists but ZoomBlur cannot read your real webcam | Your user is not in the `video` group. | `sudo usermod -aG video $USER`, then log out and back in. |
| The virtual camera is missing from Zoom's dropdown even though ZoomBlur is running | Zoom enumerated cameras at launch, before the device existed. | Quit Zoom **completely** and relaunch it. Always start ZoomBlur first. |
| Everything works but the frame rate is poor | See [Performance](#performance). | `zoomblur --benchmark 300` and read the fattest stage. |
| `--track-hands` is on but I see no dots | Missing `hand_landmarker.task`, mediapipe not installed, or this build of mediapipe can't run the hand graph at all. `NullHandTracker` reports no hands rather than faking any, so this is silent by design. | Run `zoomblur --check` and read the `hand tracking` block — it names which case you're in and how to fix it. |

Anything unexpected: re-run with `-vv` for a full debug log, including the traceback that is normally suppressed.

---

## License

MIT — see [LICENSE](LICENSE).

Two things in this repository are not ZoomBlur's to license, and are listed in
[NOTICE](NOTICE): the bundled face mesh (`zoomblur/data/canonical_face.npz`) is
a modified derivative of MediaPipe's canonical face model, Apache 2.0, whose
text is included as [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0); and the two
`--batman-mode` images depict a character owned by DC Comics / Warner Bros.,
included for personal and demonstrative use. Replace them before any commercial
use — nothing in the code depends on what they contain.
