#!/usr/bin/env bash
#
# ZoomBlur one-command setup for macOS and Linux.
#
#   ./setup.sh              interactive: asks before anything that needs sudo
#                           or installs software system-wide
#   ./setup.sh --yes        assume yes to those prompts (CI / unattended)
#   ./setup.sh --no-model   skip the segmentation model download
#   ./setup.sh --no-backend skip the virtual-camera backend step
#
# Every step is idempotent: re-running it is safe and skips whatever is
# already done. Nothing here writes outside the project directory, the
# model cache, and (only if you say yes) the system camera backend.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODEL_URL="https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
MODEL_MIN_BYTES=100000
HAND_MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
HAND_MODEL_MIN_BYTES=1000000
FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
FACE_MODEL_MIN_BYTES=1000000
ASSUME_YES=0
DO_MODEL=1
DO_BACKEND=1

for arg in "$@"; do
  case "$arg" in
    -y|--yes)     ASSUME_YES=1 ;;
    --no-model)   DO_MODEL=0 ;;
    --no-backend) DO_BACKEND=0 ;;
    -h|--help)    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' \
                    "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "setup.sh: unknown option '$arg' (try --help)" >&2; exit 64 ;;
  esac
done

# ---------------------------------------------------------------- output ----

if [ -t 1 ]; then
  B=$'\033[1m'; DIM=$'\033[2m'; GRN=$'\033[32m'; YLW=$'\033[33m'; RED=$'\033[31m'; N=$'\033[0m'
else
  B=""; DIM=""; GRN=""; YLW=""; RED=""; N=""
fi

step() { printf '\n%s==> %s%s\n' "$B" "$1" "$N"; }
ok()   { printf '    %s+%s %s\n' "$GRN" "$N" "$1"; }
skip() { printf '    %s-%s %s\n' "$DIM" "$N" "$1"; }
warn() { printf '    %s!%s %s\n' "$YLW" "$N" "$1"; }
die()  { printf '\n%serror:%s %s\n' "$RED" "$N" "$1" >&2; exit 1; }

ask() {  # ask "question" -> 0 for yes
  [ "$ASSUME_YES" = "1" ] && return 0
  [ -t 0 ] || return 1                     # non-interactive and no --yes: no
  printf '    %s?%s %s [y/N] ' "$YLW" "$N" "$1"
  read -r reply </dev/tty || return 1
  case "$reply" in [yY]*) return 0 ;; *) return 1 ;; esac
}

OS="$(uname -s)"

# ------------------------------------------------------------- 1. python ----

step "Python"

PY=""
for candidate in python3.13 python3.12 python3.11 python3; do
  command -v "$candidate" >/dev/null 2>&1 || continue
  if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY="$candidate"; break
  fi
done

if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then
    die "ZoomBlur needs Python 3.11+, but $(python3 -V 2>&1) is what's on PATH.
       macOS: brew install python@3.13
       Linux: sudo apt install python3.13 python3.13-venv"
  fi
  die "No python3 found on PATH. Install Python 3.11 or newer and re-run this script."
fi
ok "$("$PY" -V) at $(command -v "$PY")"

# --------------------------------------------------------------- 2. venv ----

step "Virtual environment (.venv)"

if [ -x ".venv/bin/python" ]; then
  skip ".venv already exists"
else
  "$PY" -m venv .venv || die "could not create .venv.
       On Debian/Ubuntu you may need: sudo apt install python3-venv"
  ok "created .venv"
fi
VENV_PY=".venv/bin/python"

# ----------------------------------------------------------- 3. packages ----

step "Packages"

"$VENV_PY" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true

if "$VENV_PY" -m pip install --quiet -e ".[mediapipe]" 2>/dev/null; then
  ok "zoomblur + mediapipe installed"
  HAVE_MEDIAPIPE=1
else
  warn "mediapipe would not install on this platform/Python - falling back"
  "$VENV_PY" -m pip install --quiet -e "." \
    || die "pip install failed. Re-run with the output visible:
       $VENV_PY -m pip install -e \".[mediapipe]\""
  ok "zoomblur installed (without mediapipe)"
  warn "without mediapipe the blur follows a fixed oval, not you."
  warn "try the ONNX backend instead: $VENV_PY -m pip install -e \".[onnx]\""
  HAVE_MEDIAPIPE=0
fi

# -------------------------------------------------------------- 4. model ----

step "Segmentation model"

CACHE_DIR="${ZOOMBLUR_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/zoomblur}"
MODEL_PATH="$CACHE_DIR/selfie_segmenter.tflite"

if [ "$DO_MODEL" = "0" ]; then
  skip "skipped (--no-model)"
elif [ "$HAVE_MEDIAPIPE" = "0" ]; then
  skip "skipped (mediapipe is not installed)"
elif [ -f "$MODEL_PATH" ] && [ "$(wc -c <"$MODEL_PATH" | tr -d ' ')" -ge "$MODEL_MIN_BYTES" ]; then
  skip "already present at $MODEL_PATH"
else
  # mediapipe 1.x ships no model of its own, so this is what separates real
  # segmentation from the placeholder ellipse. It is the only network access
  # in this script, and the only one ZoomBlur ever needs - the app itself
  # never downloads anything.
  mkdir -p "$CACHE_DIR"
  TMP="$MODEL_PATH.partial"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 2 -o "$TMP" "$MODEL_URL" || rm -f "$TMP"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$TMP" "$MODEL_URL" || rm -f "$TMP"
  else
    warn "neither curl nor wget found; skipping the model download"
  fi
  if [ -f "$TMP" ] && [ "$(wc -c <"$TMP" | tr -d ' ')" -ge "$MODEL_MIN_BYTES" ]; then
    mv "$TMP" "$MODEL_PATH"
    ok "downloaded to $MODEL_PATH"
  else
    rm -f "$TMP"
    warn "download failed - ZoomBlur will run on the placeholder mask."
    warn "fetch it later with:  curl -L -o $MODEL_PATH \\"
    warn "                        $MODEL_URL"
  fi
fi

# --------------------------------------------------------- 5. hand model ----

step "Hand tracking model"

HAND_MODEL_PATH="$CACHE_DIR/hand_landmarker.task"

if [ "$DO_MODEL" = "0" ]; then
  skip "skipped (--no-model)"
elif [ "$HAVE_MEDIAPIPE" = "0" ]; then
  skip "skipped (mediapipe is not installed)"
elif [ -f "$HAND_MODEL_PATH" ] && [ "$(wc -c <"$HAND_MODEL_PATH" | tr -d ' ')" -ge "$HAND_MODEL_MIN_BYTES" ]; then
  skip "already present at $HAND_MODEL_PATH"
else
  # Same story as the selfie segmenter above: mediapipe 1.x ships no model of
  # its own, so this is what turns --track-hands from "no dots, ever" into
  # something that actually finds fingertips.
  mkdir -p "$CACHE_DIR"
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
    warn "download failed - --track-hands will show no dots at all."
    warn "fetch it later with:  curl -L -o $HAND_MODEL_PATH \\"
    warn "                        $HAND_MODEL_URL"
  fi
fi

# --------------------------------------------------------- 6. face model ----

step "Face mask model"

FACE_MODEL_PATH="$CACHE_DIR/face_landmarker.task"

if [ "$DO_MODEL" = "0" ]; then
  skip "skipped (--no-model)"
elif [ "$HAVE_MEDIAPIPE" = "0" ]; then
  skip "skipped (mediapipe is not installed)"
elif [ -f "$FACE_MODEL_PATH" ] && [ "$(wc -c <"$FACE_MODEL_PATH" | tr -d ' ')" -ge "$FACE_MODEL_MIN_BYTES" ]; then
  skip "already present at $FACE_MODEL_PATH"
else
  # Same story as the hand landmarker above: mediapipe 1.x ships no model of
  # its own, so this is what turns --face-mask from "no mask, ever" into a
  # mask that actually tracks your head.
  mkdir -p "$CACHE_DIR"
  TMP="$FACE_MODEL_PATH.partial"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 2 -o "$TMP" "$FACE_MODEL_URL" || rm -f "$TMP"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$TMP" "$FACE_MODEL_URL" || rm -f "$TMP"
  else
    warn "neither curl nor wget found; skipping the face model download"
  fi
  if [ -f "$TMP" ] && [ "$(wc -c <"$TMP" | tr -d ' ')" -ge "$FACE_MODEL_MIN_BYTES" ]; then
    mv "$TMP" "$FACE_MODEL_PATH"
    ok "downloaded to $FACE_MODEL_PATH"
  else
    rm -f "$TMP"
    warn "download failed - --face-mask will show no mask at all."
    warn "fetch it later with:  curl -L -o $FACE_MODEL_PATH \\"
    warn "                        $FACE_MODEL_URL"
  fi
fi

# ------------------------------------------------------------ 7. backend ----

step "Virtual camera backend"

if [ "$DO_BACKEND" = "0" ]; then
  skip "skipped (--no-backend)"
elif [ "$OS" = "Darwin" ]; then
  # Ask the app rather than re-implementing the probe in shell: macOS has two
  # mechanisms (modern CoreMediaIO camera extension, legacy DAL plug-in) and a
  # duplicated check here would drift out of sync with zoomblur/vcam.py.
  if "$VENV_PY" -c 'import sys
from zoomblur.vcam import backend_status
sys.exit(0 if backend_status()["available"] else 1)' 2>/dev/null; then
    ok "virtual camera backend is active"
  elif [ -d "/Applications/OBS.app" ]; then
    warn "OBS is installed but its virtual camera is not active yet:"
    "$VENV_PY" -c 'from zoomblur.vcam import backend_status
print("      " + backend_status()["message"])' 2>/dev/null || true
    if ask "Open OBS now?"; then
      # --startvirtualcam saves the user finding the button (OBS 28+; older
      # builds ignore the flag and just open normally, which is the old path).
      open -a OBS --args --startvirtualcam \
        && ok "OBS launched with its virtual camera starting - approve the extension when macOS asks"
    fi
  else
    warn "No virtual camera backend. macOS gets one from OBS Studio."
    if command -v brew >/dev/null 2>&1 && ask "Install OBS with Homebrew now?"; then
      if brew install --cask obs; then
        ok "OBS installed"
        # One approval is unavoidable: macOS gates the camera extension behind
        # a dialog. After that the device persists and OBS can be quit.
        if ask "Start its virtual camera now?"; then
          open -a OBS --args --startvirtualcam \
            && ok "approve the extension when macOS asks, then you can quit OBS"
        else
          warn "open OBS once and click 'Start Virtual Camera' before running zoomblur"
        fi
      fi
    else
      warn "Download it from https://obsproject.com/download, open it once,"
      warn "and click 'Start Virtual Camera'."
    fi
  fi
elif [ "$OS" = "Linux" ]; then
  if lsmod 2>/dev/null | grep -q '^v4l2loopback'; then
    ok "v4l2loopback is loaded"
  elif ask "Load the v4l2loopback module now? (needs sudo)"; then
    if sudo modprobe v4l2loopback devices=1 card_label="ZoomBlur" exclusive_caps=1 2>/dev/null; then
      ok "v4l2loopback loaded"
      warn "this does not survive a reboot - see the README to make it permanent"
    else
      warn "modprobe failed. Install the module first:"
      warn "  sudo apt install v4l2loopback-dkms   (or your distro's equivalent)"
    fi
  else
    warn "ZoomBlur needs v4l2loopback to publish a camera device:"
    warn "  sudo apt install v4l2loopback-dkms"
    warn "  sudo modprobe v4l2loopback devices=1 card_label=\"ZoomBlur\" exclusive_caps=1"
  fi
else
  warn "Unrecognised OS '$OS' - see the README for backend instructions."
fi

# ----------------------------------------------------------- 8. preflight ----

step "Preflight"
set +e
"$VENV_PY" -m zoomblur --check
CHECK_STATUS=$?
set -e

printf '\n%sReady.%s Start it with:\n\n' "$B" "$N"
printf '    %ssource .venv/bin/activate%s\n' "$B" "$N"
printf '    %szoomblur%s                 %s# background blur%s\n' "$B" "$N" "$DIM" "$N"
printf '    %szoomblur --batman-mode%s    %s# cowl on your face, Gotham behind you%s\n\n' "$B" "$N" "$DIM" "$N"
printf 'Then pick the virtual camera in Zoom (Settings > Video), Meet, or Teams.\n'
printf '%sStart ZoomBlur before your meeting app%s - they only scan for cameras at launch.\n' "$B" "$N"

if [ "$OS" = "Darwin" ]; then
  printf '\nFirst run will ask for camera permission. macOS grants it to your\n'
  printf 'terminal app, not to Python - if you never see the prompt, enable it in\n'
  printf 'System Settings > Privacy & Security > Camera.\n'
fi

exit "$CHECK_STATUS"
