# ZoomBlur one-command setup for Windows.
#
#   .\setup.ps1              interactive
#   .\setup.ps1 -Yes         assume yes to prompts
#   .\setup.ps1 -NoModel     skip the segmentation model download
#   .\setup.ps1 -NoBackend   skip the virtual-camera backend step
#
# If PowerShell refuses to run this, allow scripts for this session only:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#
# Every step is idempotent: re-running is safe and skips what is already done.

[CmdletBinding()]
param(
    [switch]$Yes,
    [switch]$NoModel,
    [switch]$NoBackend
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

$ModelUrl = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite'
$ModelMinBytes = 100000
$HandModelUrl = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
$HandModelMinBytes = 1000000
$FaceModelUrl = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'
$FaceModelMinBytes = 1000000

function Write-Step($m) { Write-Host "`n==> $m" -ForegroundColor White }
function Write-Ok($m)   { Write-Host "    + $m" -ForegroundColor Green }
function Write-Skip($m) { Write-Host "    - $m" -ForegroundColor DarkGray }
function Write-Warn($m) { Write-Host "    ! $m" -ForegroundColor Yellow }
function Stop-Setup($m) { Write-Host "`nerror: $m" -ForegroundColor Red; exit 1 }

function Confirm-Step($question) {
    if ($Yes) { return $true }
    $reply = Read-Host "    ? $question [y/N]"
    return $reply -match '^[yY]'
}

# ---------------------------------------------------------------- python ----

Write-Step 'Python'

# $pyArgs is always defined (empty for a direct interpreter, '-3' for the py
# launcher) because it is splatted unconditionally below. Note: do NOT name it
# $args - that is a PowerShell automatic variable and assigning it here shadows
# the script's own arguments.
$py = $null
$pyArgs = @()
foreach ($candidate in @('python3.13', 'python3.12', 'python3.11', 'python', 'py')) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    $probeArgs = if ($candidate -eq 'py') { @('-3') } else { @() }
    $LASTEXITCODE = 0
    & $cmd.Source @probeArgs '-c' 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>$null
    if ($LASTEXITCODE -eq 0) {
        $py = $cmd.Source
        $pyArgs = $probeArgs
        break
    }
}
if (-not $py) {
    Stop-Setup "ZoomBlur needs Python 3.11+. Install it from https://python.org/downloads or run: winget install Python.Python.3.13"
}
Write-Ok "$(& $py @pyArgs -V 2>&1) at $py"

# ------------------------------------------------------------------ venv ----

Write-Step 'Virtual environment (.venv)'

$VenvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path $VenvPy) {
    Write-Skip '.venv already exists'
} else {
    & $py @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Setup 'could not create .venv' }
    Write-Ok 'created .venv'
}

# -------------------------------------------------------------- packages ----

Write-Step 'Packages'

& $VenvPy -m pip install --quiet --upgrade pip 2>$null | Out-Null

$haveMediapipe = $true
& $VenvPy -m pip install --quiet -e '.[mediapipe]' 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Warn 'mediapipe would not install on this platform/Python - falling back'
    & $VenvPy -m pip install --quiet -e '.'
    if ($LASTEXITCODE -ne 0) {
        Stop-Setup "pip install failed. Re-run with output visible:`n       .venv\Scripts\python.exe -m pip install -e `".[mediapipe]`""
    }
    Write-Ok 'zoomblur installed (without mediapipe)'
    Write-Warn 'without mediapipe the blur follows a fixed oval, not you.'
    $haveMediapipe = $false
} else {
    Write-Ok 'zoomblur + mediapipe installed'
}

# ----------------------------------------------------------------- model ----

Write-Step 'Segmentation model'

$CacheDir = if ($env:ZOOMBLUR_CACHE_DIR) { $env:ZOOMBLUR_CACHE_DIR }
            elseif ($env:XDG_CACHE_HOME) { Join-Path $env:XDG_CACHE_HOME 'zoomblur' }
            else { Join-Path $env:LOCALAPPDATA 'zoomblur\cache' }
$ModelPath = Join-Path $CacheDir 'selfie_segmenter.tflite'

if ($NoModel) {
    Write-Skip 'skipped (-NoModel)'
} elseif (-not $haveMediapipe) {
    Write-Skip 'skipped (mediapipe is not installed)'
} elseif ((Test-Path $ModelPath) -and (Get-Item $ModelPath).Length -ge $ModelMinBytes) {
    Write-Skip "already present at $ModelPath"
} else {
    # mediapipe 1.x ships no model of its own, so this is what separates real
    # segmentation from the placeholder ellipse. It is the only network access
    # in this script - the app itself never downloads anything.
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    try {
        Invoke-WebRequest -Uri $ModelUrl -OutFile $ModelPath -UseBasicParsing
        Write-Ok "downloaded to $ModelPath"
    } catch {
        Write-Warn 'download failed - ZoomBlur will run on the placeholder mask.'
        Write-Warn "fetch it later from $ModelUrl"
    }
}

# ------------------------------------------------------------ hand model ----

Write-Step 'Hand tracking model'

$HandModelPath = Join-Path $CacheDir 'hand_landmarker.task'

if ($NoModel) {
    Write-Skip 'skipped (-NoModel)'
} elseif (-not $haveMediapipe) {
    Write-Skip 'skipped (mediapipe is not installed)'
} elseif ((Test-Path $HandModelPath) -and (Get-Item $HandModelPath).Length -ge $HandModelMinBytes) {
    Write-Skip "already present at $HandModelPath"
} else {
    # Same story as the selfie segmenter above: mediapipe 1.x ships no model of
    # its own, so this is what turns --track-hands from "no dots, ever" into
    # something that actually finds fingertips.
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    try {
        Invoke-WebRequest -Uri $HandModelUrl -OutFile $HandModelPath -UseBasicParsing
        Write-Ok "downloaded to $HandModelPath"
    } catch {
        Write-Warn 'download failed - --track-hands will show no dots at all.'
        Write-Warn "fetch it later from $HandModelUrl"
    }
}

# ------------------------------------------------------------ face model ----

Write-Step 'Face mask model'

$FaceModelPath = Join-Path $CacheDir 'face_landmarker.task'

if ($NoModel) {
    Write-Skip 'skipped (-NoModel)'
} elseif (-not $haveMediapipe) {
    Write-Skip 'skipped (mediapipe is not installed)'
} elseif ((Test-Path $FaceModelPath) -and (Get-Item $FaceModelPath).Length -ge $FaceModelMinBytes) {
    Write-Skip "already present at $FaceModelPath"
} else {
    # Same story as the hand landmarker above: mediapipe 1.x ships no model of
    # its own, so this is what turns --face-mask from "no mask, ever" into a
    # mask that actually tracks your head.
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    try {
        Invoke-WebRequest -Uri $FaceModelUrl -OutFile $FaceModelPath -UseBasicParsing
        Write-Ok "downloaded to $FaceModelPath"
    } catch {
        Write-Warn 'download failed - --face-mask will show no mask at all.'
        Write-Warn "fetch it later from $FaceModelUrl"
    }
}

# --------------------------------------------------------------- backend ----

Write-Step 'Virtual camera backend'

if ($NoBackend) {
    Write-Skip 'skipped (-NoBackend)'
} else {
    $obs = Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall' -ErrorAction SilentlyContinue |
           ForEach-Object { $_.GetValue('DisplayName') } | Where-Object { $_ -like 'OBS Studio*' }
    if ($obs) {
        Write-Ok 'OBS Studio is installed'
        Write-Warn "If Zoom can't see the camera, open OBS once and click 'Start Virtual Camera' so it registers its DirectShow filter."
    } else {
        Write-Warn 'No virtual camera backend. Windows gets one from OBS Studio.'
        if ((Get-Command winget -ErrorAction SilentlyContinue) -and (Confirm-Step 'Install OBS Studio with winget now?')) {
            winget install --id OBSProject.OBSStudio -e --accept-package-agreements --accept-source-agreements
            Write-Ok "OBS installed - open it once and click 'Start Virtual Camera'"
        } else {
            Write-Warn "Download it from https://obsproject.com/download, open it once, and click 'Start Virtual Camera'."
        }
    }
}

# ------------------------------------------------------------- preflight ----

Write-Step 'Preflight'
& $VenvPy -m zoomblur --check
$checkStatus = $LASTEXITCODE

Write-Host "`nReady. Start it with:`n" -ForegroundColor White
Write-Host '    .venv\Scripts\Activate.ps1' -ForegroundColor White
Write-Host '    zoomblur                 # background blur' -ForegroundColor White
Write-Host "    zoomblur --batman-mode   # cowl on your face, Gotham behind you`n" -ForegroundColor White
Write-Host 'Then pick "OBS Virtual Camera" in Zoom (Settings > Video), Meet, or Teams.'
Write-Host 'Start ZoomBlur before your meeting app - they only scan for cameras at launch.' -ForegroundColor White

exit $checkStatus
