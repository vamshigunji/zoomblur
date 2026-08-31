"""Command line entry point for ZoomBlur.

This module is the only place (besides :mod:`zoomblur.ui`) that is allowed to
write to stdout/stderr.  It owns the whole user-facing contract:

* parse flags (:func:`build_parser`),
* load the persisted :class:`~zoomblur.config.Settings` and layer the flags on
  top of them,
* short-circuit for the informational sub-commands ``--list-cameras`` and
  ``--check``,
* build a :class:`~zoomblur.pipeline.Pipeline`, optionally attach a
  :class:`~zoomblur.ui.PreviewWindow` as the per-frame callback, run it, and
  persist the effective settings on a clean exit,
* or run ``--benchmark N`` and print a per-stage latency table.

Expected failures (no camera, no virtual-camera backend) never produce a
traceback: they print an actionable message to stderr and map onto a dedicated
exit code.

Exit codes
----------
=====  ==============================================================
0      success, or the user pressed ``q``/``Ctrl-C``
1      unexpected/unclassified error
2      camera problem (:class:`~zoomblur.capture.CameraError`)
3      virtual-camera problem (:class:`~zoomblur.vcam.VirtualCameraError`)
=====  ==============================================================

Heavy dependencies (``cv2`` and friends) are imported lazily inside the command
handlers so that ``zoomblur --help`` stays instantaneous and works even when the
optional pieces of the stack are missing.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Iterator
import dataclasses
import logging
import pathlib
import sys
from typing import TYPE_CHECKING, Any, Callable, Final, Sequence

from zoomblur import __version__
from zoomblur.config import (
    SEGMENTATION_BACKENDS,
    Settings,
    config_path,
    load_settings,
    save_settings,
)

if TYPE_CHECKING:  # pragma: no cover - type checking only
    import numpy as np

    from zoomblur.pipeline import Pipeline, StageTimings

logger = logging.getLogger(__name__)

__all__ = ["build_parser", "main", "PROG", "TARGET_FRAME_MS"]

#: Program name used in help output and error messages.
PROG: Final[str] = "zoomblur"

#: Per-frame latency budget the benchmark verdict is measured against (ms).
#: 33 ms is one frame at 30 fps, the default capture rate.
TARGET_FRAME_MS: Final[float] = 33.0

_EXIT_OK: Final[int] = 0
_EXIT_ERROR: Final[int] = 1
_EXIT_CAMERA: Final[int] = 2
_EXIT_VCAM: Final[int] = 3

_STAGES: Final[tuple[str, ...]] = ("capture", "segment", "track", "face", "blur", "send", "total")


# --------------------------------------------------------------------------- #
# small output helpers
# --------------------------------------------------------------------------- #
def _out(message: str = "") -> None:
    """Print a line to stdout."""
    print(message, file=sys.stdout, flush=True)


def _err(message: str) -> None:
    """Print a line to stderr."""
    print(message, file=sys.stderr, flush=True)


def _fail(message: str) -> None:
    """Print an actionable, prefixed failure message to stderr."""
    for index, line in enumerate(str(message).splitlines() or [""]):
        _err(f"{PROG}: error: {line}" if index == 0 else f"  {line}")


def _configure_logging(verbosity: int) -> None:
    """Map ``-v`` occurrences onto a root logging level."""
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger().setLevel(level)


# --------------------------------------------------------------------------- #
# argument parsing
# --------------------------------------------------------------------------- #
def _ranged_int(low: int, high: int) -> Callable[[str], int]:
    """Build an argparse ``type`` callable enforcing ``low <= value <= high``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low or value > high:
            raise argparse.ArgumentTypeError(f"{value} is outside {low}..{high}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    """Return the fully configured argument parser for the ``zoomblur`` command."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Blur your webcam background and publish the result as a virtual "
            "camera that Zoom, Meet, Teams or OBS can pick up."
        ),
        epilog=(
            "Flags override the saved configuration; the effective settings are "
            "written back on a clean exit. Preview keys: q/ESC quit, b toggle "
            "blur, +/- adjust blur, t toggle fingertip tracking, f toggle the "
            "face mask, s save, h toggle the HUD."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    modes = parser.add_argument_group("modes")
    modes.add_argument(
        "--list-cameras",
        action="store_true",
        help="list the capture devices this machine exposes, then exit",
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="report virtual-camera and segmentation backend status, then exit",
    )
    modes.add_argument(
        "--benchmark",
        type=_ranged_int(1, 100_000),
        default=None,
        metavar="N",
        help="process N frames, print a per-stage latency profile, then exit",
    )

    camera = parser.add_argument_group("capture")
    camera.add_argument(
        "--camera",
        type=_ranged_int(0, 1_000_000),
        default=None,
        metavar="N",
        help="camera index to open",
    )
    camera.add_argument(
        "--width", type=_ranged_int(160, 3840), default=None, help="requested capture width"
    )
    camera.add_argument(
        "--height", type=_ranged_int(160, 3840), default=None, help="requested capture height"
    )
    camera.add_argument(
        "--fps", type=_ranged_int(1, 60), default=None, help="requested capture frame rate"
    )

    effect = parser.add_argument_group("effect")
    effect.add_argument(
        "--blur",
        type=_ranged_int(0, 100),
        default=None,
        metavar="0-100",
        help="background blur strength",
    )
    effect.add_argument(
        "--no-blur",
        action="store_true",
        help="start with the blur disabled (pass-through video)",
    )
    effect.add_argument(
        "--backend",
        choices=list(SEGMENTATION_BACKENDS),
        default=None,
        help="segmentation backend to use",
    )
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
    effect.add_argument(
        "--face-mask",
        dest="face_mask",
        default=None,
        action=argparse.BooleanOptionalAction,
        help=(
            "warp a mask onto your tracked face in the preview window "
            "(default: off). Preview-only - never sent to the virtual camera. "
            "Persisted like every other setting, so --no-face-mask is how you "
            "turn it back off"
        ),
    )
    effect.add_argument(
        "--face-mask-image",
        dest="face_mask_image",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "PNG (with alpha) to use as the face mask instead of the built-in "
            "placeholder"
        ),
    )
    effect.add_argument(
        "--portal-scene",
        dest="portal_scene",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "image to show behind you, replacing your real background. With "
            "--track-hands it appears only inside the window your hands frame; "
            "without it, across the whole picture"
        ),
    )
    for _name, _blurb in _PRESET_BLURB.items():
        effect.add_argument(
            f"--{_name}-mode",
            dest=f"{_name}_mode",
            action="store_true",
            help=(
                f"the whole thing at once: {_blurb}, sent to the virtual camera. "
                f"Any flag you also give explicitly still wins. Add --track-hands "
                f"to shrink it into a portal your fingers frame"
            ),
        )
    effect.add_argument(
        "--augment-output",
        dest="augment_output",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "send the portal, mask and fingertips to the virtual camera too, "
            "so Zoom/Meet/Teams see them. Off by default: the preview shows "
            "the effects, the meeting sees only the blur"
        ),
    )
    effect.add_argument(
        "--face-mask-3d",
        dest="face_mask_3d",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "warp the mask onto the tracked face mesh instead of a flat plane: "
            "it bends over the nose and cheeks and foreshortens when you turn. "
            "Costs several times more per frame"
        ),
    )
    effect.add_argument(
        "--face-mask-debug",
        dest="face_mask_debug",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "mark the six landmarks the head pose is solved from, so you can "
            "see whether the mask's eye holes sit on your eyes"
        ),
    )
    effect.add_argument(
        "--face-mask-scale",
        dest="face_mask_scale",
        type=float,
        default=None,
        metavar="N",
        help=(
            "fine-tune the fit (default 1.0). The mask is auto-sized so its "
            "own eye holes land on your eyes, so 1.0 is the measured fit and "
            "this only nudges it bigger or smaller"
        ),
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--preview",
        dest="preview",
        default=None,
        action=argparse.BooleanOptionalAction,
        help=(
            "show the local preview window (default: on). --no-preview is "
            "persisted like every other setting, so --preview is how you turn it "
            "back on - without it, one --no-preview run left you with no window "
            "and no key to undo it"
        ),
    )
    output.add_argument(
        "--dry-run",
        action="store_true",
        help="run the pipeline but discard frames instead of publishing them",
    )
    parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help=(
            "stamp pid, frame counter, blur state and clock into the frames sent "
            "to the virtual camera, so you can see in the conferencing app which "
            "process and settings are actually live"
        ),
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help=(
            "permit a second instance. Two copies both write to the virtual "
            "camera and the last write wins, so the output stops following your "
            "controls; only use this if you know why you want it"
        ),
    )

    misc = parser.add_argument_group("misc")
    misc.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help=f"config file to read and write (default: {config_path()})",
    )
    misc.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase log verbosity (-v info, -vv debug)",
    )
    return parser


def _resolve_config_path(raw: str | None) -> pathlib.Path | None:
    """Turn the ``--config`` value into a path, or ``None`` for the default."""
    if raw is None:
        return None
    return pathlib.Path(raw).expanduser()


#: Bundled looks.  Applied *before* any explicit flag, so
#: ``--batman-mode --no-augment-output`` still means what it says: a preset is
#: a set of defaults, never the last word.
#:
#: Each entry gets a ``--<name>-mode`` flag automatically, so a new look is one
#: entry here plus its artwork.
_ASSETS: Final[pathlib.Path] = pathlib.Path(__file__).with_name("data")


def _look(folder: str, mask: str, scene: str, *, scale: float = 1.0) -> dict[str, Any]:
    """One bundled look: mask on your face, scene behind you, sent to the call."""
    return {
        # Explicitly off: a saved config with hand tracking on would otherwise
        # leave the whole preset invisible until both hands are raised, which
        # looks exactly like the feature being broken.  --<name>-mode
        # --track-hands is how you ask for the finger-framed portal.
        "hand_tracking": False,
        "face_mask": True,
        "face_mask_3d": True,
        "face_mask_path": str(_ASSETS / folder / mask),
        "face_mask_scale": scale,
        "portal_scene": str(_ASSETS / folder / scene),
        "augment_output": True,
        "blur_enabled": False,
    }


_PRESETS: dict[str, dict[str, Any]] = {
    "batman": _look("batman", "cowl.png", "gotham.jpg"),
    "jerry": _look("jerry", "mask.png", "house.jpg"),
}

_PRESET_BLURB: dict[str, str] = {
    "batman": "the Batman cowl warped onto your face in 3D, Gotham behind you",
    "jerry": "Jerry's whole head over yours in 3D, a mouse-height house behind you",
}


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Layer explicitly supplied CLI flags on top of the persisted settings."""
    overrides: dict[str, Any] = {}
    for _name, _preset in _PRESETS.items():
        if getattr(args, f"{_name}_mode", False):
            overrides.update(_preset)
    if args.camera is not None:
        overrides["camera_index"] = args.camera
    if args.width is not None:
        overrides["width"] = args.width
    if args.height is not None:
        overrides["height"] = args.height
    if args.fps is not None:
        overrides["fps"] = args.fps
    if args.blur is not None:
        overrides["blur_strength"] = args.blur
    if args.no_blur:
        overrides["blur_enabled"] = False
    if args.backend is not None:
        overrides["segmentation_backend"] = args.backend
    if args.preview is not None:
        overrides["show_preview"] = args.preview
    if args.track_hands is not None:
        overrides["hand_tracking"] = args.track_hands
    if args.max_hands is not None:
        overrides["max_hands"] = args.max_hands
    if args.face_mask is not None:
        overrides["face_mask"] = args.face_mask
    if args.face_mask_image is not None:
        overrides["face_mask_path"] = args.face_mask_image
    if args.portal_scene is not None:
        overrides["portal_scene"] = args.portal_scene
    if args.face_mask_scale is not None:
        overrides["face_mask_scale"] = args.face_mask_scale
    if args.face_mask_debug is not None:
        overrides["face_mask_debug"] = args.face_mask_debug
    if args.face_mask_3d is not None:
        overrides["face_mask_3d"] = args.face_mask_3d
    if args.augment_output is not None:
        overrides["augment_output"] = args.augment_output
    if overrides:
        logger.debug("CLI overrides: %s", overrides)
    return dataclasses.replace(settings, **overrides).clamped()


def _persist(settings: Settings, path: pathlib.Path | None) -> None:
    """Save settings, downgrading any I/O failure to a warning."""
    try:
        save_settings(settings, path)
    except OSError as exc:
        _err(f"{PROG}: warning: could not save settings ({exc})")
    else:
        logger.info("Saved settings to %s", path or config_path())


# --------------------------------------------------------------------------- #
# --list-cameras
# --------------------------------------------------------------------------- #
def _cmd_list_cameras() -> int:
    """Print the detected capture devices."""
    from zoomblur.capture import list_cameras

    cameras = list_cameras()
    if not cameras:
        _out("No cameras detected.")
        _out("")
        _out("Hints:")
        _out("  * close any app that already holds the camera (Zoom, FaceTime, OBS)")
        _out("  * on macOS grant camera access to your terminal in")
        _out("    System Settings > Privacy & Security > Camera")
        return _EXIT_OK

    _out(f"{'INDEX':>5}  {'BACKEND':<12}  NAME")
    _out(f"{'-' * 5}  {'-' * 12}  {'-' * 32}")
    for cam in cameras:
        _out(f"{cam.index:>5}  {cam.backend:<12}  {cam.name}")
    _out("")
    _out(f"Select one with: {PROG} --camera <INDEX>")
    return _EXIT_OK


# --------------------------------------------------------------------------- #
# --check
# --------------------------------------------------------------------------- #
def _segmentation_hint(backends: Sequence[str]) -> list[str]:
    """Explain a segmentation-backend list that offers nothing but ``none``.

    ``--check`` exists to save someone a confused debugging session, so when the
    only backend left is the null segmenter it has to say what that costs (the
    blur tracks a fixed ellipse, not a person) and what to do about it.  The
    remedy differs: mediapipe present but modelless needs a ``.tflite``, whereas
    mediapipe absent needs an install.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    if any(name != "none" for name in backends):
        return []

    from zoomblur.segmentation import ENV_MEDIAPIPE_MODEL, cache_dir  # noqa: PLC0415

    try:
        installed = importlib.util.find_spec("mediapipe") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        installed = False

    lines = [
        "note        : only the null segmenter is available, so the blur will",
        "              follow a fixed centred ellipse rather than you.",
    ]
    if installed:
        lines += [
            "fix         : mediapipe is installed but has no model. Drop a selfie",
            f"              segmentation .tflite into {cache_dir()}",
            f"              (or point {ENV_MEDIAPIPE_MODEL} at one).",
        ]
    else:
        lines += [
            "fix         : install a real backend with:",
            f'                pip install "{PROG}[mediapipe]"',
        ]
    return lines


def _hand_hint(installed: bool, model: "pathlib.Path | None", safe: bool) -> list[str]:
    """Explain a hand-backend list that offers nothing but ``none``.

    Mirrors :func:`_segmentation_hint`, but hand tracking has a third cause
    ``_segmentation_hint`` doesn't: mediapipe importable, model cached, and
    still unusable because the safety probe found this build's hand graph
    aborts the process (see :func:`zoomblur.hands.mediapipe_hands_is_safe`).
    That case must say so plainly rather than repeat the install/model fix
    the user has already done — telling someone to reinstall what they have
    is exactly the confused debugging session ``--check`` exists to prevent.
    """
    note = [
        "note        : fingertip tracking is unavailable, so --track-hands",
        "              will show no dots at all (it never fakes any).",
    ]
    if not installed:
        return note + [
            "fix         : install mediapipe with:",
            f'                pip install "{PROG}[mediapipe]"',
        ]
    if model is None:
        from zoomblur.hands import ENV_HAND_MODEL  # noqa: PLC0415
        from zoomblur.segmentation import cache_dir  # noqa: PLC0415

        return note + [
            "fix         : mediapipe is installed but has no model. Drop",
            f"              hand_landmarker.task into {cache_dir()}",
            f"              (or point {ENV_HAND_MODEL} at one).",
        ]
    if not safe:
        # Two very different causes reach here: the probe crashed (this build
        # really is broken) or it timed out (the machine was busy). Only the
        # first is hopeless, so do not tell someone mid-setup that there is no
        # fix when re-running is the fix.
        return note + [
            "fix         : re-run `zoomblur --check` first -- the probe is",
            "              re-run each time, and a busy machine can time it out.",
            "              If it keeps saying this: mediapipe is installed and",
            "              the model is cached, but this build's hand",
            "              tracker aborts this Python process (the safety probe",
            "              caught it before it could take the camera down).",
            "              Reinstalling will not help; a different",
            "              mediapipe/platform build might.",
        ]
    return []


def _face_hint(installed: bool, model: "pathlib.Path | None", safe: bool) -> list[str]:
    """Explain a face-backend list that offers nothing but ``none``.

    Mirrors :func:`_hand_hint` exactly -- same three causes (not installed, no
    model, probe says this build's face graph aborts) -- because
    :func:`zoomblur.faces.face_tracking_is_safe` is the same out-of-process
    crash probe pattern, just for the face landmarker instead of the hand one.
    """
    note = [
        "note        : the face mask is unavailable, so --face-mask will show",
        "              no mask at all (it never fakes one).",
    ]
    if not installed:
        return note + [
            "fix         : install mediapipe with:",
            f'                pip install "{PROG}[mediapipe]"',
        ]
    if model is None:
        from zoomblur.faces import ENV_FACE_MODEL  # noqa: PLC0415
        from zoomblur.segmentation import cache_dir  # noqa: PLC0415

        return note + [
            "fix         : mediapipe is installed but has no model. Drop",
            f"              face_landmarker.task into {cache_dir()}",
            f"              (or point {ENV_FACE_MODEL} at one).",
        ]
    if not safe:
        # Two very different causes reach here: the probe crashed (this build
        # really is broken) or it timed out (the machine was busy). Only the
        # first is hopeless, so do not tell someone mid-setup that there is no
        # fix when re-running is the fix.
        return note + [
            "fix         : re-run `zoomblur --check` first -- the probe is",
            "              re-run each time, and a busy machine can time it out.",
            "              If it keeps saying this: mediapipe is installed and",
            "              the model is cached, but this build's face",
            "              tracker aborts this Python process (the safety probe",
            "              caught it before it could take the camera down).",
            "              Reinstalling will not help; a different",
            "              mediapipe/platform build might.",
        ]
    return []


def _report_tracker_backend(
    label: str,
    available_fn: Callable[..., Sequence[str]],
    find_model_fn: Callable[[], "pathlib.Path | None"],
    is_safe_fn: Callable[["pathlib.Path"], bool],
    hint_fn: Callable[[bool, "pathlib.Path | None", bool], list[str]],
) -> None:
    """Print one ``--check`` section: backend list, then why if it's empty.

    Shared by the "hand tracking" and "face mask" sections, which were a
    mechanical copy of each other -- same probe-then-drill-down shape, only
    the imported names differed.

    ``available_fn`` is always called with ``deep=True``: the cheap default
    only checks that mediapipe is importable and a model file is on disk,
    which is not enough here. On some builds MediaPipe's native graph
    LOG(FATAL)-aborts the whole process the moment it runs -- uncatchable
    from Python -- so this runs the cached out-of-process probe instead.
    ``--check`` exists to prevent a confused debugging session, and
    advertising a backend that would kill the app is the worst thing it
    could report.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    _out(label)
    try:
        backends = list(available_fn(deep=True))
    except Exception as exc:  # noqa: BLE001 - diagnosing this IS the job here
        logger.debug("%s available_*_backends() failed", label, exc_info=True)
        _out(f"  backends    : unknown ({type(exc).__name__}: {exc})")
    else:
        _out(f"  backends    : {', '.join(backends)}")
        if "mediapipe" not in backends:
            try:
                installed = importlib.util.find_spec("mediapipe") is not None
            except (ImportError, ValueError):  # pragma: no cover - broken/namespace package
                installed = False
            model = find_model_fn() if installed else None
            safe = is_safe_fn(model) if installed and model is not None else False
            for line in hint_fn(installed, model, safe):
                _out(f"  {line}")
    _out("")


def _report_bundled_assets() -> None:
    """Check the files that ship with the package are actually there.

    They are loaded at import time (the face mesh) or at first draw (the
    preset's artwork), so a packaging mistake shows up as an ImportError or a
    silently blank effect rather than anything that names the missing file.
    Cheap to check, and this is the command people run when something is off.
    """
    _out("")
    _out("bundled assets")
    missing = 0
    wanted = [("face mesh", pathlib.Path(__file__).parent / "data" / "canonical_face.npz")]
    for name, preset in _PRESETS.items():
        wanted.append((f"{name} mask", pathlib.Path(preset["face_mask_path"])))
        wanted.append((f"{name} scene", pathlib.Path(preset["portal_scene"])))
    for label, path in wanted:
        if path.is_file():
            _out(f"  {label:12}: ok ({path.stat().st_size // 1024} KB)")
        else:
            missing += 1
            _out(f"  {label:12}: MISSING at {path}")
    if missing:
        _out("  reinstall to restore them:  pip install -e .")


def _cmd_check() -> int:
    """Print virtual-camera and segmentation backend diagnostics."""
    # Inside the try: these modules import cv2/numpy at module scope, so an
    # ABI-mismatched install fails HERE, not when the functions are called.
    # This command exists to diagnose exactly that, so it must survive it.
    try:
        from zoomblur.segmentation import available_backends
        from zoomblur.vcam import backend_status, install_hint
    except Exception as exc:  # noqa: BLE001 - reporting is the whole job
        _out(f"{PROG} {__version__}")
        _out("")
        _fail(f"the installation is broken: {type(exc).__name__}: {exc}")
        _err("")
        _err("Reinstall the native dependencies with:")
        _err("  pip install --force-reinstall opencv-python numpy")
        return _EXIT_ERROR

    status = backend_status()
    available = bool(status.get("available"))

    _out(f"{PROG} {__version__}")
    _out(f"python        : {sys.version.split()[0]} on {sys.platform}")
    _out(f"config        : {config_path()}")
    _out("")
    _out("virtual camera")
    _out(f"  available   : {'yes' if available else 'no'}")
    _out(f"  backend     : {status.get('backend') or '-'}")
    message = str(status.get("message") or "").strip()
    if message:
        _out(f"  message     : {message}")
    install_url = str(status.get("install_url") or "").strip()
    if install_url:
        _out(f"  install url : {install_url}")
    _out("")

    _out("segmentation")
    try:
        backends = list(available_backends())
    except Exception as exc:  # noqa: BLE001 - diagnosing this IS the job here
        # zoomblur.segmentation imports cv2 at module scope.  A broken or
        # ABI-mismatched opencv-python is exactly the install --check exists to
        # explain, so report it as a finding instead of failing the command.
        logger.debug("available_backends() failed", exc_info=True)
        _out(f"  backends    : unknown ({type(exc).__name__}: {exc})")
        _out("  fix         : the core dependency stack is broken. Reinstall it with:")
        _out("                  pip install --force-reinstall opencv-python numpy")
    else:
        _out(f"  backends    : {', '.join(backends) if backends else 'none'}")
        for line in _segmentation_hint(backends):
            _out(f"  {line}")
    _out("")

    from zoomblur.faces import (  # noqa: PLC0415 - deferred like the rest of this command
        available_face_backends,
        face_tracking_is_safe,
        find_face_model,
    )
    from zoomblur.hands import (  # noqa: PLC0415
        available_hand_backends,
        find_hand_model,
        mediapipe_hands_is_safe,
    )

    _report_tracker_backend(
        "hand tracking", available_hand_backends, find_hand_model, mediapipe_hands_is_safe,
        _hand_hint,
    )
    _report_tracker_backend(
        "face mask", available_face_backends, find_face_model, face_tracking_is_safe, _face_hint,
    )

    _report_bundled_assets()

    if available:
        _out("Ready. Start streaming with:")
        _out(f"  {PROG}")
        _out(f"  {PROG} --batman-mode  # cowl + Gotham, sent to the call")
        _out(f"  {PROG} --jerry-mode   # Jerry + house, sent to the call")
    else:
        _out("The virtual camera sink is not usable yet:")
        for line in install_hint().splitlines():
            _out(f"  {line}")
        _out("")
        _out("You can still test the pipeline without a sink:")
        _out(f"  {PROG} --dry-run")
    return _EXIT_OK


# --------------------------------------------------------------------------- #
# benchmark reporting
# --------------------------------------------------------------------------- #
def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile of an already-sorted, non-empty sequence."""
    count = len(sorted_values)
    if count == 1:
        return float(sorted_values[0])
    rank = int(round(fraction * (count - 1)))
    return float(sorted_values[min(max(rank, 0), count - 1)])


def _print_profile(samples: list[dict[str, float]], settings: Settings, sink_label: str) -> None:
    """Render the ``--benchmark`` latency table plus a pass/fail verdict."""
    if not samples:
        _out("No frames were processed; nothing to report.")
        return

    _out("")
    _out(f"Benchmark: {len(samples)} frames  {settings.width}x{settings.height}"
         f" @ {settings.fps} fps target  sink={sink_label}")
    _out("")
    _out(f"{'stage':<10}{'mean':>10}{'p50':>10}{'p95':>10}{'max':>10}   (ms)")
    _out("-" * 50)

    totals: list[float] = []
    for stage in _STAGES:
        values = sorted(sample[stage] for sample in samples)
        mean = sum(values) / len(values)
        if stage == "total":
            totals = values
            _out("-" * 50)
        _out(
            f"{stage:<10}{mean:>10.2f}{_percentile(values, 0.50):>10.2f}"
            f"{_percentile(values, 0.95):>10.2f}{values[-1]:>10.2f}"
        )

    mean_total = sum(totals) / len(totals)
    p95_total = _percentile(totals, 0.95)
    fps = 1000.0 / mean_total if mean_total > 0 else float("inf")

    # ``capture`` is dominated by blocking on the camera's own frame clock, not
    # by work this process does: at 30 fps a perfectly healthy read still costs
    # ~33 ms of *waiting*. Judging the frame budget on ``total`` would therefore
    # tell a user to lower their resolution to fix their webcam's frame rate.
    # The verdict is measured on the stages we actually control.
    capture_values = [sample["capture"] for sample in samples]
    mean_capture = sum(capture_values) / len(capture_values)
    proc_values = sorted(sample["total"] - sample["capture"] for sample in samples)
    mean_proc = sum(proc_values) / len(proc_values)
    p95_proc = _percentile(proc_values, 0.95)

    _out("")
    _out(f"throughput  : {fps:.1f} fps sustained (from the mean total)")
    _out(f"processing  : {mean_proc:.2f} ms mean, {p95_proc:.2f} ms p95 - total"
         f" minus the {mean_capture:.2f} ms spent waiting on the camera")
    _out(f"budget      : {TARGET_FRAME_MS:.1f} ms/frame (30 fps)")

    if p95_proc <= TARGET_FRAME_MS:
        _out("verdict     : PASS - p95 processing is inside the budget with "
             f"headroom of {TARGET_FRAME_MS - p95_proc:.1f} ms")
        if p95_total > TARGET_FRAME_MS:
            _out(f"              p95 total is {p95_total:.1f} ms, but that is time"
                 " blocked on the camera, not CPU work")
    elif mean_proc <= TARGET_FRAME_MS:
        _out(f"verdict     : MARGINAL - mean processing {mean_proc:.1f} ms fits but"
             f" p95 {p95_proc:.1f} ms overshoots by"
             f" {p95_proc - TARGET_FRAME_MS:.1f} ms")
        _out("              try a smaller --width/--height or a lower blur strength")
    else:
        _out(f"verdict     : FAIL - mean processing {mean_proc:.1f} ms exceeds the"
             f" budget by {mean_proc - TARGET_FRAME_MS:.1f} ms")
        _out("              try --width 1280 --height 720, --backend none, or a "
             "lower --blur value")


def _record(samples: list[dict[str, float]], timings: "StageTimings") -> None:
    """Append one :class:`StageTimings` to the benchmark sample list."""
    samples.append({stage: float(getattr(timings, stage, 0.0)) for stage in _STAGES})


# --------------------------------------------------------------------------- #
# pipeline construction
# --------------------------------------------------------------------------- #
def _make_sink(settings: Settings, *, force_null: bool) -> Any:
    """Return the sink for a run: ``None`` lets the pipeline build a real one."""
    from zoomblur.vcam import NullSink

    if force_null:
        return NullSink(settings.width, settings.height, settings.fps)
    return None


def _describe_start(pipeline: "Pipeline", settings: Settings, sink_label: str) -> None:
    """Print a short banner describing what the running pipeline is doing."""
    source = getattr(pipeline, "source", None)
    segmenter = getattr(pipeline, "segmenter", None)
    sink = getattr(pipeline, "sink", None)

    size = getattr(source, "actual_size", None) or (settings.width, settings.height)
    note = getattr(source, "negotiated_note", None)
    device = getattr(sink, "device", None)

    _out(f"{PROG} {__version__}")
    _out(f"  camera      : index {settings.camera_index} at {size[0]}x{size[1]}")
    if note:
        _out(f"                {note}")
    _out(f"  segmenter   : {getattr(segmenter, 'name', settings.segmentation_backend)}")
    _out(f"  output      : {device or sink_label}")
    state = "on" if settings.blur_enabled else "off"
    _out(f"  blur        : {state} at strength {settings.blur_strength}")
    if settings.show_preview:
        _out("  preview     : q/ESC quit  b blur  +/- strength  t track  f mask  s save  h HUD")
    else:
        _out("  preview     : disabled (Ctrl-C to stop)")
    _out("")


# --------------------------------------------------------------------------- #
# --benchmark
# --------------------------------------------------------------------------- #
def _cmd_benchmark(settings: Settings, frames: int, *, dry_run: bool) -> int:
    """Run ``frames`` frames without a preview and print the latency profile."""
    from zoomblur.pipeline import Pipeline
    from zoomblur.vcam import backend_status

    status = backend_status()
    use_null = dry_run or not bool(status.get("available"))
    if use_null and not dry_run:
        _out("Virtual-camera backend unavailable; benchmarking against a null sink.")
    sink_label = "null sink" if use_null else (status.get("backend") or "virtual camera")

    bench_settings = dataclasses.replace(settings, show_preview=False).clamped()
    samples: list[dict[str, float]] = []

    pipeline = Pipeline(
        bench_settings,
        sink=_make_sink(bench_settings, force_null=use_null),
        on_frame=lambda _frame, timings: _record(samples, timings),
    )
    _out(f"Warming up and measuring {frames} frames...")
    try:
        pipeline.start()
        pipeline.run(max_frames=frames)
    finally:
        pipeline.close()

    _print_profile(samples, bench_settings, sink_label)
    return _EXIT_OK


# --------------------------------------------------------------------------- #
# default run
# --------------------------------------------------------------------------- #
def _cmd_run(
    settings: Settings,
    *,
    dry_run: bool,
    cfg_path: pathlib.Path | None,
    debug_overlay: bool = False,
) -> int:
    """Stream the blurred camera until the user quits, then save settings."""
    from zoomblur.pipeline import Pipeline

    sink_label = "null sink (--dry-run)" if dry_run else "virtual camera"
    preview: list[Any] = []

    def on_frame(frame_bgr: "np.ndarray", timings: "StageTimings") -> None:
        if not preview:
            return
        try:
            keep_going = preview[0].show(frame_bgr, timings)
        except Exception:  # pragma: no cover - a broken window must not kill the stream
            logger.exception("Preview failed; continuing without it")
            preview.clear()
            return
        if not keep_going:
            pipeline.stop()

    pipeline = Pipeline(
        settings,
        sink=_make_sink(settings, force_null=dry_run),
        on_frame=on_frame,
        debug_overlay=debug_overlay,
    )
    try:
        pipeline.start()

        if settings.show_preview:
            from zoomblur.ui import PreviewWindow

            try:
                # cfg_path so the preview's 's' key writes the same file the
                # clean-exit _persist() below writes, not the default profile.
                preview.append(PreviewWindow(pipeline, config_path=cfg_path))
            except Exception:  # pragma: no cover - headless environments
                logger.warning("Could not open the preview window; running headless")

        _describe_start(pipeline, settings, sink_label)
        stats = pipeline.run()
    except KeyboardInterrupt:
        _out("")
        _out("Interrupted.")
        stats = None
    finally:
        # Tear the window down before the stats line and the config write:
        # PreviewWindow.close() is the only caller of cv2.destroyWindow, and a
        # window that is never destroyed can keep a Qt/Cocoa GUI thread alive
        # and stall interpreter shutdown.
        for window in preview:
            window.close()
        pipeline.close()

    if stats is not None:
        line = getattr(stats, "format_line", None)
        if callable(line):
            try:
                _out(str(line()))
            except Exception:  # pragma: no cover - stats formatting is cosmetic
                logger.debug("Could not format the stats line", exc_info=True)

    final = getattr(pipeline, "settings", settings)
    if not isinstance(final, Settings):
        final = settings
    _persist(final.clamped(), cfg_path)
    return _EXIT_OK


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
class _NeverRaised(Exception):
    """Sentinel exception class: nothing ever raises it.

    Stands in for ``CameraError``/``VirtualCameraError`` when their module
    cannot be imported, so the classification below stays a plain
    ``isinstance`` check instead of a nest of ``if module is not None``.
    """


def _error_classes() -> tuple[type[BaseException], type[BaseException]]:
    """Resolve ``(CameraError, VirtualCameraError)`` without requiring cv2.

    Importing :mod:`zoomblur.capture` pulls in ``cv2``, so this must not run
    until something has actually failed.  ``--check`` in particular exists to
    diagnose a broken install: it needs neither cv2 nor a camera, and it must
    print an actionable line rather than an ``ImportError`` traceback from the
    very import it was meant to report on.
    """
    camera: type[BaseException] = _NeverRaised
    vcam: type[BaseException] = _NeverRaised
    try:
        from zoomblur.capture import CameraError

        camera = CameraError
    except Exception:  # noqa: BLE001 - a missing cv2 must not mask the real error
        logger.debug("zoomblur.capture unavailable; camera errors unclassified")
    try:
        from zoomblur.vcam import VirtualCameraError

        vcam = VirtualCameraError
    except Exception:  # noqa: BLE001
        logger.debug("zoomblur.vcam unavailable; sink errors unclassified")
    return camera, vcam


def _pipeline_error_class() -> type[BaseException]:
    """Resolve ``PipelineError`` lazily, like :func:`_error_classes`."""
    try:
        from zoomblur.pipeline import PipelineError

        return PipelineError
    except Exception:  # noqa: BLE001 - a broken import must not mask the error
        logger.debug("zoomblur.pipeline unavailable; run errors unclassified")
        return _NeverRaised


@contextlib.contextmanager
def _instance_guard(
    allow_multiple: bool, *, needed: bool = True
) -> Iterator[None]:
    """Refuse to start a second instance unless explicitly allowed.

    ``needed`` is False when this invocation publishes nothing (``--dry-run``),
    in which case there is no device to contend for and no reason to refuse.
    """
    if not needed:
        yield
        return
    if allow_multiple:
        logger.warning(
            "--allow-multiple: a second instance will fight this one for the "
            "virtual camera and the output will stop following your controls"
        )
        yield
        return
    from zoomblur.lock import LockBusy, single_instance

    try:
        with single_instance():
            yield
    except LockBusy as exc:
        _fail(str(exc))
        _err("")
        _err("Stop the other instance (press q in its preview window), or")
        _err(f"override deliberately with: {PROG} --allow-multiple")
        raise SystemExit(_EXIT_ERROR) from exc


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        # Inside the try: expanduser() on a bad --config raises RuntimeError,
        # which escaped as a traceback on every subcommand including --check.
        cfg_path = _resolve_config_path(args.config)
        settings = _apply_overrides(load_settings(cfg_path), args)
    except (RuntimeError, OSError) as exc:
        _fail(f"could not resolve the config path: {exc}")
        _err("")
        _err(f"Pass an explicit file with: {PROG} --config /path/to/config.json")
        return _EXIT_ERROR

    try:
        if args.list_cameras:
            return _cmd_list_cameras()
        if args.check:
            return _cmd_check()
        if args.benchmark is not None:
            # A benchmark without --dry-run opens the REAL sink, so it must
            # contend for the lock exactly as a normal run does.
            with _instance_guard(args.allow_multiple, needed=not args.dry_run):
                return _cmd_benchmark(settings, args.benchmark, dry_run=args.dry_run)
        # --dry-run writes to a NullSink and cannot contend for the device, so
        # it must not be refused - --check recommends it as the workaround.
        with _instance_guard(args.allow_multiple, needed=not args.dry_run):
            return _cmd_run(
                settings,
                dry_run=args.dry_run,
                cfg_path=cfg_path,
                debug_overlay=args.debug_overlay,
            )
    except KeyboardInterrupt:
        _out("")
        return _EXIT_OK
    except Exception as exc:
        logger.debug("Exception in main", exc_info=True)
        camera_error, vcam_error = _error_classes()
        if isinstance(exc, camera_error):
            _fail(str(exc) or "the camera could not be opened")
            _err("")
            _err(f"List the available devices with: {PROG} --list-cameras")
            return _EXIT_CAMERA
        if isinstance(exc, vcam_error):
            _fail(str(exc) or "no virtual camera backend is available")
            _err("")
            _err(f"Check the environment with: {PROG} --check")
            _err(f"Or run without publishing frames: {PROG} --dry-run")
            return _EXIT_VCAM
        if isinstance(exc, _pipeline_error_class()):
            # A run that dies mid-stream is an operational failure, not a crash:
            # the camera changed format, was unplugged, or another application
            # took it. Print what happened and what to do, even under -v, rather
            # than a traceback that says nothing actionable.
            _fail(str(exc) or "the pipeline stopped")
            _err("")
            _err("This usually means the camera changed or was taken by another")
            _err("application mid-run. Restart zoomblur; if it repeats, check")
            _err(f"the device with: {PROG} --list-cameras")
            return _EXIT_ERROR
        logger.debug("Unhandled exception in main", exc_info=True)
        if args.verbose >= 2:
            raise
        _fail(f"{type(exc).__name__}: {exc}")
        _err("")
        _err("Re-run with -vv to see the full traceback.")
        return _EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
