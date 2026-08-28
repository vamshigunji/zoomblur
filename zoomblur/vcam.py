"""Virtual camera sink for ZoomBlur.

This module is the only place in the package that knows about
`pyvirtualcam <https://pypi.org/project/pyvirtualcam/>`_ and the operating
system plumbing it depends on (an OBS CoreMediaIO camera extension or DAL
plugin on macOS, the
OBS DirectShow filter on Windows, the ``v4l2loopback`` kernel module on
Linux).

Design contract
---------------
* ``import zoomblur.vcam`` costs nothing beyond the standard library plus
  NumPy.  ``pyvirtualcam`` is imported lazily inside :meth:`VirtualCameraSink.open`
  and inside :func:`backend_status` (the latter only *looks* for the module
  with :func:`importlib.util.find_spec`, it never imports it).
* :func:`backend_status` is cheap: a handful of ``stat`` calls, one small
  registry lookup on Windows, and no device is ever opened.  Pass
  ``probe_device=True`` when you explicitly want a real open/close round trip.
* Every failure that a user can fix by installing something surfaces as
  :class:`VirtualCameraError` whose message contains :func:`install_hint`.
* :class:`NullSink` is a drop-in replacement used by ``--dry-run`` and the
  test-suite.  It accepts any frame, counts them, and paces itself so that
  benchmarks measured against it still reflect the requested frame rate.
"""

from __future__ import annotations

import glob
import importlib.util
import logging
import os
import pathlib
import platform
import sys
import time
from types import TracebackType
from typing import Any, Final

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "VirtualCameraError",
    "VirtualCameraSink",
    "NullSink",
    "backend_status",
    "install_hint",
    "SUPPORTED_FORMATS",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: Pixel formats this sink can emit.  Frames always arrive as BGR and are
#: converted on the way out.
SUPPORTED_FORMATS: Final[tuple[str, ...]] = ("BGR", "RGB", "BGRA", "RGBA", "GRAY")

_OBS_URL: Final[str] = "https://obsproject.com/download"
_V4L2LOOPBACK_URL: Final[str] = "https://github.com/umlaeute/v4l2loopback"
_PYVIRTUALCAM_URL: Final[str] = "https://pypi.org/project/pyvirtualcam/"

#: System and per-user CoreMediaIO DAL plug-in directories (macOS).
_MACOS_DAL_DIRS: Final[tuple[str, ...]] = (
    "/Library/CoreMediaIO/Plug-Ins/DAL",
    "~/Library/CoreMediaIO/Plug-Ins/DAL",
)
#: Known-good DAL bundle names, newest OBS first.
_MACOS_DAL_BUNDLES: Final[tuple[str, ...]] = (
    "obs-mac-virtualcam.plugin",
    "obs-virtualcam-plugin.plugin",
    "OBS Virtual Camera.plugin",
)
#: Where macOS records installed system extensions.
_MACOS_SYSEXT_DB: Final[str] = "/Library/SystemExtensions/db.plist"
_MACOS_SYSEXT_DIR: Final[str] = "/Library/SystemExtensions"
#: Substrings identifying a CoreMediaIO *camera extension* that publishes a
#: virtual camera.  OBS 29+ on macOS 12.3+ ships one of these instead of a DAL
#: plug-in, because Apple deprecated the DAL path.
_MACOS_CAMERA_EXTENSIONS: Final[tuple[str, ...]] = (
    "com.obsproject.obs-studio.mac-camera-extension",
)
#: The bundled-but-not-yet-activated extension inside OBS.app.
_MACOS_OBS_BUNDLED_EXTENSION: Final[str] = (
    "/Applications/OBS.app/Contents/Library/SystemExtensions/"
    "com.obsproject.obs-studio.mac-camera-extension.systemextension"
)

#: DirectShow filter CLSIDs registered by known Windows virtual cameras.
_WINDOWS_CLSIDS: Final[tuple[tuple[str, str], ...]] = (
    ("{A3FCE0F5-3493-419F-958A-ABA1250EC20B}", "obs"),
    ("{27B05C2D-93DC-474A-A5DA-9FA8E8BC1C4E}", "obs"),
    ("{5C2CD55C-92AD-4999-8666-912BD3E70000}", "unitycapture"),
)

# Grayscale weights (BT.601) applied to a BGR frame.
_BGR2GRAY_WEIGHTS: Final[np.ndarray] = np.array(
    [0.114, 0.587, 0.299], dtype=np.float32
)


class VirtualCameraError(RuntimeError):
    """Raised when a virtual camera cannot be opened or written to."""


# --------------------------------------------------------------------------- #
# Backend detection
# --------------------------------------------------------------------------- #


def _module_installed(name: str) -> bool:
    """Return ``True`` if ``name`` is importable, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False


def _macos_dal_plugins() -> list[str]:
    """Return every CoreMediaIO DAL bundle that looks like a virtual camera."""
    found: list[str] = []
    for raw_dir in _MACOS_DAL_DIRS:
        directory = pathlib.Path(raw_dir).expanduser()
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.suffix != ".plugin":
                continue
            name = entry.name
            if name in _MACOS_DAL_BUNDLES or "virtualcam" in name.lower().replace(
                "-", ""
            ):
                found.append(str(entry))
    return found


def _macos_camera_extension() -> tuple[str, str] | None:
    """Return ``(identifier, state)`` for an installed CoreMediaIO camera extension.

    macOS records system extensions in a plist that is world-readable, so this
    stays a cheap file read rather than a ``systemextensionsctl`` subprocess.
    Returns ``None`` when no virtual-camera extension is installed at all.
    """
    import plistlib

    try:
        with open(_MACOS_SYSEXT_DB, "rb") as handle:
            db = plistlib.load(handle)
    except (OSError, ValueError, plistlib.InvalidFileException):
        db = None

    if isinstance(db, dict):
        for record in db.get("extensions", []) or []:
            if not isinstance(record, dict):
                continue
            identifier = str(record.get("identifier", ""))
            if any(known in identifier for known in _MACOS_CAMERA_EXTENSIONS):
                return identifier, str(record.get("state", "unknown"))

    # Fallback: the staged bundles are named after their identifier, so a
    # directory scan still finds an extension when the plist is unreadable.
    try:
        for staged in pathlib.Path(_MACOS_SYSEXT_DIR).iterdir():
            if not staged.is_dir():
                continue
            for bundle in staged.iterdir():
                if any(k in bundle.name for k in _MACOS_CAMERA_EXTENSIONS):
                    return bundle.name, "unknown"
    except OSError:
        pass
    return None


def _macos_status() -> dict[str, Any]:
    """Detect a macOS virtual camera backend.

    Two mechanisms exist and both are checked, newest first:

    * a **CoreMediaIO camera extension** - what OBS 29+ installs on macOS
      12.3+, activated the first time you click *Start Virtual Camera*;
    * a legacy **CoreMediaIO DAL plug-in** - the pre-29 mechanism, which Apple
      has progressively restricted.

    Looking only for the DAL plug-in would report "no backend" forever on a
    current macOS + OBS pairing, no matter what the user did in OBS.
    """
    extension = _macos_camera_extension()
    if extension is not None:
        identifier, state = extension
        # macOS reports several "activated_*" states and only one of them means
        # usable. In particular ``activated_waiting_for_user`` means the
        # extension is staged but macOS is holding it until the user approves it
        # in System Settings - treating that as ready would report a working
        # backend that no application can actually see.
        if state in ("activated_enabled", "activated"):
            return {
                "available": True,
                "backend": "obs-camera-extension",
                "message": (
                    f"OBS virtual camera (CoreMediaIO camera extension "
                    f"{identifier}) is active."
                ),
                "install_url": _OBS_URL,
            }
        if "waiting_for_user" in state:
            message = (
                "The OBS camera extension is installed but macOS is waiting for "
                "you to approve it. Open System Settings > General > Login Items "
                "& Extensions, find 'Camera Extensions' near the bottom, and turn "
                "on OBS Virtual Camera (you will need your admin password). Then "
                "restart zoomblur. Shortcut to that pane:\n"
                "  open 'x-apple.systempreferences:com.apple.LoginItems-Settings.extension'"
            )
        elif "terminated" in state or "uninstall" in state:
            message = (
                f"The OBS camera extension is being removed (state: {state}). "
                "Open OBS and click 'Start Virtual Camera' to reinstall it."
            )
        else:
            message = (
                f"The OBS camera extension is installed but not active "
                f"(state: {state}). Open OBS, click 'Start Virtual Camera', and "
                "approve the extension in System Settings > General > Login "
                "Items & Extensions > Camera Extensions. Then restart zoomblur."
            )
        return {
            "available": False,
            "backend": None,
            "message": message,
            "install_url": _OBS_URL,
        }

    plugins = _macos_dal_plugins()
    if plugins:
        return {
            "available": True,
            "backend": "obs",
            "message": f"OBS virtual camera (CoreMediaIO DAL) found at {plugins[0]}.",
            "install_url": _OBS_URL,
        }

    if pathlib.Path(_MACOS_OBS_BUNDLED_EXTENSION).exists():
        message = (
            "OBS Studio is installed and ships a CoreMediaIO camera extension, "
            "but it has never been activated. Open OBS once and click 'Start "
            "Virtual Camera' - macOS will ask you to approve the extension in "
            "System Settings > General > Login Items & Extensions > Camera "
            "Extensions. You can quit OBS afterwards; the camera stays. Then "
            "restart zoomblur."
        )
    elif pathlib.Path("/Applications/OBS.app").exists():
        message = (
            "OBS Studio is installed but no virtual camera backend is active. "
            "Launch OBS once and click 'Start Virtual Camera' (macOS will ask "
            "for permission and install its CoreMediaIO plug-in), then restart "
            "zoomblur."
        )
    else:
        message = (
            "No macOS virtual camera backend found. Install OBS Studio from "
            f"{_OBS_URL}, launch it once and click 'Start Virtual Camera' so it "
            "installs its CoreMediaIO camera extension."
        )
    return {
        "available": False,
        "backend": None,
        "message": message,
        "install_url": _OBS_URL,
    }


def _windows_status() -> dict[str, Any]:
    """Detect a registered DirectShow virtual camera filter (Windows)."""
    try:
        import winreg  # noqa: PLC0415 - Windows-only, imported lazily on purpose
    except ImportError:  # pragma: no cover - not Windows
        winreg = None  # type: ignore[assignment]

    if winreg is not None:
        for clsid, backend in _WINDOWS_CLSIDS:
            key_path = f"CLSID\\{clsid}"
            try:
                with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, key_path):
                    pass
            except OSError:
                continue
            return {
                "available": True,
                "backend": backend,
                "message": (
                    f"DirectShow virtual camera filter {clsid} is registered "
                    f"({backend})."
                ),
                "install_url": _OBS_URL,
            }
    return {
        "available": False,
        "backend": None,
        "message": (
            "No DirectShow virtual camera filter is registered. Install OBS "
            f"Studio from {_OBS_URL}, then run it once and click 'Start Virtual "
            "Camera' (or run 'C:\\Program Files\\obs-studio\\data\\obs-plugins\\"
            "win-dshow\\virtualcam-install.bat' as Administrator) to register "
            "the filter."
        ),
        "install_url": _OBS_URL,
    }


def _linux_status() -> dict[str, Any]:
    """Detect a loaded ``v4l2loopback`` module and its /dev/video* node."""
    module_loaded = pathlib.Path("/sys/module/v4l2loopback").exists()
    devices = sorted(glob.glob("/dev/video*"))
    modprobe_line = (
        "sudo modprobe v4l2loopback devices=1 video_nr=10 "
        "card_label='ZoomBlur' exclusive_caps=1"
    )
    if module_loaded and devices:
        return {
            "available": True,
            "backend": "v4l2loopback",
            "message": (
                f"v4l2loopback is loaded; {len(devices)} /dev/video* node(s) "
                f"present (first: {devices[0]})."
            ),
            "install_url": _V4L2LOOPBACK_URL,
        }
    if module_loaded:
        message = (
            "v4l2loopback is loaded but no /dev/video* node exists. Reload it "
            f"with: {modprobe_line}"
        )
    elif devices:
        message = (
            "The v4l2loopback kernel module is not loaded (the /dev/video* "
            "nodes present belong to real capture devices). Load it with: "
            f"{modprobe_line}"
        )
    else:
        message = (
            "No v4l2loopback virtual camera found. Install it with your package "
            "manager (e.g. 'sudo apt install v4l2loopback-dkms') and load it "
            f"with: {modprobe_line}"
        )
    return {
        "available": False,
        "backend": None,
        "message": message,
        "install_url": _V4L2LOOPBACK_URL,
    }


def _unknown_platform_status() -> dict[str, Any]:
    """Fallback for platforms pyvirtualcam has no backend for."""
    return {
        "available": False,
        "backend": None,
        "message": (
            f"pyvirtualcam has no virtual camera backend for platform "
            f"{sys.platform!r} ({platform.system()}). Use --dry-run to run the "
            "pipeline without a virtual camera."
        ),
        "install_url": _PYVIRTUALCAM_URL,
    }


def _probe_open(status: dict[str, Any], width: int, height: int, fps: int) -> None:
    """Open and immediately close a real virtual camera, updating ``status``.

    Only called when the caller explicitly asks for it; a failed probe flips
    ``available`` to ``False`` and replaces the message with the real error.
    """
    try:
        import pyvirtualcam  # noqa: PLC0415 - lazy on purpose
    except Exception as exc:  # pragma: no cover - depends on environment
        status.update(
            available=False,
            backend=None,
            message=f"pyvirtualcam failed to import: {exc}",
            install_url=_PYVIRTUALCAM_URL,
        )
        return
    try:
        cam = pyvirtualcam.Camera(
            width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR
        )
    except Exception as exc:  # pragma: no cover - depends on environment
        status.update(
            available=False,
            message=f"Opening a virtual camera failed: {exc}\n{status['message']}",
        )
        return
    try:
        status.update(
            available=True,
            backend=getattr(cam, "backend", status.get("backend")) or status.get("backend"),
            message=f"Virtual camera device ready: {cam.device}",
        )
    finally:
        try:
            cam.close()
        except Exception:  # pragma: no cover - best effort
            logger.debug("closing probe camera failed", exc_info=True)


def backend_status(
    *,
    probe_device: bool = False,
    probe_size: tuple[int, int] = (320, 240),
    probe_fps: int = 30,
) -> dict[str, Any]:
    """Describe the virtual camera backend on this machine.

    Returns a dict with the keys ``available`` (bool), ``backend``
    (``str | None``), ``message`` (an actionable, human-readable sentence) and
    ``install_url``.

    The default probe is cheap and side-effect free: it checks whether
    ``pyvirtualcam`` is installed and inspects the OS-specific artefacts that
    the backend needs (DAL bundle, DirectShow CLSID, ``v4l2loopback``).  No
    camera device is opened unless ``probe_device=True``.
    """
    if not _module_installed("pyvirtualcam"):
        return {
            "available": False,
            "backend": None,
            "message": (
                "The 'pyvirtualcam' package is not installed. Install it with: "
                "pip install pyvirtualcam"
            ),
            "install_url": _PYVIRTUALCAM_URL,
        }

    if sys.platform == "darwin":
        status = _macos_status()
    elif sys.platform == "win32":
        status = _windows_status()
    elif sys.platform.startswith("linux"):
        status = _linux_status()
    else:
        status = _unknown_platform_status()

    if probe_device:
        width, height = probe_size
        _probe_open(status, int(width), int(height), int(probe_fps))

    logger.debug(
        "virtual camera backend: available=%s backend=%s",
        status["available"],
        status["backend"],
    )
    return status


def install_hint() -> str:
    """Return a platform-specific, actionable message for a missing backend."""
    status = backend_status()
    message = str(status["message"])
    url = str(status["install_url"])
    if url and url not in message:
        message = f"{message}\nSee: {url}"
    return message


# --------------------------------------------------------------------------- #
# Sinks
# --------------------------------------------------------------------------- #


class VirtualCameraSink:
    """Write BGR frames to a system virtual camera device.

    The device is created by :meth:`open` and released by :meth:`close`; the
    object also works as a context manager::

        with VirtualCameraSink(1280, 720, 30) as sink:
            sink.send(frame)
            sink.sleep_until_next_frame()
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: int,
        fmt: str = "BGR",
        print_fps: bool = False,
    ) -> None:
        width = int(width)
        height = int(height)
        fps = int(fps)
        if width <= 0 or height <= 0:
            raise ValueError(f"width/height must be positive, got {width}x{height}")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        fmt_name = str(fmt).upper()
        if fmt_name not in SUPPORTED_FORMATS:
            raise ValueError(
                f"unsupported pixel format {fmt!r}; "
                f"expected one of {', '.join(SUPPORTED_FORMATS)}"
            )
        self.width = width
        self.height = height
        self.fps = fps
        self.fmt = fmt_name
        self.print_fps = bool(print_fps)

        self._cam: Any = None
        self._buffer: np.ndarray | None = None
        self._frames_sent = 0
        self._frame_interval = 1.0 / float(fps)
        self._next_deadline: float | None = None

    # -- lifecycle --------------------------------------------------------- #

    @property
    def is_open(self) -> bool:
        """``True`` once :meth:`open` has succeeded and before :meth:`close`."""
        return self._cam is not None

    @property
    def device(self) -> str | None:
        """Name of the underlying device, or ``None`` when not open."""
        if self._cam is None:
            return None
        device = getattr(self._cam, "device", None)
        return None if device is None else str(device)

    @property
    def frames_sent(self) -> int:
        """Number of frames handed to the device since :meth:`open`."""
        return self._frames_sent

    def open(self) -> None:
        """Create the virtual camera device.

        Raises:
            VirtualCameraError: ``pyvirtualcam`` is missing, or no OS backend
                is installed.  The message always contains :func:`install_hint`.
        """
        if self._cam is not None:
            return
        try:
            import pyvirtualcam  # noqa: PLC0415 - lazy on purpose
        except ImportError as exc:
            raise VirtualCameraError(install_hint()) from exc

        try:
            pixel_format = getattr(pyvirtualcam.PixelFormat, self.fmt)
        except AttributeError as exc:  # pragma: no cover - very old pyvirtualcam
            raise VirtualCameraError(
                f"pyvirtualcam does not support pixel format {self.fmt!r}"
            ) from exc

        try:
            self._cam = pyvirtualcam.Camera(
                width=self.width,
                height=self.height,
                fps=self.fps,
                fmt=pixel_format,
                print_fps=self.print_fps,
            )
        except Exception as exc:  # noqa: BLE001 - normalise every backend error
            self._cam = None
            raise VirtualCameraError(
                f"Could not start the virtual camera "
                f"({type(exc).__name__}: {exc}).\n{install_hint()}"
            ) from exc

        self._buffer = self._allocate_buffer()
        self._frames_sent = 0
        self._next_deadline = None
        logger.info(
            "virtual camera open: %s %dx%d @ %d fps (%s)",
            self.device,
            self.width,
            self.height,
            self.fps,
            self.fmt,
        )

    def close(self) -> None:
        """Release the device.  Safe to call more than once."""
        cam, self._cam = self._cam, None
        self._buffer = None
        self._next_deadline = None
        if cam is None:
            return
        try:
            cam.close()
        except Exception:  # noqa: BLE001 - closing must never raise
            logger.debug("closing virtual camera failed", exc_info=True)
        else:
            logger.info("virtual camera closed after %d frames", self._frames_sent)

    def __enter__(self) -> VirtualCameraSink:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- frame path -------------------------------------------------------- #

    def send(self, frame_bgr: np.ndarray) -> None:
        """Push one BGR uint8 frame to the device.

        Raises:
            VirtualCameraError: the sink is not open, or the device rejected
                the frame.
            ValueError: the frame has the wrong shape or dtype.
        """
        if self._cam is None:
            raise VirtualCameraError(
                "virtual camera is not open; call open() (or use the sink as a "
                "context manager) before send()"
            )
        self._validate(frame_bgr)
        payload = self._convert(frame_bgr)
        try:
            self._cam.send(payload)
        except Exception as exc:  # noqa: BLE001 - backend errors are opaque
            raise VirtualCameraError(
                f"sending a frame to the virtual camera failed "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        self._frames_sent += 1

    def sleep_until_next_frame(self) -> None:
        """Block just long enough to keep the configured frame rate."""
        cam = self._cam
        if cam is not None:
            sleeper = getattr(cam, "sleep_until_next_frame", None)
            if callable(sleeper):
                sleeper()
                return
        self._pace()

    # -- helpers ----------------------------------------------------------- #

    def _validate(self, frame_bgr: np.ndarray) -> None:
        """Reject anything that is not an HxWx3 uint8 frame of the right size."""
        if not isinstance(frame_bgr, np.ndarray):
            raise ValueError(
                f"frame must be a numpy.ndarray, got {type(frame_bgr).__name__}"
            )
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                f"frame must have shape (H, W, 3), got {frame_bgr.shape!r}"
            )
        if frame_bgr.dtype != np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame_bgr.dtype}")
        height, width = frame_bgr.shape[:2]
        if (width, height) != (self.width, self.height):
            raise ValueError(
                f"frame size {width}x{height} does not match the virtual camera "
                f"size {self.width}x{self.height}"
            )

    def _allocate_buffer(self) -> np.ndarray | None:
        """Preallocate the conversion buffer for non-BGR output formats."""
        if self.fmt == "BGR":
            return None  # frames are forwarded untouched
        channels = {"RGB": 3, "BGRA": 4, "RGBA": 4, "GRAY": 1}[self.fmt]
        shape: tuple[int, ...]
        shape = (self.height, self.width) if channels == 1 else (
            self.height,
            self.width,
            channels,
        )
        buffer = np.empty(shape, dtype=np.uint8)
        if channels == 4:
            buffer[..., 3] = 255  # opaque alpha, written once
        return buffer

    def _convert(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Convert a BGR frame into the configured output format in place."""
        if self.fmt == "BGR":
            if frame_bgr.flags["C_CONTIGUOUS"]:
                return frame_bgr
            return np.ascontiguousarray(frame_bgr)
        buffer = self._buffer
        if buffer is None:  # pragma: no cover - open() always allocates
            buffer = self._buffer = self._allocate_buffer()
            assert buffer is not None
        if self.fmt == "RGB":
            buffer[:] = frame_bgr[:, :, ::-1]
        elif self.fmt == "BGRA":
            buffer[..., :3] = frame_bgr
        elif self.fmt == "RGBA":
            buffer[..., :3] = frame_bgr[:, :, ::-1]
        else:  # GRAY
            gray = frame_bgr @ _BGR2GRAY_WEIGHTS  # float32 HxW, BT.601 luma
            np.rint(gray, out=gray)
            np.clip(gray, 0.0, 255.0, out=gray)
            buffer[:] = gray.astype(np.uint8, copy=False)
        return buffer

    def _pace(self) -> None:
        """Sleep until the next frame slot on a drift-free monotonic schedule."""
        now = time.perf_counter()
        deadline = self._next_deadline
        if deadline is None:
            self._next_deadline = now + self._frame_interval
            return
        remaining = deadline - now
        if remaining > 0:
            time.sleep(remaining)
            self._next_deadline = deadline + self._frame_interval
        else:
            # We fell behind: resynchronise instead of accumulating debt.
            self._next_deadline = now + self._frame_interval


class NullSink(VirtualCameraSink):
    """A sink that swallows every frame, for ``--dry-run`` and tests.

    It never touches ``pyvirtualcam``, accepts any frame object, counts what it
    receives, and still paces itself in :meth:`sleep_until_next_frame` so that
    benchmarks run against it reflect the requested frame rate.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        fmt: str = "BGR",
        print_fps: bool = False,
    ) -> None:
        super().__init__(width, height, fps, fmt=fmt, print_fps=print_fps)
        self._open = False
        self.last_frame_shape: tuple[int, ...] | None = None

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def device(self) -> str | None:
        return "null" if self._open else None

    def open(self) -> None:
        """Pretend to open a device; allocates nothing and cannot fail."""
        if self._open:
            return
        self._open = True
        self._frames_sent = 0
        self._next_deadline = None
        self.last_frame_shape = None
        logger.info(
            "null virtual camera sink active (%dx%d @ %d fps)",
            self.width,
            self.height,
            self.fps,
        )

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        self._next_deadline = None
        logger.info("null sink closed after %d frames", self._frames_sent)

    def send(self, frame_bgr: np.ndarray) -> None:
        """Accept and count any frame, regardless of shape, dtype or size."""
        self._frames_sent += 1
        shape = getattr(frame_bgr, "shape", None)
        if shape is not None:
            self.last_frame_shape = tuple(shape)

    def sleep_until_next_frame(self) -> None:
        """Sleep so a dry run still advances at ``fps`` frames per second."""
        self._pace()


def _self_check() -> int:  # pragma: no cover - developer convenience only
    """Print the detected backend; used by ``python -m zoomblur.vcam``."""
    status = backend_status()
    logger.info("backend_status: %r", status)
    return 0 if status["available"] else 1


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=os.environ.get("ZOOMBLUR_LOG", "INFO"))
    raise SystemExit(_self_check())
