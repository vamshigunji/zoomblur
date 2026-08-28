"""Webcam capture for ZoomBlur.

This module owns everything that touches a physical camera:

* :func:`list_cameras` probes a small range of device indices and reports the
  ones that actually hand back a frame.
* :class:`CameraSource` opens one device, negotiates the closest supported
  mode to the requested ``width``/``height``/``fps``, and yields BGR frames.

Only :mod:`numpy` and :mod:`cv2` are required.  Nothing here performs any I/O
at import time, so the module is safe to import on a machine with no camera at
all (a headless CI box, for example) -- probing only happens when you call one
of the public helpers.

Backend selection
-----------------
OpenCV's default backend on macOS/Windows is slow to open and noisy on stderr,
so an explicit per-platform backend is used by default:

============  ============================
Platform      Backend
============  ============================
``darwin``    ``cv2.CAP_AVFOUNDATION``
``win32``     ``cv2.CAP_DSHOW``
``linux``     ``cv2.CAP_V4L2``
other         ``cv2.CAP_ANY``
============  ============================

Callers may override this with the ``backend`` argument.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from types import TracebackType
from typing import Final, Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "CameraError",
    "CameraInfo",
    "CameraSource",
    "default_backend",
    "list_cameras",
]

#: declares the device gone.
_MAX_CONSECUTIVE_FAILURES: Final[int] = 5

#: Short pause between grab retries (seconds).  Deliberately tiny: a USB camera
#: that is merely late will recover well inside a frame interval.
_RETRY_SLEEP: Final[float] = 0.01

#: Frames pulled (and discarded) after opening, to let auto-exposure settle and
#: to confirm the device really produces data.
_WARMUP_FRAMES: Final[int] = 2

def _fourcc(code: str) -> int:
    """FOURCC integer for ``code``, tolerating both OpenCV 4.x and 5.x spellings."""
    for factory in (
        getattr(cv2, "VideoWriter_fourcc", None),
        getattr(getattr(cv2, "VideoWriter", None), "fourcc", None),
    ):
        if callable(factory):
            with contextlib.suppress(Exception):
                return int(factory(*code))
    # Manual little-endian packing as a last resort.
    return (ord(code[0]) | ord(code[1]) << 8 | ord(code[2]) << 16 | ord(code[3]) << 24)


#: MJPG is what most USB webcams need in order to offer 720p30 and above.
_MJPG: Final[int] = _fourcc("MJPG")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class CameraError(RuntimeError):
    """Raised when a camera cannot be opened, configured or read.

    The message is always written for a human staring at a terminal: it says
    what failed and what to try next.
    """


# --------------------------------------------------------------------------- #
# Backend helpers
# --------------------------------------------------------------------------- #
def default_backend() -> int:
    """Return the preferred :mod:`cv2` capture backend for this platform."""
    if sys.platform == "darwin":
        return int(getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY))
    if sys.platform == "win32":
        return int(getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
    if sys.platform.startswith("linux"):
        return int(getattr(cv2, "CAP_V4L2", cv2.CAP_ANY))
    return int(cv2.CAP_ANY)


def _backend_name(backend: int) -> str:
    """Human-readable name for a capture backend id (never raises)."""
    try:
        name = cv2.videoio_registry.getBackendName(backend)  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - depends on the OpenCV build
        name = ""
    return str(name) if name else f"BACKEND_{int(backend)}"


@contextlib.contextmanager
def _quiet_opencv() -> Iterator[None]:
    """Silence OpenCV's native stderr chatter for the duration of the block.

    Probing a non-existent index makes AVFoundation/DSHOW/V4L2 print warnings
    straight from C++ to file descriptor 2, bypassing :mod:`logging`.  We
    temporarily redirect fd 2 to the null device and lower OpenCV's own log
    level.  Everything is restored on the way out, including on error.
    """
    previous_level: int | None = None
    try:
        previous_level = int(cv2.utils.logging.getLogLevel())  # type: ignore[attr-defined]
        cv2.utils.logging.setLogLevel(  # type: ignore[attr-defined]
            cv2.utils.logging.LOG_LEVEL_SILENT  # type: ignore[attr-defined]
        )
    except Exception:  # pragma: no cover - older/newer OpenCV without the API
        previous_level = None

    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        try:
            saved_fd = os.dup(2)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 2)
        except OSError:  # pragma: no cover - no usable stderr (rare)
            # os.dup(2) may have succeeded before os.open failed; dropping the
            # reference without closing leaks a descriptor on every probed
            # camera index.
            if saved_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(saved_fd)
            saved_fd = None
        yield
    finally:
        if saved_fd is not None:
            with contextlib.suppress(OSError):
                os.dup2(saved_fd, 2)
            with contextlib.suppress(OSError):
                os.close(saved_fd)
        if devnull_fd is not None:
            with contextlib.suppress(OSError):
                os.close(devnull_fd)
        if previous_level is not None:
            with contextlib.suppress(Exception):
                cv2.utils.logging.setLogLevel(previous_level)  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- #
# Enumeration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CameraInfo:
    """A camera index that answered a probe."""

    index: int
    name: str
    backend: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"[{self.index}] {self.name} ({self.backend})"


def _os_device_names() -> list[str]:
    """Best-effort list of camera device names as the OS orders them.

    Returns an empty list on any failure -- this is decoration for the
    ``--list-cameras`` output, never something the pipeline depends on.  No
    network access; on macOS this shells out to ``system_profiler`` with a hard
    timeout, on Linux it reads sysfs, and on Windows it gives up.
    """
    try:
        if sys.platform == "darwin":
            proc = subprocess.run(
                ["system_profiler", "-json", "SPCameraDataType"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            payload = json.loads(proc.stdout)
            entries = payload.get("SPCameraDataType") or []
            names: list[str] = []
            for entry in entries:
                if isinstance(entry, dict):
                    label = entry.get("_name") or entry.get("spcamera_model-id")
                    if label:
                        names.append(str(label))
            return names
        if sys.platform.startswith("linux"):
            names = []
            root = "/sys/class/video4linux"
            for node in sorted(os.listdir(root)):
                path = os.path.join(root, node, "name")
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as handle:
                        names.append(handle.read().strip())
                except OSError:
                    continue
            return [n for n in names if n]
    except Exception as exc:  # pragma: no cover - platform dependent
        logger.debug("device name lookup failed: %s", exc)
    return []


def _probe(index: int, backend: int) -> CameraInfo | None:
    """Open ``index``, grab one frame, close, and report what was found.

    Import-safe and failure-safe: any exception (including OpenCV raising on a
    bad index, or the platform having no camera subsystem at all) is swallowed
    and reported as ``None``.
    """
    cap: cv2.VideoCapture | None = None
    try:
        with _quiet_opencv():
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                return None
            ok, frame = cap.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return None
        height, width = frame.shape[:2]
        return CameraInfo(
            index=index,
            name=f"Camera {index} ({width}x{height})",
            backend=_backend_name(backend),
        )
    except Exception as exc:
        logger.debug("probe of camera index %d failed: %s", index, exc)
        return None
    finally:
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()


def list_cameras(max_index: int = 8) -> list[CameraInfo]:
    """Probe indices ``0..max_index`` and return the ones that produced a frame.

    Each index is opened and released immediately, so this is safe to call
    while nothing else is using a camera -- but it will fail to see a device
    that is already in exclusive use by another application.

    Args:
        max_index: Highest index to probe (inclusive).  Values below zero yield
            an empty list.

    Returns:
        Working cameras in index order.  Never raises.
    """
    backend = default_backend()
    found: list[CameraInfo] = []
    for index in range(0, max(int(max_index), -1) + 1):
        info = _probe(index, backend)
        if info is not None:
            found.append(info)

    # _os_device_names() is the full OS-ordered device list, so index into it by
    # *device index*, never by position in `found`: any camera that failed to
    # probe (typically one already held by Zoom) leaves a gap, and pairing
    # positionally would print the wrong NAME next to every INDEX after it --
    # and INDEX is exactly what the user then passes to --camera N.
    os_names = _os_device_names()
    if os_names:
        found = [
            CameraInfo(
                index=info.index,
                name=os_names[info.index] if info.index < len(os_names) else info.name,
                backend=info.backend,
            )
            for info in found
        ]

    logger.debug("list_cameras found %d device(s) via %s", len(found), _backend_name(backend))
    return found


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #
class CameraSource:
    """A single opened webcam delivering BGR frames.

    The requested mode is a *request*: cameras routinely refuse it.  After
    :meth:`open` the properties :attr:`actual_size` and :attr:`actual_fps`
    describe what the driver really gave us, and :attr:`negotiated_note` holds
    a one-line human-readable summary when it differs from the request (it is
    ``None`` when the request was honoured exactly).

    Example:
        >>> with CameraSource(0, 1280, 720, 30) as cam:   # doctest: +SKIP
        ...     frame = cam.read()
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: int | None = None,
    ) -> None:
        self.index: int = int(index)
        self.requested_width: int = int(width)
        self.requested_height: int = int(height)
        self.requested_fps: int = int(fps)
        self.backend: int = default_backend() if backend is None else int(backend)

        #: Set by :meth:`open` when the driver did not honour the request.
        self.negotiated_note: str | None = None

        self._cap: cv2.VideoCapture | None = None
        self._width: int = self.requested_width
        self._height: int = self.requested_height
        self._fps: float = float(self.requested_fps)
        # Reusable destination buffer for cv2.VideoCapture.read(dst); avoids one
        # HxWx3 allocation per frame on builds that honour the out-parameter.
        self._buffer: np.ndarray | None = None
        self._buffer_usable: bool = True

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def is_open(self) -> bool:
        """Whether the underlying device is currently open."""
        return self._cap is not None and bool(self._cap.isOpened())

    def open(self) -> None:
        """Open the device and negotiate the requested capture mode.

        Sets MJPG first (most USB cameras need it to reach 720p30 or better),
        then width, height and fps, then reads every value back.

        Raises:
            CameraError: If the device cannot be opened or produces no frames,
                with a message that suggests a concrete next step.
        """
        if self.is_open:
            return
        if self._cap is not None:
            # A handle that exists but no longer reports isOpened() (the device
            # was unplugged).  Release it explicitly rather than dropping it on
            # the floor when the assignment below replaces it, so the fd and the
            # AVFoundation/V4L2 session go away in a defined order.
            self.close()

        try:
            with _quiet_opencv():
                cap = cv2.VideoCapture(self.index, self.backend)
        except Exception as exc:  # pragma: no cover - OpenCV build specific
            raise CameraError(
                f"Could not create a capture for camera index {self.index} using "
                f"{_backend_name(self.backend)}: {exc}"
            ) from exc

        if not cap.isOpened():
            with contextlib.suppress(Exception):
                cap.release()
            raise CameraError(self._open_failure_message())

        # Order matters: FOURCC before the geometry, geometry before fps.
        with _quiet_opencv():
            cap.set(cv2.CAP_PROP_FOURCC, _MJPG)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
            cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
            # A tiny driver-side queue keeps latency low; unsupported on some
            # backends, in which case the set is a harmless no-op.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

            frame: np.ndarray | None = None
            for _ in range(_WARMUP_FRAMES):
                ok, grabbed = cap.read()
                if ok and grabbed is not None and grabbed.size:
                    frame = grabbed

        if frame is None:
            with contextlib.suppress(Exception):
                cap.release()
            raise CameraError(
                f"Camera {self.index} opened but delivered no frames. Another "
                "application may be holding it, or the OS has not granted camera "
                "permission to this terminal (macOS: System Settings > Privacy & "
                "Security > Camera)."
            )

        # Trust the delivered frame over the reported properties: drivers lie
        # about CAP_PROP_FRAME_* far more often than they lie about pixels.
        height, width = frame.shape[:2]
        self._width = int(width)
        self._height = int(height)

        reported_fps = 0.0
        with contextlib.suppress(Exception):
            reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not (0.0 < reported_fps < 1000.0):
            reported_fps = float(self.requested_fps)
        self._fps = reported_fps

        self._cap = cap
        self._buffer = np.empty((self._height, self._width, 3), dtype=np.uint8)
        self._buffer_usable = True
        self.negotiated_note = self._build_note()

        if self.negotiated_note:
            logger.info("camera %d: %s", self.index, self.negotiated_note)
        else:
            logger.info(
                "camera %d open at %dx%d @ %.1f fps via %s",
                self.index,
                self._width,
                self._height,
                self._fps,
                _backend_name(self.backend),
            )

    def _open_failure_message(self) -> str:
        """Compose an actionable message for a failed :meth:`open`."""
        hint = (
            "macOS: grant camera access to your terminal in System Settings > "
            "Privacy & Security > Camera."
            if sys.platform == "darwin"
            else (
                "Windows: check Settings > Privacy > Camera and close any app "
                "already using the device."
                if sys.platform == "win32"
                else "Linux: check that /dev/video* exists and that your user is in "
                "the 'video' group."
            )
        )
        return (
            f"Could not open camera index {self.index} using "
            f"{_backend_name(self.backend)}. Run 'zoomblur --list-cameras' to see "
            f"which indices work, then pass '--camera N'. {hint}"
        )

    def _build_note(self) -> str | None:
        """Describe the negotiated mode when it differs from the request."""
        parts: list[str] = []
        if (self._width, self._height) != (self.requested_width, self.requested_height):
            parts.append(
                f"resolution {self.requested_width}x{self.requested_height} unavailable, "
                f"using {self._width}x{self._height}"
            )
        if abs(self._fps - float(self.requested_fps)) >= 1.0:
            parts.append(f"fps {self.requested_fps} unavailable, using {self._fps:.0f}")
        if not parts:
            return None
        return "; ".join(parts)

    # -- reading ------------------------------------------------------------ #
    def read(self) -> np.ndarray:
        """Return the next frame as a BGR ``uint8`` array of shape ``(H, W, 3)``.

        A few transient grab failures are retried before giving up, because USB
        cameras drop the occasional frame under load.

        .. warning::
           For speed this reuses one preallocated buffer, so the returned array
           is normally the *same object* every call and its contents are
           overwritten by the next :meth:`read`.  Consume it before reading
           again, or ``.copy()`` it if you need to hold on to it.  (Operations
           that produce a new array -- blurring, compositing -- are unaffected.)

        Raises:
            CameraError: If the source was never opened, or if the device has
                failed :data:`_MAX_CONSECUTIVE_FAILURES` grabs in a row.
        """
        cap = self._cap
        if cap is None:
            raise CameraError(
                f"Camera {self.index} is not open. Call open() (or use the context "
                "manager) before read()."
            )

        for attempt in range(_MAX_CONSECUTIVE_FAILURES):
            try:
                ok, frame = self._grab(cap)
            except Exception as exc:
                ok, frame = False, None
                logger.debug("camera %d grab raised: %s", self.index, exc)

            if ok and frame is not None and frame.size:
                if frame.dtype != np.uint8:
                    frame = frame.astype(np.uint8, copy=False)
                # Switch on the channel count, not on ndim: a GREY/Y8 or IR
                # device can deliver HxWx1, which the old ndim==2 test missed
                # and every downstream validator then rejected -- 60 dropped
                # frames and a PipelineError instead of one clear message.
                channels = 1 if frame.ndim == 2 else frame.shape[2]
                if channels == 1:
                    frame = cv2.cvtColor(
                        frame.reshape(frame.shape[0], frame.shape[1]), cv2.COLOR_GRAY2BGR
                    )
                elif channels == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                elif channels != 3:
                    raise CameraError(
                        f"Camera {self.index} delivered {channels}-channel frames, which "
                        "zoomblur cannot convert to BGR. Pick a different device: run "
                        "'zoomblur --list-cameras' and pass '--camera N'."
                    )
                return frame

            if attempt < _MAX_CONSECUTIVE_FAILURES - 1:
                time.sleep(_RETRY_SLEEP)

        raise CameraError(
            f"Camera disconnected: index {self.index} failed "
            f"{_MAX_CONSECUTIVE_FAILURES} consecutive frame grabs. Reconnect the "
            "device (or close the application that took it) and restart zoomblur."
        )

    def _grab(self, cap: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
        """Grab one frame, reusing the preallocated buffer when OpenCV allows it."""
        if self._buffer_usable and self._buffer is not None:
            try:
                ok, frame = cap.read(self._buffer)
                return bool(ok), frame
            except (TypeError, cv2.error):
                # This OpenCV build does not accept an output array here.
                self._buffer_usable = False
        ok, frame = cap.read()
        return bool(ok), frame

    # -- properties --------------------------------------------------------- #
    @property
    def actual_size(self) -> tuple[int, int]:
        """The negotiated ``(width, height)`` in pixels."""
        return (self._width, self._height)

    @property
    def actual_fps(self) -> float:
        """The negotiated frames per second as reported by the driver."""
        return self._fps

    # -- teardown ----------------------------------------------------------- #
    def close(self) -> None:
        """Release the device.  Safe to call more than once."""
        cap, self._cap = self._cap, None
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()
            logger.debug("camera %d released", self.index)
        self._buffer = None

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown timing
        with contextlib.suppress(Exception):
            self.close()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "open" if self.is_open else "closed"
        return (
            f"CameraSource(index={self.index}, {self._width}x{self._height}"
            f"@{self._fps:.0f}, {state})"
        )
