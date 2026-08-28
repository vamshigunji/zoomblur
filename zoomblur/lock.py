"""Single-instance locking.

Two ZoomBlur processes can each open the virtual camera and each write frames
to it.  Neither errors; the device simply shows whichever process wrote last.
The result is a feed that ignores your controls - you drag the blur slider, the
preview responds, and the conferencing app shows something else entirely -
with nothing anywhere reporting a problem.

A lock makes that state impossible to enter by accident, and names the process
already holding the camera when it does.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import pathlib
from collections.abc import Iterator
from typing import IO

logger = logging.getLogger(__name__)

__all__ = ["LockBusy", "LockUnavailable", "lock_path", "holder_pid", "single_instance"]


class LockBusy(RuntimeError):
    """Raised when another process already holds the lock."""

    def __init__(self, pid: int | None, path: pathlib.Path) -> None:
        self.pid = pid
        self.path = path
        who = f"process {pid}" if pid else "another process"
        super().__init__(
            f"zoomblur is already running ({who}) and holding the virtual "
            f"camera.\nRunning two copies makes the output ignore your "
            f"controls: both write to the same device and the last write wins."
        )


class LockUnavailable(RuntimeError):
    """No advisory locking mechanism exists on this platform."""


def _acquire(handle: "IO[str]") -> None:
    """Take an exclusive non-blocking lock on ``handle``.

    ``fcntl`` does not exist on Windows and ``msvcrt`` does not exist anywhere
    else, so the import has to happen per-platform at call time. Raises
    :class:`LockUnavailable` when neither is present, ``OSError`` when the lock
    is held by someone else.
    """
    try:
        import fcntl
    except ImportError:
        pass
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    try:
        import msvcrt
    except ImportError as exc:  # pragma: no cover - neither platform
        raise LockUnavailable("no advisory locking available") from exc
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)


def _release(handle: "IO[str]") -> None:
    """Drop the lock taken by :func:`_acquire`."""
    try:
        import fcntl
    except ImportError:
        pass
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    try:
        import msvcrt
    except ImportError as exc:  # pragma: no cover - neither platform
        raise LockUnavailable("no advisory locking available") from exc
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def lock_path() -> pathlib.Path:
    """Return the lock file path, honouring ``XDG_RUNTIME_DIR``."""
    base = os.environ.get("XDG_RUNTIME_DIR") or os.environ.get("TMPDIR") or "/tmp"
    return pathlib.Path(base) / "zoomblur.lock"


def holder_pid(path: str | os.PathLike[str] | None = None) -> int | None:
    """Return the PID recorded in the lock file, if it is readable."""
    target = pathlib.Path(path) if path is not None else lock_path()
    try:
        text = target.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    try:
        return int(text)
    except ValueError:
        return None


@contextlib.contextmanager
def single_instance(
    path: str | os.PathLike[str] | None = None,
) -> Iterator[pathlib.Path]:
    """Hold an exclusive lock for the lifetime of the block.

    Uses ``flock``, so the lock is released by the kernel even if the process is
    killed - a stale lock file left by a crash never blocks the next run, which
    a naive PID file would.
    """
    target = pathlib.Path(path) if path is not None else lock_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = open(target, "a+", encoding="utf-8")  # noqa: SIM115 - closed below
    try:
        try:
            _acquire(handle)
        except LockUnavailable:
            # No advisory locking on this platform. Refusing to start would be
            # worse than the race it prevents, so run and say why.
            logger.warning(
                "Advisory file locking is unavailable here, so a second "
                "instance cannot be detected. Two copies both write to the "
                "virtual camera and the last write wins."
            )
            yield target
            return
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise
            raise LockBusy(holder_pid(target), target) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        logger.debug("Holding single-instance lock at %s", target)
        yield target
    finally:
        with contextlib.suppress(OSError, LockUnavailable):
            _release(handle)
        handle.close()
