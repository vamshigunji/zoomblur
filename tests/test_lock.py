"""Single-instance locking.

Three ZoomBlur processes once ran at the same time, all writing to the same
virtual camera. Nothing errored; the blur slider simply stopped having any
visible effect, because whichever process wrote last won each frame.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from zoomblur.lock import LockBusy, holder_pid, lock_path, single_instance


def test_lock_records_the_holding_pid(tmp_path) -> None:
    target = tmp_path / "zoomblur.lock"
    with single_instance(target):
        assert holder_pid(target) == os.getpid()


def test_lock_path_honours_xdg_runtime_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert lock_path().parent == tmp_path


def test_holder_pid_is_none_when_absent_or_garbage(tmp_path) -> None:
    assert holder_pid(tmp_path / "missing.lock") is None
    junk = tmp_path / "junk.lock"
    junk.write_text("not a pid", encoding="utf-8")
    assert holder_pid(junk) is None


def test_lock_is_released_on_exit(tmp_path) -> None:
    target = tmp_path / "zoomblur.lock"
    with single_instance(target):
        pass
    with single_instance(target):  # must not raise
        pass


def test_a_second_process_is_refused_and_told_who_holds_it(tmp_path) -> None:
    """flock is per-process, so a real second process is required here."""
    target = tmp_path / "zoomblur.lock"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import time
                from zoomblur.lock import single_instance
                with single_instance({str(target)!r}):
                    print("held", flush=True)
                    time.sleep(30)
                """
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(LockBusy) as caught:
            with single_instance(target):
                pass
        assert caught.value.pid == holder.pid
        assert "already running" in str(caught.value)
        assert "last write wins" in str(caught.value)
    finally:
        holder.kill()
        holder.wait(timeout=10)


def test_a_stale_lock_file_does_not_block_the_next_run(tmp_path) -> None:
    """A crash leaves the file behind; the kernel drops the lock regardless."""
    target = tmp_path / "zoomblur.lock"
    target.write_text("999999", encoding="utf-8")
    with single_instance(target):
        assert holder_pid(target) == os.getpid()


def test_locking_degrades_to_a_warning_when_unavailable(monkeypatch, tmp_path, caplog) -> None:
    """Neither fcntl nor msvcrt: run anyway rather than refusing to start.

    Refusing to launch on a platform with no advisory locking would be a worse
    failure than the race the lock prevents.
    """
    import logging

    import zoomblur.lock as lock_module

    def no_locking(_handle: object) -> None:
        raise lock_module.LockUnavailable("no advisory locking available")

    monkeypatch.setattr(lock_module, "_acquire", no_locking)
    monkeypatch.setattr(lock_module, "_release", no_locking)

    target = tmp_path / "zoomblur.lock"
    with caplog.at_level(logging.WARNING, logger="zoomblur.lock"):
        with single_instance(target):
            pass

    assert any("locking is unavailable" in r.getMessage() for r in caplog.records)


def test_acquire_and_release_round_trip_on_this_platform(tmp_path) -> None:
    """Whichever primitive this OS provides must actually work."""
    from zoomblur.lock import _acquire, _release

    target = tmp_path / "rt.lock"
    with open(target, "a+", encoding="utf-8") as handle:
        _acquire(handle)
        _release(handle)
