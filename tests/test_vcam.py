"""Tests for :mod:`zoomblur.vcam` — backend detection, install hints and sinks.

``pyvirtualcam`` is not installed in this environment and no virtual camera
device exists, so every test either exercises the null sink or the pure
detection logic (with the platform probes monkeypatched where needed).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

import zoomblur.vcam as vcam
from zoomblur.vcam import NullSink, VirtualCameraError, VirtualCameraSink, backend_status, install_hint

_STATUS_KEYS = {"available", "backend", "message", "install_url"}


# --------------------------------------------------------------------------- #
# backend_status
# --------------------------------------------------------------------------- #
def test_backend_status_returns_the_documented_shape() -> None:
    status = backend_status()
    assert isinstance(status, dict)
    assert set(status) >= _STATUS_KEYS
    assert isinstance(status["available"], bool)
    assert status["backend"] is None or isinstance(status["backend"], str)
    assert isinstance(status["message"], str) and status["message"].strip()
    assert isinstance(status["install_url"], str)


def test_backend_status_never_raises_and_is_repeatable() -> None:
    first = backend_status()
    second = backend_status()
    assert set(first) == set(second)
    assert first["available"] == second["available"]


def test_backend_status_says_so_when_pyvirtualcam_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vcam, "_module_installed", lambda _name: False)
    status = backend_status()
    assert status["available"] is False
    assert status["backend"] is None
    assert "pyvirtualcam" in status["message"]
    assert status["install_url"]


def test_backend_status_reports_the_platform_backend_when_the_module_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vcam, "_module_installed", lambda _name: True)
    status = backend_status()
    assert set(status) >= _STATUS_KEYS
    assert isinstance(status["available"], bool)
    assert status["message"].strip()


def test_backend_status_does_not_probe_a_device_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed: list[object] = []
    monkeypatch.setattr(vcam, "_probe_open", lambda *a, **k: probed.append(a))
    backend_status()
    assert probed == []


# --------------------------------------------------------------------------- #
# install_hint
# --------------------------------------------------------------------------- #
def test_install_hint_is_actionable() -> None:
    hint = install_hint()
    assert isinstance(hint, str)
    assert hint.strip()
    # It must always tell the user where to go.
    assert "http" in hint


def test_install_hint_mentions_pyvirtualcam_when_the_module_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vcam, "_module_installed", lambda _name: False)
    assert "pyvirtualcam" in install_hint()


def test_install_hint_names_the_right_backend_for_this_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vcam, "_module_installed", lambda _name: True)
    hint = install_hint()
    if sys.platform == "darwin":
        assert "OBS" in hint
        # macOS has two mechanisms and several states, so the hint names
        # whichever one the user must act on rather than a fixed one.
        assert any(
            term in hint
            for term in ("DAL", "CoreMediaIO", "camera extension", "Camera Extensions")
        ), hint
    elif sys.platform == "win32":  # pragma: no cover - not this machine
        assert "OBS" in hint or "DirectShow" in hint
    elif sys.platform.startswith("linux"):  # pragma: no cover - not this machine
        assert "v4l2loopback" in hint
    else:  # pragma: no cover - exotic platform
        assert "pyvirtualcam" in hint


# --------------------------------------------------------------------------- #
# NullSink
# --------------------------------------------------------------------------- #
def test_null_sink_counts_the_frames_it_receives() -> None:
    sink = NullSink(64, 48, 30)
    sink.open()
    assert sink.frames_sent == 0
    for _ in range(7):
        sink.send(np.zeros((48, 64, 3), dtype=np.uint8))
    assert sink.frames_sent == 7
    sink.close()


def test_null_sink_reports_a_device_only_while_open() -> None:
    sink = NullSink(64, 48, 30)
    assert sink.is_open is False
    assert sink.device is None
    sink.open()
    assert sink.is_open is True
    assert sink.device == "null"
    sink.close()
    assert sink.is_open is False
    assert sink.device is None


def test_null_sink_open_and_close_are_idempotent() -> None:
    sink = NullSink(64, 48, 30)
    sink.open()
    sink.open()
    sink.send(np.zeros((48, 64, 3), dtype=np.uint8))
    sink.close()
    sink.close()
    assert sink.is_open is False


def test_null_sink_records_the_last_frame_shape() -> None:
    sink = NullSink(64, 48, 30)
    sink.open()
    sink.send(np.zeros((48, 64, 3), dtype=np.uint8))
    assert sink.last_frame_shape == (48, 64, 3)
    sink.close()


def test_null_sink_works_as_a_context_manager() -> None:
    with NullSink(32, 24, 30) as sink:
        assert sink.is_open is True
        sink.send(np.zeros((24, 32, 3), dtype=np.uint8))
    assert sink.is_open is False
    assert sink.frames_sent == 1


def test_null_sink_paces_itself_without_a_backend() -> None:
    """--dry-run benchmarks are only meaningful if the null sink really paces.

    Previously this test called the methods and asserted nothing, so it passed
    whether or not ``sleep_until_next_frame`` did anything at all.
    """
    fps = 120
    sink = NullSink(32, 24, fps)
    sink.open()
    sink.send(np.zeros((24, 32, 3), dtype=np.uint8))

    start = time.perf_counter()
    for _ in range(3):
        sink.sleep_until_next_frame()
    elapsed = time.perf_counter() - start
    sink.close()

    # Three frames at 120fps is 25ms. Assert it actually waited, with a wide
    # lower bound so a loaded machine cannot make this flaky.
    assert elapsed >= 2 / fps, f"did not pace: {elapsed*1000:.1f}ms for 3 frames"
    assert sink.frames_sent == 1


def test_null_sink_skips_the_geometry_check_the_real_sink_enforces() -> None:
    """A deliberate difference, and the reason tests need StrictSink.

    NullSink accepts any shape so --dry-run never fails on geometry. That makes
    it unfit for asserting anything about frame size - a mismatch that would
    break a real virtual camera passes here silently.
    """
    sink = NullSink(32, 24, 30)
    sink.open()
    sink.send(np.zeros((999, 7, 3), dtype=np.uint8))  # nothing like 32x24
    assert sink.frames_sent == 1
    sink.close()


def test_null_sink_is_a_drop_in_for_the_real_sink() -> None:
    assert issubclass(NullSink, VirtualCameraSink)
    sink = NullSink(32, 24, 30)
    for name in ("open", "send", "sleep_until_next_frame", "close", "device"):
        assert hasattr(sink, name)


# --------------------------------------------------------------------------- #
# VirtualCameraSink
# --------------------------------------------------------------------------- #
def test_sink_rejects_impossible_geometry() -> None:
    with pytest.raises(ValueError):
        VirtualCameraSink(0, 480, 30)
    with pytest.raises(ValueError):
        VirtualCameraSink(640, 480, 0)


def test_sink_rejects_an_unknown_pixel_format() -> None:
    with pytest.raises(ValueError):
        VirtualCameraSink(640, 480, 30, fmt="YUV420")


def test_send_before_open_raises_virtual_camera_error() -> None:
    sink = VirtualCameraSink(64, 48, 30)
    with pytest.raises(VirtualCameraError):
        sink.send(np.zeros((48, 64, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((48, 64), dtype=np.uint8),  # missing the channel axis
        np.zeros((48, 64, 4), dtype=np.uint8),  # four channels
        np.zeros((48, 64, 3), dtype=np.float32),  # wrong dtype
        np.zeros((10, 10, 3), dtype=np.uint8),  # wrong size
        "not an array",
    ],
)
def test_send_validates_the_frame(bad: object) -> None:
    sink = VirtualCameraSink(64, 48, 30)
    # Pretend a device is attached so validation, not the open check, fires.
    sink._cam = object()
    try:
        with pytest.raises(ValueError):
            sink.send(bad)  # type: ignore[arg-type]
    finally:
        sink._cam = None


def test_opening_without_a_backend_raises_with_the_install_hint() -> None:
    sink = VirtualCameraSink(64, 48, 30)
    if backend_status()["available"]:  # pragma: no cover - a real device exists
        pytest.skip("this machine has a working virtual camera backend")
    with pytest.raises(VirtualCameraError) as excinfo:
        sink.open()
    message = str(excinfo.value)
    assert message.strip()
    assert "pyvirtualcam" in message or "http" in message


def test_close_before_open_is_harmless() -> None:
    sink = VirtualCameraSink(64, 48, 30)
    sink.close()
    sink.close()
    assert sink.is_open is False
    assert sink.device is None


# --------------------------------------------------------------------------- #
# macOS camera extension detection
#
# OBS 29+ on macOS 12.3+ publishes its virtual camera through a CoreMediaIO
# *camera extension*, not the legacy DAL plug-in. Detection that only looked in
# /Library/CoreMediaIO/Plug-Ins/DAL reported "no backend" on a fully working
# setup, so these pin every state of the newer mechanism.
# --------------------------------------------------------------------------- #


def _no_dal(monkeypatch):
    monkeypatch.setattr(vcam, "_macos_dal_plugins", lambda: [])


def test_macos_status_accepts_activated_camera_extension(monkeypatch):
    _no_dal(monkeypatch)
    monkeypatch.setattr(
        vcam,
        "_macos_camera_extension",
        lambda: ("com.obsproject.obs-studio.mac-camera-extension", "activated_enabled"),
    )
    status = vcam._macos_status()
    assert status["available"] is True
    assert status["backend"] == "obs-camera-extension"


@pytest.mark.parametrize(
    "state",
    ["activated_waiting_for_user", "activated_waiting_for_user_approval"],
)
def test_macos_status_rejects_extension_awaiting_user_approval(monkeypatch, state):
    """macOS stages the extension before the user approves it.

    Reporting this state as available advertises a backend that no application
    can see, which is worse than reporting none at all: the user gets no
    instruction and Zoom simply never lists the camera.
    """
    _no_dal(monkeypatch)
    monkeypatch.setattr(
        vcam,
        "_macos_camera_extension",
        lambda: ("com.obsproject.obs-studio.mac-camera-extension", state),
    )
    status = vcam._macos_status()
    assert status["available"] is False
    assert "Login Items" in status["message"]
    assert "approve" in status["message"].lower()


def test_macos_status_rejects_disabled_camera_extension(monkeypatch):
    _no_dal(monkeypatch)
    monkeypatch.setattr(
        vcam,
        "_macos_camera_extension",
        lambda: ("com.obsproject.obs-studio.mac-camera-extension", "activated_disabled"),
    )
    status = vcam._macos_status()
    assert status["available"] is False
    assert "System Settings" in status["message"]


def test_macos_status_points_at_obs_when_extension_bundled_but_never_activated(
    monkeypatch, tmp_path
):
    _no_dal(monkeypatch)
    monkeypatch.setattr(vcam, "_macos_camera_extension", lambda: None)
    bundled = tmp_path / "obs.systemextension"
    bundled.mkdir()
    monkeypatch.setattr(vcam, "_MACOS_OBS_BUNDLED_EXTENSION", str(bundled))
    status = vcam._macos_status()
    assert status["available"] is False
    assert "Start Virtual Camera" in status["message"]
    assert "Camera Extensions" in status["message"]


def test_macos_status_still_accepts_legacy_dal_plugin(monkeypatch):
    monkeypatch.setattr(vcam, "_macos_camera_extension", lambda: None)
    monkeypatch.setattr(
        vcam,
        "_macos_dal_plugins",
        lambda: ["/Library/CoreMediaIO/Plug-Ins/DAL/obs-mac-virtualcam.plugin"],
    )
    status = vcam._macos_status()
    assert status["available"] is True
    assert status["backend"] == "obs"


def test_macos_camera_extension_survives_unreadable_db(monkeypatch, tmp_path):
    monkeypatch.setattr(vcam, "_MACOS_SYSEXT_DB", str(tmp_path / "missing.plist"))
    monkeypatch.setattr(vcam, "_MACOS_SYSEXT_DIR", str(tmp_path / "missing"))
    assert vcam._macos_camera_extension() is None


def test_macos_camera_extension_reads_the_system_plist(monkeypatch, tmp_path):
    import plistlib

    db = tmp_path / "db.plist"
    db.write_bytes(
        plistlib.dumps(
            {
                "extensions": [
                    {"identifier": "io.tailscale.ipn.macsys.network-extension",
                     "state": "activated_enabled"},
                    {"identifier": "com.obsproject.obs-studio.mac-camera-extension",
                     "state": "activated_enabled"},
                ]
            }
        )
    )
    monkeypatch.setattr(vcam, "_MACOS_SYSEXT_DB", str(db))
    found = vcam._macos_camera_extension()
    assert found is not None
    assert found[0] == "com.obsproject.obs-studio.mac-camera-extension"
    assert found[1] == "activated_enabled"
