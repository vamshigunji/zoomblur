"""Tests for :mod:`zoomblur.capture` — device enumeration and frame normalisation.

No camera is opened anywhere here: ``list_cameras`` gets a monkeypatched probe,
and ``CameraSource.read`` gets a fake ``cv2.VideoCapture`` stand-in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import zoomblur.capture as capture
from zoomblur.capture import CameraError, CameraInfo, CameraSource, list_cameras


# --------------------------------------------------------------------------- #
# list_cameras
# --------------------------------------------------------------------------- #
def test_device_names_follow_the_index_not_the_probe_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera that failed to probe must not shift every later NAME.

    The classic case: the built-in camera at index 0 is already held by Zoom, so
    only index 1 answers.  Pairing the one result with the first OS name printed
    "1  FaceTime HD Camera" — and INDEX is exactly what the user then feeds to
    ``--camera N``.
    """
    monkeypatch.setattr(
        capture,
        "_probe",
        lambda index, backend: (
            CameraInfo(index=index, name=f"Camera {index}", backend="AVFOUNDATION")
            if index == 1
            else None
        ),
    )
    monkeypatch.setattr(
        capture, "_os_device_names", lambda: ["FaceTime HD Camera", "Logitech C920"]
    )

    found = list_cameras(max_index=3)
    assert [(info.index, info.name) for info in found] == [(1, "Logitech C920")]


def test_device_names_fall_back_when_the_index_is_out_of_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """More probed indices than OS names: keep the probe's own label."""
    monkeypatch.setattr(
        capture,
        "_probe",
        lambda index, backend: CameraInfo(
            index=index, name=f"probe {index}", backend="AVFOUNDATION"
        ),
    )
    monkeypatch.setattr(capture, "_os_device_names", lambda: ["Built-in"])

    found = list_cameras(max_index=1)
    assert [(info.index, info.name) for info in found] == [(0, "Built-in"), (1, "probe 1")]


# --------------------------------------------------------------------------- #
# read() frame normalisation
# --------------------------------------------------------------------------- #
class _FakeCapture:
    """Minimal ``cv2.VideoCapture`` stand-in that always yields ``frame``."""

    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV API
        return True

    def read(self, _dst: Any = None) -> tuple[bool, np.ndarray]:
        return True, self._frame

    def release(self) -> None:
        pass


def _source_reading(frame: np.ndarray) -> CameraSource:
    source = CameraSource(0)
    source._cap = _FakeCapture(frame)  # type: ignore[assignment]
    source._buffer_usable = False
    return source


@pytest.mark.parametrize(
    "shape",
    [(8, 12), (8, 12, 1)],
    ids=["HxW", "HxWx1"],
)
def test_single_channel_frames_are_converted_to_bgr(shape: tuple[int, ...]) -> None:
    """A GREY/Y8 or IR device may deliver either layout.

    The 3-D form used to fall straight through the ``ndim == 2`` test, so every
    downstream validator rejected it: 60 dropped frames and a ``PipelineError``
    where one conversion would have done.
    """
    frame = np.full(shape, 7, dtype=np.uint8)
    out = _source_reading(frame).read()
    assert out.shape == (8, 12, 3)
    assert out.dtype == np.uint8
    assert int(out[0, 0, 0]) == 7


def test_bgra_frames_are_converted_to_bgr() -> None:
    out = _source_reading(np.zeros((8, 12, 4), dtype=np.uint8)).read()
    assert out.shape == (8, 12, 3)


def test_an_unconvertible_channel_count_fails_fast_and_actionably() -> None:
    """Better one CameraError than 60 dropped frames and a PipelineError."""
    source = _source_reading(np.zeros((8, 12, 2), dtype=np.uint8))
    with pytest.raises(CameraError) as excinfo:
        source.read()
    assert "2-channel" in str(excinfo.value)
    assert "--list-cameras" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# open() / close()
# --------------------------------------------------------------------------- #
def test_reopening_after_the_device_died_releases_the_stale_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``is_open`` is False once the device is unplugged, so open() falls through.

    Without an explicit release the old capture was dropped on the floor and the
    fd/AVFoundation session went away only whenever the refcount happened to hit
    zero.
    """
    released: list[str] = []

    class DeadCapture(_FakeCapture):
        def isOpened(self) -> bool:  # noqa: N802
            return False

        def release(self) -> None:
            released.append("dead")

    source = CameraSource(0)
    source._cap = DeadCapture(np.zeros((4, 4, 3), np.uint8))  # type: ignore[assignment]

    # Make the fresh VideoCapture refuse to open, so open() bails out right
    # after the cleanup we are actually testing.
    class NeverOpens(DeadCapture):
        pass

    monkeypatch.setattr(
        capture.cv2, "VideoCapture", lambda *_a, **_k: NeverOpens(np.zeros((0,), np.uint8))
    )
    with pytest.raises(CameraError):
        source.open()
    assert released[0] == "dead"
