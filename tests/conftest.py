"""Shared pytest fixtures and hardware-free fakes for the ZoomBlur suite.

The whole suite must run on a machine with **no camera, no virtual-camera
backend and no mediapipe** — only ``numpy``, ``cv2`` and ``pytest``.  Anything
that would otherwise touch hardware is replaced by one of the fakes below.
"""

from __future__ import annotations

import logging
import pathlib
import sys
from typing import Any, Iterator

import numpy as np
import pytest

# Make the project importable when pytest is invoked from anywhere.
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# --------------------------------------------------------------------------- #
# frame helpers
# --------------------------------------------------------------------------- #
def make_frame(width: int = 96, height: int = 64, seed: int = 0) -> np.ndarray:
    """Return a deterministic, high-variance BGR frame."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def make_gradient_frame(width: int = 96, height: int = 64) -> np.ndarray:
    """Return a smooth BGR gradient (useful when noise would swamp a signal)."""
    xs = np.linspace(0, 255, width, dtype=np.float32)
    ys = np.linspace(0, 255, height, dtype=np.float32)
    plane = (xs[None, :] + ys[:, None]) * 0.5
    return np.repeat(plane[:, :, None], 3, axis=2).astype(np.uint8)


# --------------------------------------------------------------------------- #
# pipeline collaborators
# --------------------------------------------------------------------------- #
class FakeSource:
    """A :class:`zoomblur.capture.CameraSource` stand-in fed by numpy.

    ``fail_at`` makes :meth:`read` raise ``fail_with`` (default
    ``CameraError``) once that many frames have been served, which is how the
    suite exercises a mid-run camera disconnect.
    """

    def __init__(
        self,
        width: int = 96,
        height: int = 64,
        *,
        fail_at: int | None = None,
        fail_with: BaseException | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fail_at = fail_at
        self.fail_with = fail_with
        self.reads = 0
        self.opens = 0
        self.closes = 0
        self.negotiated_note: str | None = None

    @property
    def actual_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def actual_fps(self) -> float:
        return 30.0

    def open(self) -> None:
        self.opens += 1

    def read(self) -> np.ndarray:
        if self.fail_at is not None and self.reads >= self.fail_at:
            exc = self.fail_with
            if exc is None:
                from zoomblur.capture import CameraError

                exc = CameraError("fake camera was unplugged")
            raise exc
        self.reads += 1
        # Vary the content per frame so temporal smoothing has something to do.
        return make_frame(self.width, self.height, seed=self.reads)

    def close(self) -> None:
        self.closes += 1

    def __enter__(self) -> "FakeSource":
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class FakeSink:
    """A recording sink: keeps every frame it is handed and never sleeps."""

    def __init__(self, *, fail_at: int | None = None, fail_with: BaseException | None = None) -> None:
        self.frames: list[np.ndarray] = []
        self.opens = 0
        self.closes = 0
        self.sleeps = 0
        self.fail_at = fail_at
        self.fail_with = fail_with

    @property
    def device(self) -> str | None:
        return "fake"

    def open(self) -> None:
        self.opens += 1

    def send(self, frame_bgr: np.ndarray) -> None:
        if self.fail_at is not None and len(self.frames) >= self.fail_at and self.fail_with is not None:
            raise self.fail_with
        self.frames.append(np.array(frame_bgr, copy=True))

    def sleep_until_next_frame(self) -> None:
        self.sleeps += 1

    def close(self) -> None:
        self.closes += 1


class CountingSegmenter:
    """A segmenter that records how often it was asked for a mask."""

    name = "counting-fake"

    def __init__(self, value: float = 1.0) -> None:
        self.calls = 0
        self.closes = 0
        self.value = float(value)
        self.last_frame_shape: tuple[int, ...] | None = None

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.last_frame_shape = tuple(frame_bgr.shape)
        height, width = frame_bgr.shape[:2]
        return np.full((height, width), self.value, dtype=np.float32)

    def close(self) -> None:
        self.closes += 1


class FakeHandTracker:
    """A :class:`zoomblur.hands.HandTracker` stand-in.

    ``raises`` makes every :meth:`track` call fail, which is how the suite
    proves a broken tracker cannot stop the camera.  ``writes`` makes every
    :meth:`track` call mutate the frame it was handed, which is how the suite
    proves the pipeline -- not tracker discipline -- keeps the outgoing feed
    clean: real trackers never do this, but the promise has to hold even if
    one did.
    """

    name = "fake"

    def __init__(
        self,
        hands: tuple = (),
        *,
        raises: BaseException | None = None,
        writes: bool = False,
    ) -> None:
        self.hands = hands
        self.raises = raises
        self.writes = writes
        self.calls = 0
        self.closes = 0
        self.frames: list[Any] = []

    def track(self, frame_bgr: np.ndarray) -> tuple:
        self.calls += 1
        self.frames.append(frame_bgr)
        if self.writes:
            frame_bgr[0, 0] = 255
        if self.raises is not None:
            raise self.raises
        return self.hands

    def close(self) -> None:
        self.closes += 1


class FakeFaceTracker:
    """A :class:`zoomblur.faces.FaceTracker` stand-in.

    ``raises`` makes every :meth:`track` call fail, which is how the suite
    proves a broken tracker cannot stop the camera.
    """

    name = "fake"

    def __init__(self, pose: Any = None, *, raises: BaseException | None = None) -> None:
        self.pose = pose
        self.raises = raises
        self.calls = 0
        self.closes = 0

    def track(self, frame_bgr: np.ndarray) -> Any:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return self.pose

    def close(self) -> None:
        self.closes += 1


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def frame() -> np.ndarray:
    """A 96x64 deterministic BGR noise frame."""
    return make_frame()


@pytest.fixture
def isolated_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Point ``config_path()`` at a throwaway directory for the whole test."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return tmp_path / "xdg" / "zoomblur" / "config.json"


@pytest.fixture(autouse=True)
def quiet_logging() -> Iterator[None]:
    """Keep the expected warnings (null segmenter, missing backends) off stderr."""
    logger = logging.getLogger("zoomblur")
    previous = logger.level
    logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        logger.setLevel(previous)


@pytest.fixture
def fake_camera(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Replace ``zoomblur.capture.CameraSource`` with a hardware-free fake.

    Returns a list that receives every instance the code under test builds.
    """
    import zoomblur.capture as capture

    built: list[Any] = []

    class PatchedCameraSource(FakeSource):
        def __init__(
            self,
            index: int = 0,
            width: int = 1280,
            height: int = 720,
            fps: int = 30,
            backend: int | None = None,
        ) -> None:
            super().__init__(width, height)
            self.index = index
            self.fps = fps
            self.backend = backend
            built.append(self)

    monkeypatch.setattr(capture, "CameraSource", PatchedCameraSource)
    return built


class StrictSink(FakeSink):
    """A recording sink that enforces geometry the way the real one does.

    ``FakeSink`` and ``NullSink`` accept an array of any shape, so no test using
    them can observe a frame-geometry mismatch - the one invariant the real
    ``VirtualCameraSink`` enforces on every send. That blind spot let a fix for
    a live outage reintroduce the outage: frames were conformed to the
    *requested* size while the sink had been opened at the size the camera
    actually negotiated, and every send failed.

    Use this wherever a test cares that what the pipeline emits is something a
    real virtual camera would accept.
    """

    def __init__(self, width: int, height: int, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.width = int(width)
        self.height = int(height)

    def send(self, frame_bgr: np.ndarray) -> None:
        height, width = frame_bgr.shape[:2]
        if (width, height) != (self.width, self.height):
            raise ValueError(
                f"frame size {width}x{height} does not match the virtual "
                f"camera size {self.width}x{self.height}"
            )
        super().send(frame_bgr)


@pytest.fixture(autouse=True)
def _isolated_runtime_dir(tmp_path_factory, monkeypatch):
    """Give every test its own single-instance lock directory.

    ``_instance_guard`` takes a real ``flock`` on a path derived from
    ``XDG_RUNTIME_DIR``/``TMPDIR``. Without isolation the suite shares that file
    with the user's actually-running zoomblur, so the CLI tests fail while the
    app is open, cannot run under pytest-xdist, and cannot run twice at once.
    """
    # A directory of its own, not tmp_path: tests that assert on the contents
    # of their tmp_path must not see a lock file appear inside it.
    lock_dir = tmp_path_factory.mktemp("zoomblur-runtime")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(lock_dir))
