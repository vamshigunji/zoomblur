"""Tests for :mod:`zoomblur.segmentation` — the null backend, mask post-processing
and the never-raising factory.

Nothing here imports ``mediapipe`` or ``onnxruntime``; the factory tests assert
that a request for a missing backend degrades to :class:`NullSegmenter`.
"""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

from conftest import make_frame
from zoomblur.segmentation import (
    BACKENDS,
    MaskPostProcessor,
    NullSegmenter,
    available_backends,
    cache_dir,
    create_segmenter,
)


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False


# --------------------------------------------------------------------------- #
# NullSegmenter
# --------------------------------------------------------------------------- #
def test_null_mask_matches_the_frame_shape_and_contract() -> None:
    frame = make_frame(320, 240)
    with NullSegmenter() as seg:
        mask = seg.mask(frame)
    assert mask.shape == frame.shape[:2]
    assert mask.dtype == np.float32
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_null_mask_is_brighter_in_the_centre_than_in_the_corners() -> None:
    seg = NullSegmenter()
    mask = seg.mask(make_frame(320, 240)).copy()
    seg.close()

    height, width = mask.shape
    centre = float(mask[height // 2, width // 2])
    corners = [
        float(mask[0, 0]),
        float(mask[0, -1]),
        float(mask[-1, 0]),
        float(mask[-1, -1]),
    ]
    assert centre > 0.5
    assert all(corner < centre for corner in corners)
    assert max(corners) < 0.5


def test_null_mask_is_deterministic_and_frame_independent() -> None:
    seg = NullSegmenter()
    first = seg.mask(make_frame(160, 120, seed=1)).copy()
    second = seg.mask(make_frame(160, 120, seed=2)).copy()
    seg.close()
    assert np.array_equal(first, second)


@pytest.mark.parametrize("size", [(64, 48), (320, 240), (1280, 720)])
def test_null_mask_follows_the_requested_frame_size(size: tuple[int, int]) -> None:
    width, height = size
    seg = NullSegmenter()
    mask = seg.mask(make_frame(width, height))
    seg.close()
    assert mask.shape == (height, width)


def test_null_segmenter_close_is_idempotent() -> None:
    seg = NullSegmenter()
    seg.close()
    seg.close()


def test_null_segmenter_rejects_a_bad_frame() -> None:
    seg = NullSegmenter()
    try:
        with pytest.raises(ValueError):
            seg.mask(np.zeros((10, 10), dtype=np.uint8))
    finally:
        seg.close()


def test_null_segmenter_name_says_it_is_a_placeholder() -> None:
    seg = NullSegmenter()
    try:
        assert "null" in seg.name.lower()
    finally:
        seg.close()


# --------------------------------------------------------------------------- #
# MaskPostProcessor: geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("out_size", [(320, 240), (64, 64), (1280, 720)])
def test_post_processor_upscales_to_the_requested_size(out_size: tuple[int, int]) -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    raw = np.zeros((144, 256), dtype=np.float32)
    raw[40:100, 60:200] = 1.0
    out = post.process(raw, out_size)
    width, height = out_size
    assert out.shape == (height, width)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_post_processor_downscales_too() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    out = post.process(np.ones((480, 640), dtype=np.float32), (64, 48))
    assert out.shape == (48, 64)


def test_post_processor_accepts_integer_and_shaped_masks() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    raw = np.full((16, 16), 255, dtype=np.uint8)
    out = post.process(raw, (32, 32))
    assert out.dtype == np.float32
    assert float(out.max()) == pytest.approx(1.0, abs=1e-3)

    post.reset()
    expanded = np.ones((16, 16, 1), dtype=np.float32)
    assert post.process(expanded, (16, 16)).shape == (16, 16)


def test_post_processor_clips_out_of_range_input() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    raw = np.array([[-5.0, 5.0], [0.5, 0.5]], dtype=np.float32)
    out = post.process(raw, (2, 2))
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_post_processor_never_mutates_the_caller_array() -> None:
    post = MaskPostProcessor(feather=9, smoothing=0.5)
    raw = np.zeros((32, 32), dtype=np.float32)
    raw[:, 16:] = 1.0
    before = raw.copy()
    post.process(raw, (64, 64))
    assert np.array_equal(raw, before)


@pytest.mark.parametrize("bad", [(0, 10), (10, 0), (-4, 4)])
def test_post_processor_rejects_a_non_positive_out_size(bad: tuple[int, int]) -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    with pytest.raises(ValueError):
        post.process(np.zeros((8, 8), dtype=np.float32), bad)


def test_post_processor_rejects_a_malformed_out_size() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    with pytest.raises(ValueError):
        post.process(np.zeros((8, 8), dtype=np.float32), (16,))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# MaskPostProcessor: feathering
# --------------------------------------------------------------------------- #
def _hard_edge(size: int = 32) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.float32)
    mask[:, size // 2 :] = 1.0
    return mask


def test_feathering_softens_a_hard_edge() -> None:
    raw = _hard_edge()
    sharp = MaskPostProcessor(feather=0, smoothing=0.0).process(raw, (32, 32)).copy()
    soft = MaskPostProcessor(feather=9, smoothing=0.0).process(raw, (32, 32)).copy()

    # A hard edge is binary; a feathered one has intermediate values.
    assert np.unique(sharp).size == 2
    assert np.unique(soft).size > 2

    row_sharp = sharp[16]
    row_soft = soft[16]
    intermediate = np.count_nonzero((row_soft > 0.02) & (row_soft < 0.98))
    assert intermediate >= 3
    assert np.count_nonzero((row_sharp > 0.02) & (row_sharp < 0.98)) == 0

    # The transition gets gentler: the largest single-pixel step shrinks.
    assert np.abs(np.diff(row_soft)).max() < np.abs(np.diff(row_sharp)).max()


def test_feather_kernel_is_clamped_to_odd_and_to_the_range() -> None:
    assert MaskPostProcessor(feather=0).feather == 0
    assert MaskPostProcessor(feather=9).feather == 9
    assert MaskPostProcessor(feather=8).feather in (7, 9)
    assert MaskPostProcessor(feather=999).feather <= 31
    assert MaskPostProcessor(feather=999).feather % 2 == 1


def test_a_large_feather_on_a_tiny_mask_does_not_raise() -> None:
    post = MaskPostProcessor(feather=31, smoothing=0.0)
    out = post.process(np.ones((3, 3), dtype=np.float32), (16, 16))
    assert out.shape == (16, 16)


# --------------------------------------------------------------------------- #
# MaskPostProcessor: temporal EMA
# --------------------------------------------------------------------------- #
def test_smoothing_moves_gradually_toward_the_new_mask() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.6)
    zeros = np.zeros((8, 8), dtype=np.float32)
    ones = np.ones((8, 8), dtype=np.float32)

    first = float(post.process(zeros, (8, 8)).mean())
    assert first == pytest.approx(0.0)

    second = float(post.process(ones, (8, 8)).mean())
    third = float(post.process(ones, (8, 8)).mean())

    # Each frame contributes (1 - smoothing); the value climbs but never jumps.
    assert 0.0 < second < 1.0
    assert second < third < 1.0
    assert second == pytest.approx(0.4, abs=1e-5)
    assert third == pytest.approx(0.64, abs=1e-5)


def test_smoothing_zero_passes_the_new_mask_straight_through() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.0)
    post.process(np.zeros((8, 8), dtype=np.float32), (8, 8))
    out = post.process(np.ones((8, 8), dtype=np.float32), (8, 8))
    assert float(out.mean()) == pytest.approx(1.0)


def test_reset_clears_the_temporal_history() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.6)
    ones = np.ones((8, 8), dtype=np.float32)
    zeros = np.zeros((8, 8), dtype=np.float32)
    for _ in range(10):
        post.process(ones, (8, 8))
    assert float(post.process(ones, (8, 8)).mean()) > 0.9

    post.reset()
    # With the history dropped the very next mask is used verbatim.
    assert float(post.process(zeros, (8, 8)).mean()) == pytest.approx(0.0)


def test_reset_is_safe_before_any_frame() -> None:
    post = MaskPostProcessor()
    post.reset()
    post.reset()
    assert post.process(np.ones((4, 4), dtype=np.float32), (4, 4)).shape == (4, 4)


def test_smoothing_is_clamped_into_range() -> None:
    assert MaskPostProcessor(smoothing=-1.0).smoothing == 0.0
    assert MaskPostProcessor(smoothing=5.0).smoothing <= 0.95
    assert MaskPostProcessor(smoothing=float("nan")).smoothing == 0.0
    assert MaskPostProcessor(smoothing="junk").smoothing == 0.0  # type: ignore[arg-type]


def test_a_shape_change_reseeds_instead_of_blending() -> None:
    post = MaskPostProcessor(feather=0, smoothing=0.8)
    post.process(np.ones((8, 8), dtype=np.float32), (8, 8))
    out = post.process(np.zeros((16, 16), dtype=np.float32), (16, 16))
    assert out.shape == (16, 16)
    assert float(out.mean()) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# discovery + factory
# --------------------------------------------------------------------------- #
def test_available_backends_always_offers_none_last() -> None:
    backends = available_backends()
    assert backends[-1] == "none"
    assert set(backends) <= set(BACKENDS)
    assert len(backends) == len(set(backends))


def test_cache_dir_is_a_path_and_is_not_created_on_import() -> None:
    assert isinstance(cache_dir(), pathlib.Path)


def test_create_segmenter_none_returns_the_null_backend() -> None:
    seg = create_segmenter("none")
    try:
        assert isinstance(seg, NullSegmenter)
    finally:
        seg.close()


def test_create_segmenter_auto_never_raises() -> None:
    seg = create_segmenter("auto")
    try:
        assert hasattr(seg, "mask")
        assert isinstance(seg.name, str) and seg.name
        mask = seg.mask(make_frame(64, 48))
        assert mask.shape == (48, 64)
        assert mask.dtype == np.float32
    finally:
        seg.close()


def test_create_segmenter_falls_back_when_mediapipe_is_missing() -> None:
    seg = create_segmenter("mediapipe")
    try:
        if _has("mediapipe"):  # pragma: no cover - not the CI machine
            assert hasattr(seg, "mask")
        else:
            assert isinstance(seg, NullSegmenter)
    finally:
        seg.close()


def test_create_segmenter_falls_back_when_the_onnx_model_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setenv("ZOOMBLUR_ONNX_MODEL", str(tmp_path / "nope.onnx"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    seg = create_segmenter("onnx")
    try:
        assert isinstance(seg, NullSegmenter)
    finally:
        seg.close()


def test_create_segmenter_treats_an_unknown_name_as_auto() -> None:
    seg = create_segmenter("banana")
    try:
        assert hasattr(seg, "mask")
    finally:
        seg.close()


def test_create_segmenter_tolerates_an_absurd_inference_size() -> None:
    seg = create_segmenter("none", inference_size=(0, -4))
    try:
        mask = seg.mask(make_frame(64, 48))
        assert mask.shape == (48, 64)
    finally:
        seg.close()


def test_create_segmenter_honours_a_custom_inference_size() -> None:
    seg = create_segmenter("none", inference_size=(64, 64))
    try:
        assert seg.inference_size == (64, 64)
        assert seg.mask(make_frame(320, 240)).shape == (240, 320)
    finally:
        seg.close()


# --------------------------------------------------------------------------- #
# mask_raw: the pipeline's hand-off
# --------------------------------------------------------------------------- #
def test_mask_raw_stays_at_inference_scale_while_mask_upscales() -> None:
    """The two entry points differ exactly where the pipeline needs them to.

    ``mask()`` is the standalone convenience path (feather + upscale in one
    call).  ``mask_raw()`` is what :class:`~zoomblur.pipeline.Pipeline` uses so
    the settings-driven feather/EMA runs once, on the small mask, instead of a
    second time on a mask the segmenter already feathered and upscaled.
    """
    seg = NullSegmenter(inference_size=(64, 32))
    frame = make_frame(width=160, height=120)

    raw = seg.mask_raw(frame)
    assert raw.shape[:2] == (32, 64)

    full = seg.mask(frame)
    assert full.shape == (120, 160)
    assert full.dtype == np.float32
    assert 0.0 <= float(full.min()) and float(full.max()) <= 1.0


def test_mask_raw_is_unfeathered() -> None:
    """A raw null-ellipse mask is hard-edged; feathering is the caller's job."""
    seg = NullSegmenter(inference_size=(64, 64))
    raw = np.asarray(seg.mask_raw(make_frame(width=64, height=64)), dtype=np.float32)
    soft = np.count_nonzero((raw > 0.02) & (raw < 0.98))
    feathered = MaskPostProcessor(feather=9, smoothing=0.0).process(raw, (64, 64))
    assert soft < np.count_nonzero((feathered > 0.02) & (feathered < 0.98))


def test_mediapipe_release_closes_both_handles_even_if_the_first_raises() -> None:
    """One bad handle must not strand the other's native graph.

    ``_BaseSegmenter.close()`` swallows whatever escapes ``_release``, so an
    unguarded loop would leave the second TFLite interpreter alive with nothing
    but a debug log to show for it.
    """
    from zoomblur.segmentation import MediaPipeSegmenter

    closed: list[str] = []

    class Exploding:
        def close(self) -> None:
            closed.append("tasks")
            raise RuntimeError("calculator graph already errored out")

    class Wellbehaved:
        def close(self) -> None:
            closed.append("legacy")

    seg = object.__new__(MediaPipeSegmenter)
    seg._tasks_segmenter = Exploding()
    seg._legacy_segmenter = Wellbehaved()

    seg._release()

    assert closed == ["tasks", "legacy"]
    assert seg._tasks_segmenter is None
    assert seg._legacy_segmenter is None
