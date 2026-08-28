"""Tests for :mod:`zoomblur.effects` — kernel mapping, blur, alpha compositing."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import make_frame, make_gradient_frame
from zoomblur.effects import (
    MAX_BLUR_FRACTION,
    blur_background,
    blur_radius_for,
    composite,
    process_frame,
)


# --------------------------------------------------------------------------- #
# blur_radius_for
# --------------------------------------------------------------------------- #
def test_zero_strength_means_no_blur() -> None:
    assert blur_radius_for(0, 1280) == 0
    assert blur_radius_for(-50, 1280) == 0


def test_radius_is_monotonic_in_strength() -> None:
    radii = [blur_radius_for(s, 1280) for s in range(101)]
    assert radii == sorted(radii)
    assert radii[100] > radii[1]


def test_radius_is_always_odd_and_at_least_three_when_blurring() -> None:
    for strength in range(1, 101):
        for width in (160, 640, 1280, 3840):
            radius = blur_radius_for(strength, width)
            assert radius >= 3
            assert radius % 2 == 1


def test_radius_scales_with_frame_width() -> None:
    assert blur_radius_for(100, 2560) > blur_radius_for(100, 1280)
    # Full strength lands within a pixel of MAX_BLUR_FRACTION of the width.
    expected = 1280 * MAX_BLUR_FRACTION
    assert abs(blur_radius_for(100, 1280) - expected) <= 2


def test_radius_clamps_out_of_range_strength() -> None:
    assert blur_radius_for(1000, 1280) == blur_radius_for(100, 1280)


def test_radius_rejects_impossible_width() -> None:
    with pytest.raises(ValueError):
        blur_radius_for(50, 0)


# --------------------------------------------------------------------------- #
# blur_background
# --------------------------------------------------------------------------- #
def test_blur_reduces_pixel_variance(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    assert blurred.shape == frame.shape
    assert blurred.dtype == np.uint8
    assert blurred.var() < frame.var() * 0.5


def test_stronger_blur_reduces_variance_further() -> None:
    frame = make_frame(320, 240, seed=3)
    weak = blur_background(frame, 20).var()
    strong = blur_background(frame, 100).var()
    assert strong < weak < frame.var()


def test_blur_never_mutates_its_input(frame: np.ndarray) -> None:
    before = frame.copy()
    blur_background(frame, 80)
    assert np.array_equal(frame, before)


def test_zero_strength_returns_an_equal_but_distinct_frame(frame: np.ndarray) -> None:
    out = blur_background(frame, 0)
    assert np.array_equal(out, frame)
    assert out is not frame


def test_full_resolution_path_matches_the_downscaled_one_closely() -> None:
    frame = make_gradient_frame(320, 240)
    fast = blur_background(frame, 70, downscale=0.5)
    exact = blur_background(frame, 70, downscale=1.0)
    assert fast.shape == exact.shape
    # On a smooth image the reduced-resolution shortcut is visually identical.
    assert np.abs(fast.astype(np.int16) - exact.astype(np.int16)).mean() < 3.0


def test_blur_survives_tiny_frames() -> None:
    tiny = make_frame(5, 4, seed=9)
    out = blur_background(tiny, 100)
    assert out.shape == tiny.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("downscale", [0.0, -0.5, 1.5])
def test_blur_rejects_illegal_downscale(frame: np.ndarray, downscale: float) -> None:
    with pytest.raises(ValueError):
        blur_background(frame, 50, downscale=downscale)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((8, 8), dtype=np.uint8),  # not 3 channels
        np.zeros((8, 8, 4), dtype=np.uint8),  # 4 channels
        np.zeros((8, 8, 3), dtype=np.float32),  # wrong dtype
        "not an array",
    ],
)
def test_blur_validates_its_frame(bad: object) -> None:
    with pytest.raises(ValueError):
        blur_background(bad, 50)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# composite
# --------------------------------------------------------------------------- #
def test_all_ones_mask_returns_the_original_frame_exactly(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 80)
    out = composite(frame, blurred, np.ones(frame.shape[:2], dtype=np.float32))
    assert np.array_equal(out, frame)


def test_all_zeros_mask_returns_the_blurred_frame_exactly(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 80)
    out = composite(frame, blurred, np.zeros(frame.shape[:2], dtype=np.float32))
    assert np.array_equal(out, blurred)


def test_composite_preserves_shape_and_dtype(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 40)
    mask = np.full(frame.shape[:2], 0.5, dtype=np.float32)
    out = composite(frame, blurred, mask)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_composite_blends_between_the_two_sources() -> None:
    sharp = np.full((16, 16, 3), 200, dtype=np.uint8)
    blurred = np.full((16, 16, 3), 100, dtype=np.uint8)
    out = composite(sharp, blurred, np.full((16, 16), 0.5, dtype=np.float32))
    assert np.all(np.abs(out.astype(np.int16) - 150) <= 1)


def test_composite_respects_a_split_mask() -> None:
    sharp = np.full((16, 16, 3), 255, dtype=np.uint8)
    blurred = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[:, 8:] = 1.0
    out = composite(sharp, blurred, mask)
    assert np.array_equal(out[:, :8], blurred[:, :8])
    assert np.array_equal(out[:, 8:], sharp[:, 8:])


def test_composite_never_mutates_its_inputs(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    frame_before, blurred_before = frame.copy(), blurred.copy()
    mask = np.full(frame.shape[:2], 0.3, dtype=np.float32)
    mask_before = mask.copy()
    composite(frame, blurred, mask)
    assert np.array_equal(frame, frame_before)
    assert np.array_equal(blurred, blurred_before)
    assert np.array_equal(mask, mask_before)


def test_composite_accepts_hwx1_and_float64_masks(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    height, width = frame.shape[:2]
    expanded = np.ones((height, width, 1), dtype=np.float32)
    assert np.array_equal(composite(frame, blurred, expanded), frame)
    wide = np.ones((height, width), dtype=np.float64)
    assert np.array_equal(composite(frame, blurred, wide), frame)


def test_composite_rejects_a_mismatched_mask(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    with pytest.raises(ValueError):
        composite(frame, blurred, np.ones((5, 5), dtype=np.float32))


def test_composite_rejects_a_wrong_dtype_mask(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    with pytest.raises(ValueError):
        composite(frame, blurred, np.ones(frame.shape[:2], dtype=np.uint8))


def test_composite_rejects_an_out_of_range_mask(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    with pytest.raises(ValueError):
        composite(frame, blurred, np.full(frame.shape[:2], 2.0, dtype=np.float32))
    with pytest.raises(ValueError):
        composite(frame, blurred, np.full(frame.shape[:2], -1.0, dtype=np.float32))


def test_composite_rejects_a_nan_mask(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    mask = np.zeros(frame.shape[:2], dtype=np.float32)
    mask[0, 0] = np.nan
    with pytest.raises(ValueError):
        composite(frame, blurred, mask)


def test_composite_rejects_mismatched_frames(frame: np.ndarray) -> None:
    with pytest.raises(ValueError):
        composite(frame, make_frame(10, 10), np.ones((10, 10), dtype=np.float32))


def test_composite_rejects_a_non_array_mask(frame: np.ndarray) -> None:
    blurred = blur_background(frame, 60)
    with pytest.raises(ValueError):
        composite(frame, blurred, [[1.0]])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# process_frame
# --------------------------------------------------------------------------- #
def test_process_frame_matches_blur_plus_composite(frame: np.ndarray) -> None:
    mask = np.zeros(frame.shape[:2], dtype=np.float32)
    mask[16:48, 24:72] = 1.0
    expected = composite(frame, blur_background(frame, 70), mask)
    assert np.array_equal(process_frame(frame, mask, 70), expected)


def test_process_frame_short_circuits_at_zero_strength(frame: np.ndarray) -> None:
    mask = np.ones(frame.shape[:2], dtype=np.float32)
    out = process_frame(frame, mask, 0)
    assert np.array_equal(out, frame)
    assert out is not frame


def test_process_frame_keeps_the_person_sharp(frame: np.ndarray) -> None:
    mask = np.ones(frame.shape[:2], dtype=np.float32)
    assert np.array_equal(process_frame(frame, mask, 100), frame)


def test_process_frame_output_contract(frame: np.ndarray) -> None:
    mask = np.full(frame.shape[:2], 0.5, dtype=np.float32)
    out = process_frame(frame, mask, 55)
    assert out.dtype == np.uint8
    assert out.shape == frame.shape


def test_process_frame_validates_the_mask_even_at_zero_strength(frame: np.ndarray) -> None:
    with pytest.raises(ValueError):
        process_frame(frame, np.ones((4, 4), dtype=np.float32), 0)
