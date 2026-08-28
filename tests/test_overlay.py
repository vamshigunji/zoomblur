"""Tests for :mod:`zoomblur.overlay` — the fingertip drawing function.

Drawing is pure and synchronous, so these tests assert on pixels directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from zoomblur.hands import Fingertips
from zoomblur.overlay import draw_fingertips


def _blank(width: int = 100, height: int = 100) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _one_hand(x: float, y: float) -> tuple[Fingertips, ...]:
    """A hand whose five tips are all at the same point, for unambiguous asserts."""
    return (Fingertips(tips=((x, y),) * 5, handedness="Right", score=1.0),)


def test_drawing_nothing_leaves_the_canvas_untouched() -> None:
    canvas = _blank()
    before = canvas.copy()
    result = draw_fingertips(canvas, ())
    assert np.array_equal(result, before)


def test_a_fingertip_changes_pixels_near_its_position() -> None:
    canvas = _blank()
    draw_fingertips(canvas, _one_hand(0.25, 0.5), radius=4)
    # 0.25 of 99 == column 25 (rounded), row 50.
    assert canvas[50, 25].any()


def test_mirroring_flips_x_and_only_x() -> None:
    """mirror_preview defaults to True, so the canvas arrives already flipped;
    drawing at the raw x would put every dot on the wrong side of the image."""
    plain = _blank()
    draw_fingertips(plain, _one_hand(0.25, 0.5), radius=4)

    mirrored = _blank()
    draw_fingertips(mirrored, _one_hand(0.25, 0.5), mirrored=True, radius=4)

    assert plain[50, 25].any()
    assert mirrored[50, 74].any()
    assert not mirrored[50, 25].any()


def test_out_of_range_points_are_skipped_not_clamped() -> None:
    """A clamped point renders a dot pinned to the frame edge, which reads as a
    tracked finger that is not there."""
    canvas = _blank()
    draw_fingertips(canvas, (Fingertips(tips=((1.8, 0.5),) * 5),), radius=4)
    assert not canvas.any()


def test_nan_coordinates_are_skipped() -> None:
    canvas = _blank()
    draw_fingertips(canvas, (Fingertips(tips=((float("nan"), 0.5),) * 5),), radius=4)
    assert not canvas.any()


def test_the_canvas_is_mutated_in_place_and_returned() -> None:
    canvas = _blank()
    result = draw_fingertips(canvas, _one_hand(0.5, 0.5))
    assert result is canvas


def test_each_finger_gets_a_distinct_colour() -> None:
    """Colour-coding is how you eyeball whether the thumb->pinky order is right."""
    canvas = _blank(200, 100)
    tips = tuple((0.1 + 0.15 * i, 0.5) for i in range(5))
    draw_fingertips(canvas, (Fingertips(tips=tips),), radius=3)

    colours = {tuple(int(c) for c in canvas[50, int(round(x * 199))]) for x, _ in tips}
    assert len(colours) == 5


def test_a_non_bgr_canvas_is_rejected() -> None:
    with pytest.raises(ValueError):
        draw_fingertips(np.zeros((10, 10), dtype=np.uint8), _one_hand(0.5, 0.5))


def test_two_hands_are_both_drawn() -> None:
    canvas = _blank()
    hands = (
        Fingertips(tips=((0.2, 0.2),) * 5),
        Fingertips(tips=((0.8, 0.8),) * 5),
    )
    draw_fingertips(canvas, hands, radius=4)
    assert canvas[20, 20].any()
    assert canvas[79, 79].any()
