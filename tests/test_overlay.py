"""Tests for :mod:`zoomblur.overlay` — the fingertip drawing function.

Drawing is pure and synchronous, so these tests assert on pixels directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from zoomblur.hands import Fingertips
from zoomblur.overlay import TIP_COLORS, draw_fingertips


def _blank(width: int = 100, height: int = 100) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _one_hand(x: float, y: float) -> tuple[Fingertips, ...]:
    """A hand whose tips are all at the same point, for unambiguous asserts."""
    return (Fingertips(tips=((x, y),) * 2, handedness="Right", score=1.0),)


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
    draw_fingertips(canvas, (Fingertips(tips=((1.8, 0.5),) * 2),), radius=4)
    assert not canvas.any()


def test_nan_coordinates_are_skipped() -> None:
    canvas = _blank()
    draw_fingertips(canvas, (Fingertips(tips=((float("nan"), 0.5),) * 2),), radius=4)
    assert not canvas.any()


def test_the_canvas_is_mutated_in_place_and_returned() -> None:
    canvas = _blank()
    result = draw_fingertips(canvas, _one_hand(0.5, 0.5))
    assert result is canvas


def test_thumb_and_index_get_distinct_colours() -> None:
    """Colour-coding is how you eyeball whether the thumb->index order is right."""
    canvas = _blank(200, 100)
    tips = ((0.2, 0.5), (0.7, 0.5))
    draw_fingertips(canvas, (Fingertips(tips=tips),), radius=3)

    colours = {tuple(int(c) for c in canvas[50, int(round(x * 199))]) for x, _ in tips}
    assert len(colours) == 2
    assert colours == {TIP_COLORS[0], TIP_COLORS[1]}


def test_a_non_bgr_canvas_is_rejected() -> None:
    with pytest.raises(ValueError):
        draw_fingertips(np.zeros((10, 10), dtype=np.uint8), _one_hand(0.5, 0.5))


def test_two_hands_are_both_drawn() -> None:
    canvas = _blank()
    hands = (
        Fingertips(tips=((0.2, 0.2),) * 2),
        Fingertips(tips=((0.8, 0.8),) * 2),
    )
    draw_fingertips(canvas, hands, radius=4)
    assert canvas[20, 20].any()
    assert canvas[79, 79].any()


# --------------------------------------------------------------------------- #
# cross-hand connecting lines
# --------------------------------------------------------------------------- #
def _hand(thumb: tuple[float, float], index: tuple[float, float]) -> Fingertips:
    """One hand with distinct thumb and index tips."""
    return Fingertips(tips=(thumb, index), handedness="Unknown", score=1.0)


def test_two_hands_are_joined_thumb_to_thumb_and_index_to_index() -> None:
    """The midpoint of each span must be painted, and the two spans must not
    be the same line -- drawing one line twice would satisfy a weaker test."""
    canvas = _blank()
    hands = (_hand((0.2, 0.2), (0.2, 0.8)), _hand((0.8, 0.2), (0.8, 0.8)))
    draw_fingertips(canvas, hands, radius=4)

    # Midpoints sit far from every dot (dots span at most 5px around x=20/79).
    assert canvas[20, 50].any(), "no thumb-to-thumb line"
    assert canvas[79, 50].any(), "no index-to-index line"
    # The two lines are at different heights, so a single line cannot serve both.
    assert not canvas[50, 50].any(), "a line was drawn where neither span runs"


def test_one_hand_paints_its_dots_and_nothing_else() -> None:
    """A line asserts a relationship between two points; with one hand there
    is no second point, so a line would be a claim about nothing.

    Asserting a single probe pixel is blank proves nothing here -- with one
    hand there is no cross-hand span, so no plausible bug paints that exact
    pixel. Instead: mask out the two dots and require the rest of the canvas
    to be untouched, which catches ANY spurious stroke, including a
    thumb-to-index "pinch" line drawn within the one hand.
    """
    canvas = _blank()
    draw_fingertips(canvas, (_hand((0.2, 0.2), (0.2, 0.8)),), radius=4)

    assert canvas[20, 20].any(), "the thumb dot should still be drawn"
    assert canvas[79, 20].any(), "the index dot should still be drawn"

    # Blank the two dots (radius 4 plus the 1px rim, plus slack for anti-aliasing).
    rest = canvas.copy()
    for cy, cx in ((20, 20), (79, 20)):
        rest[max(0, cy - 7) : cy + 8, max(0, cx - 7) : cx + 8] = 0
    assert not rest.any(), "something was drawn outside the two fingertip dots"


def test_lines_respect_mirroring() -> None:
    """A mirrored line still looks plausible on the wrong side, so pin the
    endpoint the mirror actually moves."""
    plain = _blank()
    hands = (_hand((0.1, 0.2), (0.1, 0.8)), _hand((0.4, 0.2), (0.4, 0.8)))
    draw_fingertips(plain, hands, radius=3)

    mirrored = _blank()
    draw_fingertips(mirrored, hands, mirrored=True, radius=3)

    # Unmirrored the thumb span runs x=10..40 (midpoint 25); mirrored it runs
    # x=59..89 (midpoint 74).
    assert plain[20, 25].any()
    assert mirrored[20, 74].any()
    assert not mirrored[20, 25].any()


def test_a_line_with_an_unusable_endpoint_is_skipped_but_the_other_survives() -> None:
    """Independent per-span validity: a NaN thumb must not cost you the index
    line, and must never be clamped into a line to a point nobody is at."""
    canvas = _blank()
    hands = (
        _hand((float("nan"), 0.2), (0.2, 0.8)),
        _hand((0.8, 0.2), (0.8, 0.8)),
    )
    draw_fingertips(canvas, hands, radius=4)

    assert not canvas[20, 50].any(), "thumb line drawn from a NaN endpoint"
    assert canvas[79, 50].any(), "index line lost to the thumb's bad endpoint"


def test_only_the_first_two_hands_are_connected() -> None:
    """--max-hands allows up to 4; connecting every pair would be six lines."""
    canvas = _blank()
    hands = (
        _hand((0.1, 0.2), (0.1, 0.8)),
        _hand((0.5, 0.2), (0.5, 0.8)),
        _hand((0.9, 0.2), (0.9, 0.8)),
    )
    draw_fingertips(canvas, hands, radius=3)

    assert canvas[20, 30].any(), "hands 0 and 1 should be joined"
    assert not canvas[20, 70].any(), "hands 1 and 2 must not be joined"
