"""Tests for :mod:`zoomblur.overlay` — the fingertip drawing function.

Drawing is pure and synchronous, so these tests assert on pixels directly.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from zoomblur.hands import Fingertips
from zoomblur.overlay import TIP_COLORS, draw_fingertips, hand_quad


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
    # They must be two DIFFERENT spans, not one line serving both. Their
    # colours are the discriminator: thumb red and index orange differ only
    # in green (80 vs 200).
    assert int(canvas[20, 50][1]) < int(canvas[79, 50][1]), (
        "the two spans are not distinct thumb/index colours"
    )


def test_one_hand_paints_only_its_own_dots_and_span() -> None:
    """One hand gets its two dots and the thumb->index span joining them --
    and nothing anywhere else.

    Probing a single pixel would prove little, so this masks the corridor the
    legitimate span occupies and requires the whole remaining canvas to be
    untouched. That still catches a cross-hand span drawn against a
    non-existent second hand, which is the failure this guards.
    """
    canvas = _blank()
    # Both tips on one vertical line at x=20, so the legitimate span is a
    # narrow column and everything outside it is unambiguously spurious.
    draw_fingertips(canvas, (_hand((0.2, 0.2), (0.2, 0.8)),), radius=4)

    assert canvas[20, 20].any(), "the thumb dot should be drawn"
    assert canvas[79, 20].any(), "the index dot should be drawn"
    assert canvas[50, 20].any(), "the thumb->index span should be drawn"

    rest = canvas.copy()
    rest[:, max(0, 20 - 8) : 20 + 9] = 0  # the whole legitimate column
    assert not rest.any(), "something was drawn outside this hand's own span"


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


# --------------------------------------------------------------------------- #
# within-hand thumb -> index span
# --------------------------------------------------------------------------- #
def test_each_hand_is_joined_thumb_to_index_independently() -> None:
    """Each hand's own span, so one hand is enough to get one -- unlike the
    cross-hand spans, both endpoints are on the same hand."""
    canvas = _blank()
    draw_fingertips(canvas, (_hand((0.2, 0.2), (0.8, 0.2)),), radius=4)

    assert canvas[20, 50].any(), "no thumb-to-index span on a single hand"


def test_both_hands_get_their_own_span() -> None:
    """Two hands must produce two separate spans, not one line between them."""
    canvas = _blank()
    hands = (_hand((0.1, 0.1), (0.4, 0.1)), _hand((0.6, 0.9), (0.9, 0.9)))
    draw_fingertips(canvas, hands, radius=3)

    assert canvas[10, 25].any(), "first hand's span missing"
    assert canvas[89, 74].any(), "second hand's span missing"


def test_the_within_hand_span_fades_from_thumb_colour_to_index_colour() -> None:
    """The gradient is the whole point: the line should read as belonging to
    both dots it joins. Thumb red and index orange differ only in green
    (80 -> 200), so green rising along the span is the signal.
    """
    canvas = _blank()
    draw_fingertips(canvas, (_hand((0.2, 0.2), (0.8, 0.2)),), radius=4, thickness=3)

    near_thumb = int(canvas[20, 28][1])
    near_index = int(canvas[20, 71][1])
    assert near_thumb < near_index, (
        f"span is not fading thumb->index (green {near_thumb} -> {near_index})"
    )
    # And it really is spanning the two tip colours, not some third hue.
    assert TIP_COLORS[0][1] <= near_thumb <= TIP_COLORS[1][1]
    assert TIP_COLORS[0][1] <= near_index <= TIP_COLORS[1][1]


# --------------------------------------------------------------------------- #
# the face mask
# --------------------------------------------------------------------------- #
def _grey(width: int = 100, height: int = 100, value: int = 90) -> np.ndarray:
    """A non-black canvas, so 'left unchanged' is a meaningful assertion."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_placeholder_mask_is_bgra_with_transparent_and_opaque_regions() -> None:
    from zoomblur.overlay import load_mask_rgba

    mask = load_mask_rgba(None)
    assert mask.ndim == 3 and mask.shape[2] == 4
    assert mask.dtype == np.uint8
    alpha = mask[:, :, 3]
    assert alpha.max() == 255, "the mask has no opaque pixels"
    assert alpha.min() == 0, "the mask has no transparent pixels (eye holes?)"


def test_a_three_channel_png_gains_an_opaque_alpha(tmp_path) -> None:
    import cv2

    from zoomblur.overlay import load_mask_rgba

    path = tmp_path / "mask.png"
    cv2.imwrite(str(path), np.full((20, 40, 3), 128, dtype=np.uint8))
    mask = load_mask_rgba(str(path))
    assert mask.shape == (20, 40, 4)
    assert (mask[:, :, 3] == 255).all()


def test_a_missing_file_falls_back_to_the_placeholder(tmp_path, caplog) -> None:
    import logging

    from zoomblur.overlay import load_mask_rgba

    with caplog.at_level(logging.WARNING, logger="zoomblur.overlay"):
        mask = load_mask_rgba(str(tmp_path / "nope.png"))
    assert mask.shape[2] == 4
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_an_unreadable_file_falls_back_to_the_placeholder(tmp_path) -> None:
    from zoomblur.overlay import load_mask_rgba

    junk = tmp_path / "notanimage.png"
    junk.write_bytes(b"this is not a PNG")
    assert load_mask_rgba(str(junk)).shape[2] == 4


def test_a_16_bit_png_falls_back_to_the_placeholder(tmp_path, caplog) -> None:
    """A uint16 image passes the ndim/channel checks but turns the alpha
    divide-by-255 into noise (~157 instead of 0..1) -- dtype must be checked
    too, not just shape."""
    import logging

    import cv2

    from zoomblur.overlay import load_mask_rgba

    path = tmp_path / "mask16.png"
    cv2.imwrite(str(path), np.full((20, 40, 4), 40000, dtype=np.uint16))
    with caplog.at_level(logging.WARNING, logger="zoomblur.overlay"):
        mask = load_mask_rgba(str(path))
    assert mask.dtype == np.uint8
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_loading_is_cached_by_path(tmp_path) -> None:
    from zoomblur.overlay import load_mask_rgba

    first = load_mask_rgba(None)
    second = load_mask_rgba(None)
    assert first is second, "the hot path must not re-decode every frame"


# ---------------------------------------------------------------------------
# projecting and warping the mask onto the face
# ---------------------------------------------------------------------------


def _full_window(width: int = 640, height: int = 480) -> np.ndarray:
    """A window covering the whole frame.

    The mask is only ever drawn inside a hand-framed window, so tests about
    the mask itself (rotation, alpha, mirroring, degenerate poses) need one --
    otherwise they would pass for the wrong reason: nothing drawn because
    there is no window, rather than nothing drawn because the guard worked.
    """
    return np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.int32,
    )


def _front_pose():
    from zoomblur.faces import FacePose

    return FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)


def _yawed_pose():
    from zoomblur.faces import FacePose

    return FacePose(rotation=(0.0, 0.6, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)


def test_the_mask_is_drawn_onto_the_canvas() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None), quad=_full_window())
    assert (canvas != 90).any(), "nothing was drawn"


def test_the_mask_follows_head_rotation() -> None:
    """The whole point of the 3D path: a yawed head must not produce the same
    pixels as a front-facing one. A flat sticker would pass every other test
    in this file."""
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    mask = load_mask_rgba(None)
    front = _grey(640, 480)
    draw_face_mask(front, _front_pose(), mask, quad=_full_window())
    yawed = _grey(640, 480)
    draw_face_mask(yawed, _yawed_pose(), mask, quad=_full_window())
    assert not np.array_equal(front, yawed), "the mask ignored head rotation"


def test_a_none_pose_draws_nothing() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    before = canvas.copy()
    draw_face_mask(canvas, None, load_mask_rgba(None), quad=_full_window())
    assert np.array_equal(canvas, before)


def test_transparent_regions_leave_the_canvas_alone() -> None:
    """Alpha must be honoured -- an opaque paste would black out the eyes.

    The mask's footprint is a small fraction of a 640x480 frame, so "some
    pixel somewhere is still 90" is true even with alpha forced fully opaque
    -- it proves nothing. Scope the check to the mask's own bounding box:
    within it, some pixels must still be background (the eye holes) and some
    must have been painted.
    """
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    canvas = _grey(640, 480)
    before = canvas.copy()
    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None), quad=_full_window())

    changed = np.argwhere(np.any(canvas != before, axis=2))
    assert changed.size, "nothing was drawn"
    (y0, x0), (y1, x1) = changed.min(axis=0), changed.max(axis=0)
    footprint = canvas[y0 : y1 + 1, x0 : x1 + 1]
    assert (footprint == 90).any(), "the eye holes were painted over"
    assert (footprint != 90).any(), "nothing was painted within the mask's own footprint"


def test_a_degenerate_pose_draws_nothing() -> None:
    """A pose whose mask plane lands exactly on the camera (Z=0, a division
    by zero in the perspective projection) must draw nothing rather than
    raise or hand OpenCV non-finite coordinates.

    With rotation=(0,0,0), camera-space Z of the mask plane is
    ``_MODEL_POINTS[2][2] + MASK_FORWARD_OFFSET + translation.z`` = -26 + 12
    + translation.z, so translation.z = 14.0 zeroes it out.
    """
    from zoomblur.faces import FacePose
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    degenerate_pose = FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 14.0),
                                anchors=((0.0, 0.0),) * 6)
    canvas = _grey(640, 480)
    before = canvas.copy()
    draw_face_mask(canvas, degenerate_pose, load_mask_rgba(None), quad=_full_window())
    assert np.array_equal(canvas, before)


def test_the_mask_respects_mirroring() -> None:
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    mask = load_mask_rgba(None)
    plain = _grey(640, 480)
    draw_face_mask(plain, _yawed_pose(), mask, quad=_full_window())
    mirrored = _grey(640, 480)
    draw_face_mask(mirrored, _yawed_pose(), mask, mirrored=True, quad=_full_window())
    assert not np.array_equal(plain, mirrored), "the mirrored flag was ignored"


def test_the_mirrored_mask_lands_on_the_opposite_side_of_the_midline() -> None:
    """``test_the_mask_respects_mirroring`` only proves the flag is *read* --
    a mirror applied to the wrong axis would still change some pixel
    somewhere and pass it. Pin the actual geometry: a pose translated well
    off-centre must draw the mask on one side of the frame, and mirroring it
    must move the drawn pixels' centroid to the other side of the midline.
    """
    from zoomblur.faces import FacePose
    from zoomblur.overlay import draw_face_mask, load_mask_rgba

    mask = load_mask_rgba(None)
    # Translated 200mm off-centre (well past the mask's own ~120mm half-width)
    # so the whole mask sits clearly to one side of the frame.
    offset_pose = FacePose(rotation=(0.0, 0.0, 0.0), translation=(200.0, 0.0, 600.0),
                            anchors=((0.0, 0.0),) * 6)
    width, height = 640, 480

    def _centroid_x(mirrored: bool) -> float:
        canvas = _grey(width, height)
        before = canvas.copy()
        draw_face_mask(canvas, offset_pose, mask, mirrored=mirrored, quad=_full_window())
        changed_columns = np.argwhere(np.any(canvas != before, axis=2))[:, 1]
        assert changed_columns.size, "nothing was drawn"
        return float(changed_columns.mean())

    midline = width / 2.0
    plain_x = _centroid_x(mirrored=False)
    mirrored_x = _centroid_x(mirrored=True)
    assert (plain_x - midline) * (mirrored_x - midline) < 0, (
        f"mirroring did not move the mask across the midline "
        f"(plain centroid {plain_x}, mirrored centroid {mirrored_x}, midline {midline})"
    )


# --------------------------------------------------------------------------- #
# the mask is clipped to the hand-framed window
# --------------------------------------------------------------------------- #
def _square_hands() -> tuple[Fingertips, ...]:
    """Two hands framing the left half of a 640x480 canvas."""
    return (_hand((0.05, 0.15), (0.05, 0.85)), _hand((0.45, 0.15), (0.45, 0.85)))


def test_no_window_means_no_mask() -> None:
    """The rule: no magic window, no augmentation. One hand cannot frame one."""
    from zoomblur.overlay import draw_face_mask, hand_quad, load_mask_rgba

    canvas = _grey(640, 480)
    before = canvas.copy()
    one = (_hand((0.05, 0.15), (0.05, 0.85)),)
    quad = hand_quad(one, 640, 480)
    assert quad is None, "one hand must not produce a window"

    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None), quad=quad)
    assert np.array_equal(canvas, before), "a mask was drawn with no window"


def test_the_mask_is_drawn_inside_the_window() -> None:
    from zoomblur.overlay import draw_face_mask, hand_quad, load_mask_rgba

    canvas = _grey(640, 480)
    quad = hand_quad(_square_hands(), 640, 480)
    assert quad is not None
    draw_face_mask(canvas, _front_pose(), load_mask_rgba(None), quad=quad)
    assert (canvas != 90).any(), "nothing was drawn inside the window"


def test_nothing_is_drawn_outside_the_window() -> None:
    """The clip is the feature: the mask must not spill past the fingers.

    The window here is deliberately SLANTED, so its bounding box is strictly
    larger than the polygon. An axis-aligned window would make this test
    vacuous -- the ROI crop alone would satisfy it, and removing the polygon
    mask entirely would still pass. The corners of the bbox that fall outside
    the slanted quad are the only place the polygon clip can be observed.
    """
    from zoomblur.overlay import draw_face_mask, hand_quad, load_mask_rgba

    canvas = _grey(640, 480)
    # A trapezoid: the left edge spans most of the height, the right edge is
    # short and low, so the bbox's top-right corner lies well outside it.
    # The excluded wedge must lie where the mask actually lands (lower half),
    # or the polygon clip is unobservable and this test proves nothing. The
    # right hand's span stops high, so the bottom-right of the bounding box
    # falls outside the quad.
    slanted = (
        _hand((0.10, 0.05), (0.10, 0.95)),
        _hand((0.80, 0.05), (0.80, 0.40)),
    )
    quad = hand_quad(slanted, 640, 480)
    assert quad is not None
    # A very close pose, so the warped mask is large enough to cover the whole
    # bounding box. Otherwise the mask never reaches the bbox corners that lie
    # outside the polygon, and the polygon clip is unobservable.
    from zoomblur.faces import FacePose

    close = FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 120.0),
                     anchors=((0.0, 0.0),) * 6)
    draw_face_mask(canvas, close, load_mask_rgba(None), quad=quad)

    changed = np.argwhere((canvas != 90).any(axis=2))
    assert changed.size, "nothing drawn at all; the test proves nothing"

    # Every changed pixel must lie inside the polygon, not merely inside its
    # bounding box. cv2.pointPolygonTest is the authority on that.
    import cv2

    # Measure signed distance, and allow a sub-pixel tolerance: cv2.fillPoly
    # rasterises a diagonal edge by pixel centres, so a handful of boundary
    # pixels sit a fraction outside the mathematically exact polygon. Measured
    # worst case here is -0.43px. A genuine spill (dropping the polygon mask)
    # puts pixels tens of pixels out, so 1.5px separates the two cleanly
    # without tolerating a real bug.
    distances = [
        cv2.pointPolygonTest(quad, (float(x), float(y)), True) for y, x in changed
    ]
    worst = min(distances)
    assert worst > -1.5, (
        f"the mask spilled {abs(worst):.1f}px outside the window polygon "
        f"({sum(1 for d in distances if d < -1.5)} pixels beyond tolerance)"
    )


def test_the_window_follows_mirroring() -> None:
    from zoomblur.overlay import hand_quad

    plain = hand_quad(_square_hands(), 640, 480)
    mirrored = hand_quad(_square_hands(), 640, 480, mirrored=True)
    assert plain is not None and mirrored is not None
    # Unmirrored the window sits left of centre; mirrored it sits right of it.
    assert plain[:, 0].mean() < 320 < mirrored[:, 0].mean()


def test_an_unusable_fingertip_suppresses_the_window() -> None:
    """Three corners would clip to a confident triangle over the wrong region."""
    from zoomblur.overlay import hand_quad

    hands = (_hand((float("nan"), 0.15), (0.05, 0.85)), _hand((0.45, 0.15), (0.45, 0.85)))
    assert hand_quad(hands, 640, 480) is None


# --------------------------------------------------------------------------- #
# the portal: a scene behind you, inside the window only
# --------------------------------------------------------------------------- #
def test_the_scene_fills_the_window_where_you_are_not() -> None:
    from zoomblur.overlay import draw_portal

    canvas = _grey(200, 200)                       # 90 everywhere
    scene = np.full((200, 200, 3), 10, np.uint8)   # dark scene
    person = np.zeros((200, 200), np.float32)      # nobody
    quad = np.array([[50, 50], [149, 50], [149, 149], [50, 149]], np.int32)

    draw_portal(canvas, quad, scene, person)
    assert canvas[100, 100][0] < 40, "scene did not fill the window"


def test_you_are_composited_over_the_scene() -> None:
    from zoomblur.overlay import draw_portal

    canvas = _grey(200, 200)
    scene = np.full((200, 200, 3), 10, np.uint8)
    person = np.zeros((200, 200), np.float32)
    person[90:110, 90:110] = 1.0                   # you, a square
    quad = np.array([[50, 50], [149, 50], [149, 149], [50, 149]], np.int32)

    draw_portal(canvas, quad, scene, person)
    assert canvas[100, 100][0] == 90, "you were replaced by the scene"
    assert canvas[60, 60][0] < 40, "scene missing beside you"


def test_nothing_outside_the_window_changes() -> None:
    """The rule: only with the finger frame does the background show up."""
    from zoomblur.overlay import draw_portal

    canvas = _grey(200, 200)
    before = canvas.copy()
    scene = np.full((200, 200, 3), 10, np.uint8)
    quad = np.array([[50, 50], [149, 50], [149, 149], [50, 149]], np.int32)

    draw_portal(canvas, quad, scene, np.zeros((200, 200), np.float32))
    assert np.array_equal(canvas[:40, :], before[:40, :]), "painted above the window"
    assert np.array_equal(canvas[:, :40], before[:, :40]), "painted left of the window"


def test_no_window_means_no_scene() -> None:
    from zoomblur.overlay import draw_portal

    canvas = _grey(200, 200)
    before = canvas.copy()
    draw_portal(canvas, None, np.zeros((200, 200, 3), np.uint8),
                np.zeros((200, 200), np.float32))
    assert np.array_equal(canvas, before)


# --- mask alignment -------------------------------------------------------
# "Does it look right?" is not a test.  Alignment is defined here as a
# measurable contract: the mask's own eye holes must land on the face's
# projected eye anchors.  Everything else about the fit follows from that.


def _eyed_mask(width=400, height=600, eye_y=400, eye_xs=(120, 280), radius=34):
    """An opaque plate with two eye holes at a deliberately off-centre height.

    ``eye_y`` at 2/3 of the height is the whole point: a placement that guesses
    from the image's aspect ratio puts the eyes near the middle and fails,
    which is exactly the bug this guards.
    """
    import cv2

    mask = np.zeros((height, width, 4), dtype=np.uint8)
    mask[:, :, :3] = 200
    mask[:, :, 3] = 255
    for x in eye_xs:
        cv2.circle(mask, (x, eye_y), radius, (0, 0, 0, 0), -1)
    return mask


def _drawn_eye_centres(canvas, before):
    """Centroids of the two holes the mask left in ``canvas``, left-to-right."""
    import cv2

    untouched = np.all(canvas == before, axis=2).astype(np.uint8)
    count, _lab, stats, centroids = cv2.connectedComponentsWithStats(untouched, 8)
    height, width = untouched.shape
    # Holes are enclosed by paint.  A rotated plate leaves untouched wedges in
    # the frame's corners too, and those reach the border -- same interior
    # test the production code uses on the artwork's own alpha.
    blobs = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        blobs.append((area, centroids[i]))
    blobs.sort(key=lambda b: b[0], reverse=True)
    assert len(blobs) >= 2, "the mask's eye holes did not survive the warp"
    return sorted((c for _a, c in blobs[:2]), key=lambda c: c[0])


def _projected_eyes(width, height, pose):
    import cv2

    from zoomblur.faces import _MODEL_POINTS, _camera_matrix

    pts, _ = cv2.projectPoints(
        _MODEL_POINTS[2:4].astype(np.float64),
        np.array(pose.rotation, dtype=np.float64),
        np.array(pose.translation, dtype=np.float64),
        _camera_matrix(width, height),
        np.zeros((4, 1), dtype=np.float64),
    )
    return pts.reshape(-1, 2)


@pytest.mark.parametrize(
    "name, rotation",
    [
        ("front", (0.0, 0.0, 0.0)),
        ("yaw", (0.0, 0.35, 0.0)),
        ("pitch", (0.25, 0.0, 0.0)),
        ("roll", (0.0, 0.0, 0.3)),
    ],
)
def test_the_masks_eyes_land_on_the_faces_eyes(name, rotation) -> None:
    """The alignment contract, held across head poses.

    Tolerance is 5% of the eye span -- the "95% accurate" bar -- plus, for a
    rotated head, the parallax of the mask's deliberate standoff from the face
    (``MASK_FORWARD_OFFSET``): a mask worn in front of your face genuinely does
    slide across it as you turn, so charging that to the alignment budget would
    only tempt someone to "fix" it by flattening the mask onto the skin.
    """
    from zoomblur.faces import FacePose
    from zoomblur.overlay import MASK_FORWARD_OFFSET, draw_face_mask

    width, height = 640, 480
    pose = FacePose(rotation=rotation, translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)
    canvas = _grey(width, height)
    before = canvas.copy()
    draw_face_mask(canvas, pose, _eyed_mask(), quad=_full_window(width, height))

    drawn = _drawn_eye_centres(canvas, before)
    target = _projected_eyes(width, height, pose)
    span = float(np.linalg.norm(target[1] - target[0]))

    # Position, not size: the midpoint of the mask's eye holes must sit on the
    # midpoint of the face's eyes.  How far apart the holes are is the
    # artwork's business (a cowl's slits are much wider than eyes) and is
    # covered by the fit test below.
    drawn_mid = (drawn[0] + drawn[1]) / 2.0
    target_mid = (target[0] + target[1]) / 2.0
    error = float(np.linalg.norm(drawn_mid - target_mid))

    px_per_mm = span / 86.6  # the model's outer-eye-corner span
    parallax = MASK_FORWARD_OFFSET * np.sin(np.linalg.norm(rotation)) * px_per_mm
    budget = 0.05 * span + parallax
    assert error < budget, (
        f"{name}: the mask's eyes are centred {error:.1f}px off yours on a "
        f"{span:.1f}px eye span ({error / span:.1%}); budget {budget:.1f}px "
        f"(5% = {0.05 * span:.1f}px + {parallax:.1f}px standoff parallax)"
    )


def test_the_fit_is_measured_from_the_artwork() -> None:
    from zoomblur.overlay import mask_fit

    centre, eye_row, head_width = mask_fit(_eyed_mask())
    assert centre == pytest.approx(200 / 400, abs=0.01)
    assert eye_row == pytest.approx(400 / 600, abs=0.01)
    assert head_width == pytest.approx(1.0, abs=0.01)  # a full-width plate


def test_the_mask_is_sized_to_the_head_not_to_the_eye_holes() -> None:
    """The "too big" bug: wide eye slits must not inflate the whole mask.

    Two plates identical but for how far apart their eye holes sit must render
    the same size, because they depict the same head.  Sizing off the holes
    makes the wide-eyed one bigger, which is exactly what went wrong.
    """
    from zoomblur.faces import FacePose
    from zoomblur.overlay import draw_face_mask

    pose = FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)

    widths = []
    for eye_xs in ((160, 240), (70, 330)):  # narrow eyes vs wide slits
        canvas = _grey(640, 480)
        before = canvas.copy()
        draw_face_mask(canvas, pose, _eyed_mask(eye_xs=eye_xs),
                       quad=_full_window())
        xs = np.nonzero(np.any(canvas != before, axis=2))[1]
        widths.append(float(xs.max() - xs.min()))

    assert widths[0] == pytest.approx(widths[1], rel=0.02), (
        f"eye-hole spacing changed the mask's size: {widths[0]:.0f}px vs "
        f"{widths[1]:.0f}px -- it is being sized off the holes, not the head"
    )


def test_the_mask_is_as_wide_as_the_head() -> None:
    """The "good fit" contract: a full-width plate must render at head breadth.

    Without this the mask can be perfectly *centred* and still be a hat or a
    postage stamp.
    """
    from zoomblur.faces import FacePose
    from zoomblur.overlay import draw_face_mask

    # Independent physical numbers, NOT HEAD_WIDTH_RATIO: importing the
    # constant that decides the sizing moves both sides of the assertion
    # together, so the mask could render at hat size and still pass.
    # A mask is worn over a head, not painted on one: ~150mm of head plus
    # ~10mm of material each side.
    head_breadth_mm = 170.0
    eye_corner_span_mm = 86.6

    width, height = 640, 480
    pose = FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)
    canvas = _grey(width, height)
    before = canvas.copy()
    draw_face_mask(canvas, pose, _eyed_mask(), quad=_full_window(width, height))

    xs = np.nonzero(np.any(canvas != before, axis=2))[1]
    drawn_width = float(xs.max() - xs.min())
    eyes = _projected_eyes(width, height, pose)
    px_per_mm = float(np.linalg.norm(eyes[1] - eyes[0])) / eye_corner_span_mm
    expected = head_breadth_mm * px_per_mm
    assert drawn_width == pytest.approx(expected, rel=0.05), (
        f"mask is {drawn_width:.0f}px wide, a {head_breadth_mm:.0f}mm cowl is "
        f"{expected:.0f}px ({drawn_width / expected:.2f}x)"
    )


def test_a_mask_with_no_holes_falls_back_instead_of_blowing_up() -> None:
    """A solid sticker has nothing to measure; it must still draw."""
    from zoomblur.overlay import draw_face_mask, mask_fit

    solid = np.zeros((100, 100, 4), dtype=np.uint8)
    solid[:, :, :3] = 200
    solid[:, :, 3] = 255
    # What the fallback must *mean*, not what the constant happens to hold:
    # comparing mask_fit's output to _DEFAULT_FIT is the constant against
    # itself and passes for any value at all.
    centre, eye_row, head_width = mask_fit(solid)
    assert centre == pytest.approx(0.5, abs=0.05), "a solid mask must sit centred"
    assert 0.2 < eye_row < 0.8, f"eyes at {eye_row:.2f} of the artwork is not a face"
    assert head_width == pytest.approx(1.0, abs=0.05), (
        "a solid plate is as wide as the head it covers"
    )

    canvas = _grey(640, 480)
    draw_face_mask(canvas, _front_pose(), solid, quad=_full_window())
    assert (canvas != 90).any(), "the fallback drew nothing"


def test_the_portal_does_not_leak_the_real_room_through_a_soft_edge() -> None:
    """The segmenter's mask is soft; the portal must not composite it soft.

    A blurred background hides a fuzzy cut-out.  A *replaced* background does
    the opposite: every part-transparent pixel mixes the real room into the
    scene and reads as a ghost outline around the person.  Measured live, the
    raw mask leaves ~5% of the frame part-transparent.
    """
    from zoomblur.overlay import draw_portal

    height, width = 120, 640
    scene = np.zeros((height, width, 3), dtype=np.uint8)  # the portal scene

    # A 40px linear ramp across a 640px frame, in proportion to the ~45px band
    # a 256-wide inference mask leaves once it is feathered and upscaled to 720p.
    person = np.zeros((height, width), dtype=np.float32)
    person[:, 300:340] = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    person[:, 340:] = 1.0

    def blend_fraction():
        canvas = np.full((height, width, 3), 200, dtype=np.uint8)  # "the real room"
        draw_portal(canvas, _full_window(width, height), scene, person)
        return float(np.mean((canvas > 15) & (canvas < 185)))

    blended = blend_fraction()
    # 2% against a measured 1.56%.  The budget is deliberately close to the
    # real figure: a wider one still fails an edge left fully soft (5.2%) but
    # stops noticing _PORTAL_ALPHA_LO/HI being quietly widened, which is the
    # more likely regression.
    assert blended < 0.02, (
        f"{blended:.1%} of the portal is a room/scene blend -- the soft mask "
        f"edge is leaking the real background into the scene"
    )


def test_the_person_cut_out_is_mirrored_with_the_canvas() -> None:
    """The segmenter works in camera coordinates; the preview is mirrored.

    Miss this flip and the cut-out lands reflected about the frame centre --
    the real room kept in a person-shaped blob on one side, the actual person
    replaced by scene on the other.
    """
    from zoomblur.overlay import draw_portal

    height, width = 40, 100
    # The person occupies the left half of the *camera* frame, so on a
    # mirrored canvas they appear on the right.
    person = np.zeros((height, width), dtype=np.float32)
    person[:, : width // 2] = 1.0

    canvas = np.full((height, width, 3), 200, dtype=np.uint8)  # the real room
    scene = np.zeros((height, width, 3), dtype=np.uint8)       # the portal scene
    draw_portal(canvas, _full_window(width, height), scene, person, mirrored=True)

    left, right = canvas[:, : width // 2], canvas[:, width // 2 :]
    assert right.mean() > 190, "the person should be kept on the mirrored side"
    assert left.mean() < 15, "the background should be replaced on the other side"


# --- the 3D mesh warp -----------------------------------------------------


def _canonical_mesh_pose(width, height, rotation=(0.0, 0.0, 0.0), depth=600.0):
    """A pose whose tracked mesh is *exactly* the canonical face, projected.

    With the real face equal to the model, the warp has nothing to deform, so
    the 3D path must reproduce the flat one, and any drift is a bug in the warp
    rather than a real difference between faces.

    ``rotation`` is applied *on top of* an upright base.  The model has +y up
    and image space has +y down, so a bare ``rvec=0`` renders the face upside
    down -- which silently inverts triangle winding and calibrated the
    back-face cull backwards once already.  Real solved poses sit near this
    base (measured: about (2.6, -0.2, 1.3) for a turned head).
    """
    import cv2

    from zoomblur.faces import FacePose, _camera_matrix, canonical_face_mesh

    verts = canonical_face_mesh()[0]
    upright = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
    rvec = cv2.Rodrigues(
        cv2.Rodrigues(np.array(rotation, dtype=np.float64))[0] @ upright
    )[0].reshape(3)
    tvec = np.array([0.0, 0.0, depth], dtype=np.float64)
    projected = cv2.projectPoints(
        verts, rvec, tvec, _camera_matrix(width, height), np.zeros((4, 1))
    )[0].reshape(-1, 2).astype(np.float32)
    return FacePose(
        rotation=tuple(float(v) for v in rvec), translation=(0.0, 0.0, depth),
        anchors=((0.0, 0.0),) * 6, mesh=projected,
    )


def _drawn_bbox(canvas, before):
    changed = np.any(canvas != before, axis=2)
    ys, xs = np.nonzero(changed)
    assert xs.size, "nothing was drawn"
    return float(xs.max() - xs.min()), float(ys.max() - ys.min())


@pytest.mark.parametrize("scale", [1.0, 2.0, 6.0])
def test_the_3d_warp_covers_the_same_artwork_as_the_flat_one(scale) -> None:
    """The whole artwork reaches the screen at every scale, not just some of it.

    A skirt built from fixed expansion factors cannot promise this: the artwork
    grows with --face-mask-scale and the skirt does not, so past some scale the
    warp silently clips the outside of the mask (measured: 29% of it gone at
    scale 6) while still looking plausible.

    The bound is one-sided on purpose.  The warp must never come out *smaller*
    than the billboard -- that is clipping -- but it is expected to come out
    somewhat larger, because the flat path lays the artwork on a plane while
    this one lays it on a surface: the nose sits ~31mm nearer the camera than
    the plane does and so projects bigger.  Demanding equality would be
    demanding that the 3D warp do nothing.
    """
    from zoomblur.overlay import draw_face_mask, draw_face_mask_3d

    width, height = 640, 480
    # Back the camera off in step with the artwork, so the mask always lands
    # well inside the frame.  Otherwise at a large scale both paths are clipped
    # by the frame edge to the same width and the comparison is vacuous --
    # it cannot see a skirt that clips, because the frame clips first.
    pose = _canonical_mesh_pose(width, height, depth=600.0 * scale)
    mask = _eyed_mask()
    quad = _full_window(width, height)

    flat = _grey(width, height)
    before = flat.copy()
    draw_face_mask(flat, pose, mask, quad=quad, scale=scale)
    flat_w, flat_h = _drawn_bbox(flat, before)

    warped = _grey(width, height)
    draw_face_mask_3d(warped, pose, mask, quad=quad, scale=scale)
    warp_w, warp_h = _drawn_bbox(warped, before)

    for axis, warped_px, flat_px in (("wide", warp_w, flat_w), ("tall", warp_h, flat_h)):
        ratio = warped_px / flat_px
        assert ratio > 0.95, (
            f"scale {scale}: warp is {warped_px:.0f}px {axis}, flat is "
            f"{flat_px:.0f}px ({ratio:.2f}x) -- the skirt is clipping the artwork"
        )
        assert ratio < 1.35, (
            f"scale {scale}: warp is {warped_px:.0f}px {axis} against a "
            f"{flat_px:.0f}px billboard ({ratio:.2f}x) -- surface relief should "
            f"be a bulge, not a blow-up"
        )


def test_the_3d_warp_follows_a_face_that_is_not_the_canonical_one() -> None:
    """It must actually deform, or it is an expensive way to draw a billboard."""
    from zoomblur.overlay import draw_face_mask_3d

    width, height = 640, 480
    pose = _canonical_mesh_pose(width, height)
    mask = _eyed_mask()
    quad = _full_window(width, height)

    canonical = _grey(width, height)
    draw_face_mask_3d(canonical, pose, mask, quad=quad)

    # The same head, with a jaw pushed 25px lower: a real face the model does
    # not describe.  Only the lower third moves, so the top of the mask should
    # be untouched and the bottom should not be.
    from dataclasses import replace

    moved = pose.mesh.copy()
    lower = moved[:, 1] > np.median(moved[:, 1])
    moved[lower, 1] += 25.0
    deformed = _grey(width, height)
    draw_face_mask_3d(deformed, replace(pose, mesh=moved), mask, quad=quad)

    assert not np.array_equal(canonical, deformed), "the warp ignored the mesh"


def test_the_3d_warp_falls_back_to_the_flat_mask_without_a_mesh() -> None:
    """No mesh, no warp -- but still a mask, not a blank frame."""
    from dataclasses import replace

    from zoomblur.overlay import draw_face_mask, draw_face_mask_3d

    width, height = 640, 480
    pose = _canonical_mesh_pose(width, height)
    mask = _eyed_mask()
    quad = _full_window(width, height)

    flat = _grey(width, height)
    draw_face_mask(flat, pose, mask, quad=quad)

    fell_back = _grey(width, height)
    draw_face_mask_3d(fell_back, replace(pose, mesh=None), mask, quad=quad)

    assert np.array_equal(flat, fell_back), "the fallback is not the flat mask"


def test_the_3d_warp_survives_a_mask_larger_than_the_frame() -> None:
    """Triangles reaching outside the ROI must clip, not crash.

    At a large scale a single triangle's bounding box can exceed the whole
    region being drawn into, which used to index a truncated scratch buffer
    and raise ``IndexError`` mid-frame.
    """
    from zoomblur.overlay import draw_face_mask_3d

    width, height = 200, 150  # deliberately smaller than the warped artwork
    pose = _canonical_mesh_pose(width, height, depth=250.0)
    canvas = _grey(width, height)
    draw_face_mask_3d(canvas, pose, _eyed_mask(), quad=_full_window(width, height),
                      scale=6.0)
    assert (canvas != 90).any(), "nothing drawn"


def test_triangles_facing_away_are_culled() -> None:
    """Back-face culling, tested where it can actually be observed.

    An end-to-end version of this was tried and deleted: on a synthetic mesh
    the skirt covers the same region the culled triangles would, so the render
    is unchanged and the test passed with culling removed.  The winding filter
    itself is testable, so that is what is tested.

    That culling must not reach the skirt is already covered -- culling
    everything fails
    :func:`test_the_3d_warp_covers_the_same_artwork_as_the_flat_one` at every
    scale, because the outside of the artwork vanishes.
    """
    from zoomblur.overlay import front_facing

    points = np.array([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)],
                      dtype=np.float32)
    clockwise = np.array([[0, 1, 2]], dtype=np.int32)         # one winding
    anticlockwise = np.array([[0, 2, 1]], dtype=np.int32)     # the other
    both = np.vstack([clockwise, anticlockwise])

    kept = front_facing(points, both)
    assert len(kept) == 1, f"expected one facing triangle, kept {len(kept)}"

    # Mirroring the canvas reverses every winding, so the survivor swaps.
    kept_mirrored = front_facing(points, both, mirrored=True)
    assert len(kept_mirrored) == 1
    assert not np.array_equal(kept, kept_mirrored), (
        "mirroring must flip which winding counts as front-facing, or the "
        "mask culls exactly the triangles it should keep in a mirrored preview"
    )


@pytest.mark.parametrize("mirrored", [False, True])
def test_the_face_of_the_mask_survives_culling(mirrored) -> None:
    """The cull must keep the near side, not delete it.

    This is the failure the extent tests cannot see: with the sign inverted,
    every face-mesh triangle is culled and only the skirt draws -- the cowl
    renders as a rim around a bare face, correct in size and position, with
    nothing in the middle.  It showed up only in the mirrored preview, because
    mirroring reverses the winding a second time.
    """
    from zoomblur.overlay import draw_face_mask_3d

    width, height = 640, 480
    pose = _canonical_mesh_pose(width, height)
    canvas = _grey(width, height)
    before = canvas.copy()
    draw_face_mask_3d(canvas, pose, _eyed_mask(), quad=_full_window(width, height),
                      mirrored=mirrored)

    # The middle of the face, well inside the mesh's silhouette.
    eyes = _projected_eyes(width, height, pose)
    mid = (eyes[0] + eyes[1]) / 2.0
    if mirrored:
        mid[0] = (width - 1) - mid[0]
    x, y = int(round(mid[0])), int(round(mid[1]))
    patch = np.any(canvas[y - 12:y + 12, x - 12:x + 12]
                   != before[y - 12:y + 12, x - 12:x + 12], axis=2)
    assert patch.mean() > 0.5, (
        f"mirrored={mirrored}: the middle of the face is bare -- the cull is "
        f"keeping the far side and discarding the near one"
    )


# --- declared fit (sidecar) -----------------------------------------------


def _solid_mask(width=400, height=600):
    """An opaque plate with no holes at all -- a full mask, like Jerry."""
    plate = np.zeros((height, width, 4), dtype=np.uint8)
    plate[:, :, :3] = 200
    plate[:, :, 3] = 255
    return plate


def test_a_solid_mask_can_declare_where_its_eyes_are(tmp_path) -> None:
    """A full mask has painted eyes and no holes, so nothing is measurable.

    Without this it falls back to a guess and lands wherever that guess says.
    The shipped Jerry mask is exactly this case: its two largest bright blobs
    are its *ears*, so no amount of pixel cleverness finds its eyes.
    """
    import json

    from zoomblur.overlay import _DEFAULT_FIT, load_mask_fit, mask_fit

    plate = _solid_mask()
    art = tmp_path / "jerry.png"
    cv2.imwrite(str(art), plate)

    assert mask_fit(plate) == _DEFAULT_FIT, "a solid plate has nothing to measure"

    (tmp_path / "jerry.json").write_text(json.dumps({
        "eye_left": [120.0, 400.0], "eye_right": [280.0, 400.0],
    }))
    centre, eye_row, head_width = load_mask_fit(str(art), plate)
    assert centre == pytest.approx(200 / 400, abs=0.01)
    assert eye_row == pytest.approx(400 / 600, abs=0.01)
    assert head_width == pytest.approx(1.0, abs=0.01)


def test_a_broken_sidecar_falls_back_instead_of_stopping_the_camera(tmp_path, caplog) -> None:
    """Bad metadata is a warning and a measurement, never a dead feed."""
    import logging

    from zoomblur.overlay import load_mask_fit, mask_fit

    plate = _solid_mask()
    art = tmp_path / "jerry.png"
    cv2.imwrite(str(art), plate)

    for broken in ('{"eye_left": [1,2]}', "not json at all", '{"eye_left": "x", "eye_right": 3}'):
        (tmp_path / "jerry.json").write_text(broken)
        with caplog.at_level(logging.WARNING):
            assert load_mask_fit(str(art), plate) == mask_fit(plate), broken


def test_an_asset_without_a_sidecar_is_still_measured() -> None:
    """The cut-out path must keep working -- the shipped cowl has no sidecar."""
    from zoomblur.overlay import load_mask_fit, mask_fit

    cut_out = _eyed_mask()
    assert load_mask_fit("/nonexistent/cowl.png", cut_out) == mask_fit(cut_out)
    assert load_mask_fit(None, cut_out) == mask_fit(cut_out)
