"""Tests for :mod:`zoomblur.overlay` — the fingertip drawing function.

Drawing is pure and synchronous, so these tests assert on pixels directly.
"""

from __future__ import annotations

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
