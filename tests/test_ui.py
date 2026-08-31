"""Tests for :mod:`zoomblur.ui` that need no display server.

Only the pure helpers are exercised: no window is ever created, so these run on
a headless CI runner exactly as they do on a laptop.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pytest

from zoomblur.config import Settings, load_settings
from zoomblur.ui import PreviewWindow


class _StubPipeline:
    """The attributes :class:`PreviewWindow` actually reads."""

    def __init__(self, settings: Settings, fingertips: tuple = (), face_pose: Any = None) -> None:
        self.settings = settings
        self.fingertips = fingertips
        self.face_pose = face_pose

    def update_settings(self, **kwargs: Any) -> Settings:
        self.settings = self.settings.replace(**kwargs)
        return self.settings


# --------------------------------------------------------------------------- #
# the 's' key
# --------------------------------------------------------------------------- #
def test_save_writes_the_config_file_the_window_was_given(tmp_path: pathlib.Path) -> None:
    """``s`` must honour ``--config``, not clobber the default profile."""
    cfg = tmp_path / "profile-a.json"
    window = PreviewWindow(_StubPipeline(Settings(blur_strength=90)), config_path=cfg)

    window._save()

    assert cfg.is_file()
    assert load_settings(cfg).blur_strength == 90


def test_save_without_a_config_path_uses_the_default(
    isolated_config: pathlib.Path,
) -> None:
    window = PreviewWindow(_StubPipeline(Settings(blur_strength=42)))

    window._save()

    assert isolated_config.is_file()
    assert load_settings(isolated_config).blur_strength == 42


# --------------------------------------------------------------------------- #
# HUD compositing
# --------------------------------------------------------------------------- #
def test_shade_darkens_in_place_without_allocating() -> None:
    """The HUD strip is a scale, not a blend against a fresh zero buffer."""
    canvas = np.full((20, 30, 3), 200, dtype=np.uint8)
    before = canvas.copy()

    PreviewWindow._shade(canvas, 5, 12)

    shaded = canvas[5:12]
    assert int(shaded.max()) < 200
    assert int(shaded.min()) > 0  # darkened, not blacked out
    # Rows outside the strip are untouched.
    assert np.array_equal(canvas[:5], before[:5])
    assert np.array_equal(canvas[12:], before[12:])


@pytest.mark.parametrize("top,bottom", [(10, 5), (5, 5), (-4, 0)])
def test_shade_ignores_an_empty_or_inverted_strip(top: int, bottom: int) -> None:
    canvas = np.full((20, 30, 3), 200, dtype=np.uint8)
    PreviewWindow._shade(canvas, top, bottom)
    assert int(canvas.min()) == 200


# --------------------------------------------------------------------------- #
# fingertip overlay
# --------------------------------------------------------------------------- #
def test_t_toggles_hand_tracking() -> None:
    pipeline = _StubPipeline(Settings(hand_tracking=False).clamped())
    window = PreviewWindow(pipeline)

    assert window._handle_key(ord("t")) is True
    assert pipeline.settings.hand_tracking is True
    assert window._handle_key(ord("t")) is True
    assert pipeline.settings.hand_tracking is False


def test_compose_draws_the_fingertips_with_the_mirror_flag() -> None:
    """The canvas is already flipped when the overlay runs, so the mirror flag
    must be passed through or every dot lands on the wrong side."""
    from zoomblur.hands import Fingertips

    hand = Fingertips(tips=((0.25, 0.5),) * 5)
    pipeline = _StubPipeline(
        Settings(mirror_preview=True, hand_tracking=True).clamped(), fingertips=(hand,)
    )

    seen: dict = {}

    def _spy(canvas, hands, *, mirrored=False, radius=6):
        seen["hands"] = hands
        seen["mirrored"] = mirrored
        return canvas

    import zoomblur.overlay as overlay_module

    original = overlay_module.draw_fingertips
    overlay_module.draw_fingertips = _spy
    try:
        window = PreviewWindow(pipeline)
        window.show_hud = False
        window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    finally:
        overlay_module.draw_fingertips = original

    assert seen["hands"] == (hand,)
    assert seen["mirrored"] is True


def test_compose_skips_drawing_when_tracking_is_off() -> None:
    from zoomblur.hands import Fingertips

    pipeline = _StubPipeline(
        Settings(hand_tracking=False, mirror_preview=False).clamped(),
        fingertips=(Fingertips(tips=((0.5, 0.5),) * 5),),
    )
    window = PreviewWindow(pipeline)
    window.show_hud = False

    canvas = window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)

    assert not canvas.any()


def test_the_legend_mentions_the_tracking_key() -> None:
    from zoomblur.ui import _LEGEND

    assert "t" in _LEGEND and "track" in _LEGEND


# --------------------------------------------------------------------------- #
# the 'f' key
# --------------------------------------------------------------------------- #
def test_f_toggles_the_face_mask() -> None:
    pipeline = _StubPipeline(Settings(face_mask=False).clamped())
    window = PreviewWindow(pipeline)

    assert window._handle_key(ord("f")) is True
    assert pipeline.settings.face_mask is True
    assert window._handle_key(ord("f")) is True
    assert pipeline.settings.face_mask is False


def test_compose_draws_the_face_mask_with_the_mirror_flag() -> None:
    """Same wiring bug as fingertips would let it draw: the mirror flag must be
    passed through or the mask lands mirrored the wrong way."""
    pose = object()
    pipeline = _StubPipeline(
        Settings(mirror_preview=True, face_mask=True).clamped(), face_pose=pose
    )

    seen: dict = {}

    def _spy(canvas, tracked_pose, mask_rgba, *, quad=None, mirrored=False, **_kw):
        seen["pose"] = tracked_pose
        seen["mirrored"] = mirrored
        return canvas

    import zoomblur.overlay as overlay_module

    original = overlay_module.draw_face_mask
    overlay_module.draw_face_mask = _spy
    try:
        window = PreviewWindow(pipeline)
        window.show_hud = False
        window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    finally:
        overlay_module.draw_face_mask = original

    assert seen["pose"] is pose
    assert seen["mirrored"] is True


def test_compose_skips_the_face_mask_when_disabled() -> None:
    """A real pose plus a real two-hand window, so the guard being removed
    would genuinely paint the canvas -- not silently no-op because the stub
    pose can't be projected or there is no window to clip into."""
    from zoomblur.faces import FacePose
    from zoomblur.hands import Fingertips

    pose = FacePose(
        rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0), anchors=((0.0, 0.0),) * 6
    )
    two_hands = (
        Fingertips(tips=((0.2, 0.2), (0.2, 0.8))),
        Fingertips(tips=((0.8, 0.2), (0.8, 0.8))),
    )
    pipeline = _StubPipeline(
        Settings(face_mask=False, hand_tracking=False, mirror_preview=False).clamped(),
        fingertips=two_hands,
        face_pose=pose,
    )
    window = PreviewWindow(pipeline)
    window.show_hud = False

    canvas = window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)

    assert not canvas.any()


def test_the_legend_mentions_the_face_key() -> None:
    from zoomblur.ui import _LEGEND

    assert "f" in _LEGEND and "mask" in _LEGEND.lower()


def test_compose_passes_the_hand_window_to_the_face_mask() -> None:
    """No window, no augmentation: the preview must hand draw_face_mask the
    quadrilateral the fingers frame, and None when there isn't one.

    Without this the mask would render across the whole frame again, which is
    precisely the behaviour the window replaced.
    """
    import numpy as np

    import zoomblur.overlay as overlay_module
    from zoomblur.config import Settings
    from zoomblur.hands import Fingertips
    from zoomblur.ui import PreviewWindow

    two = (
        Fingertips(tips=((0.2, 0.2), (0.2, 0.8))),
        Fingertips(tips=((0.8, 0.2), (0.8, 0.8))),
    )
    seen: dict = {}

    def _spy(canvas, pose, mask_rgba, *, quad=None, mirrored=False, **_kw):
        seen["quad"] = quad
        return canvas

    original = overlay_module.draw_face_mask
    overlay_module.draw_face_mask = _spy
    try:
        for label, tips, expect_window in (("two hands", two, True), ("one hand", two[:1], False)):
            pipeline = _StubPipeline(
                Settings(face_mask=True, hand_tracking=True, mirror_preview=False).clamped(),
                fingertips=tips,
                face_pose=object(),
            )
            window = PreviewWindow(pipeline)
            window.show_hud = False
            seen.clear()
            window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
            if expect_window:
                assert seen["quad"] is not None, f"{label}: no window passed"
                assert seen["quad"].shape == (4, 2), f"{label}: window is not a quad"
            else:
                assert seen["quad"] is None, f"{label}: a window was passed with one hand"
    finally:
        overlay_module.draw_face_mask = original


def test_face_mask_covers_the_whole_frame_when_hands_are_not_tracked() -> None:
    """--face-mask on its own is the alignment rig: with hand tracking off
    there is no window concept, so the mask must draw across the frame.

    Without this the mask would be silently invisible whenever the hands are
    not up, which makes checking the fit against a real face impossible.
    """
    import numpy as np

    import zoomblur.overlay as overlay_module
    from zoomblur.config import Settings
    from zoomblur.ui import PreviewWindow

    seen: dict = {}

    def _spy(canvas, pose, mask_rgba, *, quad=None, mirrored=False, **_kw):
        seen["quad"] = quad
        return canvas

    original = overlay_module.draw_face_mask
    overlay_module.draw_face_mask = _spy
    try:
        pipeline = _StubPipeline(
            Settings(face_mask=True, hand_tracking=False, mirror_preview=False).clamped(),
            fingertips=(),  # no hands at all
            face_pose=object(),
        )
        window = PreviewWindow(pipeline)
        window.show_hud = False
        window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    finally:
        overlay_module.draw_face_mask = original

    quad = seen["quad"]
    assert quad is not None, "no window passed with hand tracking off"
    # The whole 96x64 frame, so the clip is a no-op rather than a crop.
    assert quad[:, 0].min() == 0 and quad[:, 0].max() == 96
    assert quad[:, 1].min() == 0 and quad[:, 1].max() == 64


def test_the_portal_covers_the_whole_frame_when_hands_are_not_tracked() -> None:
    """The portal and the mask must agree on where the magic is allowed.

    With hands tracked, both are confined to the finger frame.  With hand
    tracking off there is no frame to speak of, so both apply everywhere --
    a scene gated on a window that can never open would just draw nothing.
    """
    import numpy as np

    import zoomblur.overlay as overlay_module
    from zoomblur.config import Settings
    from zoomblur.ui import PreviewWindow

    seen: dict = {}

    def _spy(canvas, quad, scene_bgr, person_mask, **_kw):
        seen["quad"] = quad
        return canvas

    original = overlay_module.draw_portal
    overlay_module.draw_portal = _spy
    try:
        pipeline = _StubPipeline(
            Settings(
                portal_scene="unused-by-the-spy",
                hand_tracking=False,
                face_mask=False,
                mirror_preview=False,
            ).clamped(),
            fingertips=(),  # no hands at all
        )
        pipeline.person_mask = np.ones((64, 96), dtype=np.float32)
        window = PreviewWindow(pipeline)
        window.show_hud = False
        window._compose(np.zeros((64, 96, 3), dtype=np.uint8), None)
    finally:
        overlay_module.draw_portal = original

    quad = seen.get("quad")
    assert quad is not None, "the portal was skipped with hand tracking off"
    assert quad[:, 0].min() == 0 and quad[:, 0].max() == 96
    assert quad[:, 1].min() == 0 and quad[:, 1].max() == 64
