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
    """The two attributes :class:`PreviewWindow` actually reads."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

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
