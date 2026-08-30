"""Tests for :mod:`zoomblur.config` — defaults, clamping, and durable I/O."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from zoomblur.config import (
    SEGMENTATION_BACKENDS,
    Settings,
    config_path,
    load_settings,
    save_settings,
)


# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #
def test_defaults_match_the_frozen_interface() -> None:
    s = Settings()
    assert s.camera_index == 0
    assert s.width == 1280
    assert s.height == 720
    assert s.fps == 30
    assert s.blur_strength == 50
    assert s.blur_enabled is True
    assert s.segmentation_backend == "auto"
    assert s.inference_width == 256
    assert s.inference_height == 144
    assert s.mask_feather == 9
    assert s.mask_smoothing == pytest.approx(0.6)
    assert s.high_quality is False
    assert s.show_preview is True
    assert s.mirror_preview is True


def test_defaults_are_already_legal() -> None:
    assert Settings().clamped() == Settings()


def test_convenience_properties() -> None:
    s = Settings(width=640, height=480, inference_width=128, inference_height=96)
    assert s.frame_size == (640, 480)
    assert s.inference_size == (128, 96)


# --------------------------------------------------------------------------- #
# clamping, field by field
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        # camera_index: never negative
        ("camera_index", -5, 0),
        ("camera_index", 3, 3),
        # width / height: 160..3840 and always even
        ("width", 10, 160),
        ("width", 99_999, 3840),
        ("width", 641, 640),
        ("height", 0, 160),
        ("height", 10_000, 3840),
        ("height", 481, 480),
        # fps: 1..60
        ("fps", 0, 1),
        ("fps", -30, 1),
        ("fps", 240, 60),
        # blur strength: 0..100
        ("blur_strength", -10, 0),
        ("blur_strength", 500, 100),
        # inference size: 64..640
        ("inference_width", 1, 64),
        ("inference_width", 5_000, 640),
        ("inference_height", 0, 64),
        ("inference_height", 4_096, 640),
        # feather: odd, 1..31
        ("mask_feather", 0, 1),
        ("mask_feather", 8, 9),
        ("mask_feather", 100, 31),
        # smoothing: 0.0..0.95
        ("mask_smoothing", -1.0, 0.0),
        ("mask_smoothing", 2.0, 0.95),
        # backend: one of the known ids
        ("segmentation_backend", "bogus", "auto"),
        ("segmentation_backend", "  MediaPipe ", "mediapipe"),
        ("segmentation_backend", 17, "auto"),
        # max_hands: 1..4
        ("max_hands", 0, 1),
        ("max_hands", 99, 4),
        # hand_confidence: 0.0..1.0
        ("hand_confidence", -1.0, 0.0),
        ("hand_confidence", 5.0, 1.0),
    ],
)
def test_clamped_coerces_out_of_range_fields(field: str, raw: object, expected: object) -> None:
    clamped = dataclasses.replace(Settings(), **{field: raw}).clamped()
    actual = getattr(clamped, field)
    if isinstance(expected, float):
        assert actual == pytest.approx(expected)
    else:
        assert actual == expected


def test_clamped_rejects_nan_smoothing() -> None:
    assert dataclasses.replace(Settings(), mask_smoothing=float("nan")).clamped().mask_smoothing == 0.6


def test_clamped_coerces_loose_booleans() -> None:
    s = dataclasses.replace(
        Settings(),
        blur_enabled="no",
        high_quality="yes",
        show_preview=0,
        mirror_preview=1,
        hand_tracking="yes",
    ).clamped()
    assert s.blur_enabled is False
    assert s.high_quality is True
    assert s.show_preview is False
    assert s.mirror_preview is True
    assert s.hand_tracking is True


@pytest.mark.parametrize("raw", ["nope", "maybe", [], {}])
def test_clamped_falls_back_to_default_on_non_bool_hand_tracking(raw: object) -> None:
    # _to_bool special-cases bool/int/float (numeric truthiness) and a fixed
    # set of yes/no strings; anything else falls back to the field default.
    assert dataclasses.replace(Settings(), hand_tracking=raw).clamped().hand_tracking is False


def test_clamped_falls_back_on_garbage_types() -> None:
    s = dataclasses.replace(
        Settings(),
        width="not a number",
        fps=None,
        blur_strength=[1],
        hand_tracking=None,
        max_hands={},
        hand_confidence=[1, 2],
    ).clamped()
    assert s.width == 1280
    assert s.fps == 30
    assert s.blur_strength == 50
    assert s.hand_tracking is False
    assert s.max_hands == 2
    assert s.hand_confidence == pytest.approx(0.5)


def test_every_backend_id_survives_clamping() -> None:
    for backend in SEGMENTATION_BACKENDS:
        assert dataclasses.replace(Settings(), segmentation_backend=backend).clamped().segmentation_backend == backend


def test_clamped_returns_a_copy_and_never_mutates() -> None:
    original = dataclasses.replace(Settings(), blur_strength=500)
    clamped = original.clamped()
    assert original.blur_strength == 500
    assert clamped is not original
    assert clamped.blur_strength == 100


def test_replace_clamps_and_rejects_unknown_fields() -> None:
    assert Settings().replace(blur_strength=1000).blur_strength == 100
    with pytest.raises(TypeError):
        Settings().replace(nonsense=1)


# --------------------------------------------------------------------------- #
# config_path
# --------------------------------------------------------------------------- #
def test_config_path_respects_xdg_config_home(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = config_path()
    assert path == tmp_path / "zoomblur" / "config.json"


def test_config_path_falls_back_to_home_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    path = config_path()
    assert path.parts[-3:] == (".config", "zoomblur", "config.json")


# --------------------------------------------------------------------------- #
# round trip
# --------------------------------------------------------------------------- #
def test_json_round_trip_is_lossless(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    original = Settings(
        camera_index=2,
        width=640,
        height=480,
        fps=24,
        blur_strength=77,
        blur_enabled=False,
        segmentation_backend="onnx",
        inference_width=128,
        inference_height=96,
        mask_feather=15,
        mask_smoothing=0.25,
        high_quality=True,
        show_preview=False,
        mirror_preview=False,
    )
    save_settings(original, target)
    assert load_settings(target) == original


def test_saved_file_is_readable_json_with_every_field(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    save_settings(Settings(), target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert set(data) == {f.name for f in dataclasses.fields(Settings)}


def test_saving_clamps_before_writing(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    save_settings(dataclasses.replace(Settings(), blur_strength=999, fps=0), target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["blur_strength"] == 100
    assert data["fps"] == 1


# --------------------------------------------------------------------------- #
# loading hostile input
# --------------------------------------------------------------------------- #
def test_missing_file_yields_defaults(tmp_path: pathlib.Path) -> None:
    assert load_settings(tmp_path / "does-not-exist.json") == Settings()


def test_corrupt_json_yields_defaults(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    target.write_text("{ this is not json", encoding="utf-8")
    assert load_settings(target) == Settings()


def test_truncated_json_yields_defaults(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    target.write_text('{"width": 12', encoding="utf-8")
    assert load_settings(target) == Settings()


def test_non_object_json_yields_defaults(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    target.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_settings(target) == Settings()


def test_unreadable_path_yields_defaults(tmp_path: pathlib.Path) -> None:
    # A directory where a file is expected raises OSError, not FileNotFoundError.
    directory = tmp_path / "config.json"
    directory.mkdir()
    assert load_settings(directory) == Settings()


def test_unknown_keys_are_ignored(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    target.write_text(
        json.dumps({"blur_strength": 12, "banana": True, "__init__": "boom"}),
        encoding="utf-8",
    )
    loaded = load_settings(target)
    assert loaded.blur_strength == 12
    assert loaded.width == Settings().width
    assert not hasattr(loaded, "banana")


def test_loaded_values_are_clamped(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    target.write_text(
        json.dumps(
            {
                "blur_strength": 10_000,
                "width": 3,
                "fps": -1,
                "mask_feather": 8,
                "mask_smoothing": 9.0,
                "segmentation_backend": "nope",
            }
        ),
        encoding="utf-8",
    )
    loaded = load_settings(target)
    assert loaded.blur_strength == 100
    assert loaded.width == 160
    assert loaded.fps == 1
    assert loaded.mask_feather == 9
    assert loaded.mask_smoothing == pytest.approx(0.95)
    assert loaded.segmentation_backend == "auto"


def test_load_settings_uses_config_path_by_default(isolated_config: pathlib.Path) -> None:
    assert load_settings() == Settings()
    save_settings(Settings(blur_strength=7), None)
    assert isolated_config.exists()
    assert load_settings().blur_strength == 7


# --------------------------------------------------------------------------- #
# atomic save
# --------------------------------------------------------------------------- #
def test_save_creates_missing_parent_directories(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "deeply" / "nested" / "dirs" / "config.json"
    save_settings(Settings(), target)
    assert target.is_file()


def test_save_leaves_no_temporary_files_behind(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    save_settings(Settings(), target)
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_save_overwrites_atomically(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "config.json"
    save_settings(Settings(blur_strength=10), target)
    save_settings(Settings(blur_strength=90), target)
    assert load_settings(target).blur_strength == 90
    assert list(tmp_path.iterdir()) == [target]


def test_failed_save_does_not_clobber_the_previous_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    target = tmp_path / "config.json"
    save_settings(Settings(blur_strength=10), target)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        save_settings(Settings(blur_strength=90), target)

    assert load_settings(target).blur_strength == 10
    assert list(tmp_path.iterdir()) == [target]


# --------------------------------------------------------------------------- #
# hand tracking
# --------------------------------------------------------------------------- #
def test_hand_tracking_is_off_by_default() -> None:
    """Tracking is CPU an ordinary blur session should not pay for."""
    assert Settings().hand_tracking is False
    assert Settings().max_hands == 2
    assert Settings().hand_confidence == 0.5


def test_max_hands_is_clamped() -> None:
    assert Settings(max_hands=99).clamped().max_hands == 4
    assert Settings(max_hands=0).clamped().max_hands == 1
    assert Settings(max_hands="nonsense").clamped().max_hands == 2


def test_hand_confidence_is_clamped() -> None:
    assert Settings(hand_confidence=5.0).clamped().hand_confidence == 1.0
    assert Settings(hand_confidence=-1.0).clamped().hand_confidence == 0.0
    assert Settings(hand_confidence=float("nan")).clamped().hand_confidence == 0.5


def test_hand_tracking_coerces_loose_json_values() -> None:
    assert Settings(hand_tracking="yes").clamped().hand_tracking is True
    assert Settings(hand_tracking="off").clamped().hand_tracking is False


def test_hand_settings_round_trip_through_json(tmp_path) -> None:
    path = tmp_path / "config.json"
    original = Settings(hand_tracking=True, max_hands=3, hand_confidence=0.75)
    save_settings(original, path)
    loaded = load_settings(path)
    assert loaded.hand_tracking is True
    assert loaded.max_hands == 3
    assert loaded.hand_confidence == pytest.approx(0.75)


def test_a_config_written_before_this_feature_still_loads(tmp_path) -> None:
    """Old files have none of the three keys; they must load with defaults."""
    path = tmp_path / "config.json"
    path.write_text('{"blur_strength": 42, "camera_index": 1}', encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.blur_strength == 42
    assert loaded.hand_tracking is False
    assert loaded.max_hands == 2


# --------------------------------------------------------------------------- #
# face mask overlay
# --------------------------------------------------------------------------- #
def test_face_mask_is_off_by_default() -> None:
    """Face tracking is CPU an ordinary blur session should not pay for."""
    assert Settings().face_mask is False
    assert Settings().face_mask_path == ""


def test_face_mask_coerces_loose_json_values() -> None:
    assert Settings(face_mask="yes").clamped().face_mask is True
    assert Settings(face_mask="off").clamped().face_mask is False


@pytest.mark.parametrize("raw", ["nope", "maybe", [], {}])
def test_face_mask_falls_back_to_default_on_non_bool(raw: object) -> None:
    assert dataclasses.replace(Settings(), face_mask=raw).clamped().face_mask is False


def test_face_mask_path_is_coerced_to_a_string() -> None:
    assert dataclasses.replace(Settings(), face_mask_path=123).clamped().face_mask_path == "123"


def test_face_settings_round_trip_through_json(tmp_path) -> None:
    path = tmp_path / "config.json"
    original = Settings(face_mask=True, face_mask_path="/tmp/mask.png")
    save_settings(original, path)
    loaded = load_settings(path)
    assert loaded.face_mask is True
    assert loaded.face_mask_path == "/tmp/mask.png"


def test_a_config_written_before_face_tracking_still_loads(tmp_path) -> None:
    """Old files have neither key; they must load with defaults."""
    path = tmp_path / "config.json"
    path.write_text('{"blur_strength": 42, "camera_index": 1}', encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.blur_strength == 42
    assert loaded.face_mask is False
    assert loaded.face_mask_path == ""
