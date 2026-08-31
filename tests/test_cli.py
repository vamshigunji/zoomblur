"""Tests for :mod:`zoomblur.cli` — flag surface and the hardware-free commands.

``--check`` touches only detection code.  ``--benchmark --dry-run`` runs the
real pipeline against a monkeypatched camera and the null sink, so no device is
ever opened.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import zoomblur.cli as cli
from zoomblur.cli import build_parser, main
from zoomblur.config import SEGMENTATION_BACKENDS, Settings, load_settings


# --------------------------------------------------------------------------- #
# build_parser
# --------------------------------------------------------------------------- #
def test_parser_defaults_are_all_inert() -> None:
    args = build_parser().parse_args([])
    assert args.list_cameras is False
    assert args.check is False
    assert args.benchmark is None
    assert args.camera is None
    assert args.width is None
    assert args.height is None
    assert args.fps is None
    assert args.blur is None
    assert args.no_blur is False
    assert args.backend is None
    assert args.preview is None  # tri-state: unset means 'keep config'
    assert args.dry_run is False
    assert args.config is None
    assert args.verbose == 0


def test_parser_accepts_every_documented_flag() -> None:
    args = build_parser().parse_args(
        [
            "--camera",
            "2",
            "--width",
            "640",
            "--height",
            "480",
            "--fps",
            "24",
            "--blur",
            "80",
            "--no-blur",
            "--backend",
            "onnx",
            "--no-preview",
            "--dry-run",
            "--benchmark",
            "12",
            "--config",
            "/tmp/zoomblur-test.json",
            "--verbose",
        ]
    )
    assert args.camera == 2
    assert args.width == 640
    assert args.height == 480
    assert args.fps == 24
    assert args.blur == 80
    assert args.no_blur is True
    assert args.backend == "onnx"
    assert args.preview is False
    assert args.dry_run is True
    assert args.benchmark == 12
    assert args.config == "/tmp/zoomblur-test.json"
    assert args.verbose == 1


@pytest.mark.parametrize("flag", ["--list-cameras", "--check"])
def test_mode_flags_are_boolean_switches(flag: str) -> None:
    args = build_parser().parse_args([flag])
    assert getattr(args, flag.lstrip("-").replace("-", "_")) is True


@pytest.mark.parametrize("backend", list(SEGMENTATION_BACKENDS))
def test_every_backend_choice_is_accepted(backend: str) -> None:
    assert build_parser().parse_args(["--backend", backend]).backend == backend


def test_verbose_is_countable() -> None:
    assert build_parser().parse_args(["-vv"]).verbose == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--blur", "500"],
        ["--blur", "-1"],
        ["--fps", "0"],
        ["--width", "10"],
        ["--camera", "-1"],
        ["--backend", "banana"],
        ["--benchmark", "0"],
        ["--benchmark", "not-a-number"],
    ],
)
def test_parser_rejects_out_of_range_values(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_parser_exposes_a_helpful_description() -> None:
    parser = build_parser()
    assert parser.prog
    help_text = parser.format_help()
    for flag in (
        "--list-cameras",
        "--check",
        "--camera",
        "--width",
        "--height",
        "--fps",
        "--blur",
        "--no-blur",
        "--backend",
        "--no-preview",
        "--dry-run",
        "--benchmark",
        "--config",
        "--verbose",
    ):
        assert flag in help_text


# --------------------------------------------------------------------------- #
# --check
# --------------------------------------------------------------------------- #
def test_check_returns_zero_and_prints_a_status_report(
    capsys: pytest.CaptureFixture[str], isolated_config: pathlib.Path
) -> None:
    assert main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "virtual camera" in out
    assert "segmentation" in out
    assert "backends" in out
    # It must say either what works or exactly how to fix what does not.
    assert "available" in out


def test_check_does_not_write_a_config_file(isolated_config: pathlib.Path) -> None:
    assert main(["--check"]) == 0
    assert not isolated_config.exists()


def test_check_suggests_dry_run_when_no_backend_is_available(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, isolated_config: pathlib.Path
) -> None:
    import zoomblur.vcam as vcam

    monkeypatch.setattr(vcam, "_module_installed", lambda _name: False)
    assert main(["--check"]) == 0
    assert "--dry-run" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# --list-cameras
# --------------------------------------------------------------------------- #
def test_list_cameras_never_explodes_without_hardware(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, isolated_config: pathlib.Path
) -> None:
    import zoomblur.capture as capture

    monkeypatch.setattr(capture, "list_cameras", lambda *a, **k: [])
    code = main(["--list-cameras"])
    assert isinstance(code, int)
    assert capsys.readouterr().out.strip()


# --------------------------------------------------------------------------- #
# --benchmark
# --------------------------------------------------------------------------- #
def test_benchmark_runs_against_a_fake_camera_and_the_null_sink(
    capsys: pytest.CaptureFixture[str],
    fake_camera: list[Any],
    tmp_path: pathlib.Path,
) -> None:
    cfg = tmp_path / "config.json"
    code = main(
        [
            "--benchmark",
            "3",
            "--dry-run",
            "--backend",
            "none",
            "--no-preview",
            "--width",
            "320",
            "--height",
            "240",
            "--config",
            str(cfg),
        ]
    )
    assert code == 0

    # The pipeline built exactly one camera, at the requested geometry.
    assert len(fake_camera) == 1
    camera = fake_camera[0]
    assert (camera.width, camera.height) == (320, 240)
    assert camera.reads == 3
    assert camera.closes >= 1

    out = capsys.readouterr().out
    assert "3" in out
    for stage in ("capture", "segment", "blur", "send", "total"):
        assert stage in out.lower()


def test_benchmark_does_not_touch_the_saved_config(
    fake_camera: list[Any], tmp_path: pathlib.Path
) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"blur_strength": 11}), encoding="utf-8")
    assert main(["--benchmark", "2", "--dry-run", "--backend", "none", "--config", str(cfg)]) == 0
    assert load_settings(cfg).blur_strength == 11


def test_benchmark_honours_the_no_blur_flag(fake_camera: list[Any], tmp_path: pathlib.Path) -> None:
    code = main(
        [
            "--benchmark",
            "2",
            "--dry-run",
            "--no-blur",
            "--backend",
            "none",
            "--no-preview",
            "--config",
            str(tmp_path / "config.json"),
        ]
    )
    assert code == 0
    assert fake_camera[0].reads == 2


def test_benchmark_profile_includes_the_track_stage(
    capsys: pytest.CaptureFixture[str],
    fake_camera: list[Any],
    tmp_path: pathlib.Path,
) -> None:
    """Regression guard for cli.py's own copy of ``_STAGES``.

    cli.py keeps a private copy of pipeline.py's ``_STAGES`` tuple (it drives
    both the printed --benchmark profile table and the per-sample dict), so
    it can silently drift out of sync with the pipeline's - which is exactly
    what happened when the track stage was added everywhere except here.
    Checking the tuples match catches any future 3-way divergence directly;
    checking the printed output catches a bug in how cli.py *uses* the tuple.
    """
    from zoomblur.pipeline import _STAGES as pipeline_stages

    assert cli._STAGES == pipeline_stages

    cfg = tmp_path / "config.json"
    code = main(
        [
            "--benchmark",
            "3",
            "--dry-run",
            "--backend",
            "none",
            "--no-preview",
            "--config",
            str(cfg),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "track" in out.lower()


# --------------------------------------------------------------------------- #
# default run
# --------------------------------------------------------------------------- #
def test_a_camera_failure_returns_a_non_zero_code_without_a_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    import zoomblur.capture as capture

    class ExplodingCameraSource:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def open(self) -> None:
            raise capture.CameraError("no camera at index 0; is it in use?")

        def read(self) -> Any:  # pragma: no cover - never reached
            raise AssertionError("read() must not be called")

        def close(self) -> None:
            pass

    monkeypatch.setattr(capture, "CameraSource", ExplodingCameraSource)
    code = main(["--dry-run", "--no-preview", "--config", str(tmp_path / "config.json")])
    assert code != 0

    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert "no camera at index 0" in captured.err
    assert "--list-cameras" in captured.err


def test_a_clean_run_saves_the_effective_settings(
    fake_camera: list[Any], tmp_path: pathlib.Path
) -> None:
    cfg = tmp_path / "config.json"

    # Stop the loop after a couple of frames by making the sink ask to quit.
    import zoomblur.pipeline as pipeline_module

    original_run = pipeline_module.Pipeline.run

    def short_run(self: Any, max_frames: int | None = None) -> Any:
        return original_run(self, max_frames=2)

    pipeline_module.Pipeline.run = short_run  # type: ignore[method-assign]
    try:
        code = main(
            [
                "--dry-run",
                "--no-preview",
                "--blur",
                "23",
                "--backend",
                "none",
                "--config",
                str(cfg),
            ]
        )
    finally:
        pipeline_module.Pipeline.run = original_run  # type: ignore[method-assign]

    assert code == 0
    assert cfg.is_file()
    saved = load_settings(cfg)
    assert saved.blur_strength == 23
    assert saved.show_preview is False
    assert saved.segmentation_backend == "none"


def test_cli_overrides_beat_the_persisted_config(
    fake_camera: list[Any], tmp_path: pathlib.Path
) -> None:
    cfg = tmp_path / "config.json"
    from zoomblur.config import save_settings

    save_settings(Settings(blur_strength=5, width=640, height=480), cfg)

    code = main(
        [
            "--benchmark",
            "1",
            "--dry-run",
            "--backend",
            "none",
            "--blur",
            "90",
            "--config",
            str(cfg),
        ]
    )
    assert code == 0
    # The persisted geometry was used; the flag replaced only the blur.
    camera = fake_camera[0]
    assert (camera.width, camera.height) == (640, 480)


def test_version_flag_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0


# --------------------------------------------------------------------------- #
# lazy imports and teardown
# --------------------------------------------------------------------------- #
def test_check_does_not_import_the_capture_stack() -> None:
    """``--check`` needs neither a camera nor a virtual-camera sink.

    ``main()`` used to import :mod:`zoomblur.capture` (and therefore ``cv2``)
    up front just to have the exception classes on hand, which made the one
    command able to explain a broken install the one command that died on it.
    """
    import subprocess
    import sys

    script = (
        "import sys, zoomblur.cli as cli;"
        "code = cli.main(['--check']);"
        "print('EXIT', code);"
        "print('CAPTURE', 'zoomblur.capture' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(pathlib.Path(__file__).resolve().parent.parent),
    )
    assert result.returncode == 0, result.stderr
    assert "EXIT 0" in result.stdout
    assert "CAPTURE False" in result.stdout


def test_check_reports_a_broken_dependency_instead_of_crashing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stack that cannot even be imported is a finding, not a traceback."""
    import zoomblur.segmentation as segmentation

    def explode() -> Any:
        raise ImportError("No module named 'cv2'")

    monkeypatch.setattr(segmentation, "available_backends", explode)
    assert main(["--check"]) == 0

    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err
    assert "backends    : unknown" in captured.out
    assert "No module named 'cv2'" in captured.out


def test_a_camera_error_is_still_classified_as_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Resolving the exception classes lazily must not lose the mapping."""
    import zoomblur.capture as capture

    class ExplodingCameraSource:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def open(self) -> None:
            raise capture.CameraError("boom")

        def close(self) -> None:
            pass

    monkeypatch.setattr(capture, "CameraSource", ExplodingCameraSource)
    assert main(["--dry-run", "--no-preview", "--config", str(tmp_path / "c.json")]) == 2


def test_the_preview_window_is_closed_and_told_where_to_save(
    fake_camera: list[Any], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window must be destroyed on the way out, and honour ``--config``.

    ``PreviewWindow.close()`` is the only caller of ``cv2.destroyWindow``; and
    its ``s`` key used to write the default profile no matter what ``--config``
    said, clobbering the user's real config.
    """
    import zoomblur.ui as ui_module

    cfg = tmp_path / "profile-a.json"
    built: list[Any] = []

    class FakePreviewWindow:
        def __init__(self, pipeline: Any, *_args: Any, config_path: Any = None) -> None:
            self.config_path = config_path
            self.closed = False
            self.shows = 0
            built.append(self)

        def show(self, _frame: Any, _timings: Any) -> bool:
            self.shows += 1
            return self.shows < 2  # ask to quit on the second frame

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(ui_module, "PreviewWindow", FakePreviewWindow)
    assert main(["--dry-run", "--backend", "none", "--config", str(cfg)]) == 0

    assert len(built) == 1
    assert built[0].closed is True
    assert built[0].config_path == cfg


# --------------------------------------------------------------------------- #
# Flags and paths that had no coverage at all
# --------------------------------------------------------------------------- #


def test_preview_is_reversible_in_both_directions() -> None:
    """--no-preview persists, so there must be a way back.

    Before --preview existed, a single --no-preview run left the user with no
    window - and therefore no key and no trackbar - and the only remedy was
    hand-editing the config file.
    """
    parser = build_parser()
    assert parser.parse_args([]).preview is None
    assert parser.parse_args(["--no-preview"]).preview is False
    assert parser.parse_args(["--preview"]).preview is True


def test_the_newest_flags_are_in_the_parser() -> None:
    parser = build_parser()
    args = parser.parse_args(["--debug-overlay", "--allow-multiple"])
    assert args.debug_overlay is True
    assert args.allow_multiple is True
    defaults = parser.parse_args([])
    assert defaults.debug_overlay is False
    assert defaults.allow_multiple is False


def test_a_bad_config_path_is_reported_without_a_traceback(capsys) -> None:
    """Config resolution used to run outside main()'s try block.

    `--config '~nosuchuser/x.json'` raised RuntimeError from expanduser() and
    escaped as a traceback on every subcommand, including --check.
    """
    code = cli.main(["--config", "~nosuchuser/cfg.json", "--check"])
    captured = capsys.readouterr()
    assert code != 0
    assert "Traceback" not in captured.err
    assert "config path" in captured.err


def test_dry_run_is_not_refused_by_the_instance_lock() -> None:
    """--dry-run publishes nothing, so it cannot contend for the device.

    --check recommends it as the workaround when another instance holds the
    camera, so refusing it made that advice self-contradictory.
    """
    import zoomblur.lock as lock_module

    with lock_module.single_instance():
        # Held by "another instance"; a dry run must still be allowed through.
        with cli._instance_guard(False, needed=False):
            pass


def test_a_publishing_benchmark_respects_the_lock() -> None:
    """Without --dry-run the benchmark opens the real sink, so it must contend."""
    import zoomblur.lock as lock_module

    with lock_module.single_instance():
        with pytest.raises(SystemExit):
            with cli._instance_guard(False, needed=True):
                pass


# --------------------------------------------------------------------------- #
# hand tracking flags
# --------------------------------------------------------------------------- #
def test_track_hands_flag_turns_tracking_on() -> None:
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args(["--track-hands"])
    settings = _apply_overrides(Settings().clamped(), args)
    assert settings.hand_tracking is True


def test_no_track_hands_flag_turns_tracking_off() -> None:
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args(["--no-track-hands"])
    saved = Settings(hand_tracking=True).clamped()
    assert _apply_overrides(saved, args).hand_tracking is False


def test_tracking_is_untouched_when_neither_flag_is_given() -> None:
    """Like --preview, the flag is persisted, so absence must mean 'keep'."""
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args([])
    saved = Settings(hand_tracking=True).clamped()
    assert _apply_overrides(saved, args).hand_tracking is True


def test_max_hands_flag_is_range_checked() -> None:
    import pytest

    from zoomblur.cli import build_parser

    assert build_parser().parse_args(["--max-hands", "3"]).max_hands == 3
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--max-hands", "9"])


def test_check_reports_hand_tracking(capsys, tmp_path, monkeypatch) -> None:
    from zoomblur.cli import _cmd_check

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    _cmd_check()
    out = capsys.readouterr().out
    assert "hand tracking" in out


def test_check_probes_hand_backends_deeply(monkeypatch, tmp_path) -> None:
    """I2: --check must ask for the deep (out-of-process) probe.

    The ledger records this as a MUST: the cheap form (deep=False) can return
    ['mediapipe', 'none'] on a machine whose mediapipe build aborts, while the
    deep form correctly returns ['none'] -- the cheap one would have --check
    confidently advertise a backend that kills the process.  "hand tracking"
    appearing in the output is unconditional text and cannot prove this;
    assert the call itself instead.
    """
    import importlib.util

    import zoomblur.hands as hands_module
    from zoomblur.cli import _cmd_check

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_HAND_MODEL", raising=False)
    # Keep this hermetic and fast regardless of whether mediapipe is actually
    # installed on the machine running the suite.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    calls: list[bool] = []

    def fake_available_hand_backends(*, deep: bool = False) -> list[str]:
        calls.append(deep)
        return ["none"]

    monkeypatch.setattr(hands_module, "available_hand_backends", fake_available_hand_backends)
    _cmd_check()
    assert calls == [True]


def test_hand_hint_when_mediapipe_is_absent() -> None:
    from zoomblur.cli import _hand_hint

    lines = "\n".join(_hand_hint(False, None, False))
    assert "pip install" in lines
    assert "reinstall" not in lines.lower()


def test_hand_hint_when_the_model_is_missing() -> None:
    from zoomblur.cli import _hand_hint

    lines = "\n".join(_hand_hint(True, None, False))
    assert "hand_landmarker.task" in lines
    assert "install mediapipe" not in lines  # they already have it


def test_hand_hint_when_the_probe_says_the_build_is_broken() -> None:
    """I1: distinguishes 'this build crashes' from 'not installed'.

    Reproduces the exact case the reviewer found live: mediapipe installed,
    model cached, and the safety probe says the build aborts.  The hint must
    say the build is broken plainly, not repeat the install/model fix the
    user has already done.
    """
    from zoomblur.cli import _hand_hint

    lines = "\n".join(_hand_hint(True, pathlib.Path("/fake/hand_landmarker.task"), False))
    # A probe reports unsafe for two very different reasons -- the build really
    # aborts, or the machine was too busy to finish in time.  The hint must
    # offer the recoverable one first: telling someone mid-setup that there is
    # "no fix available" when re-running is the fix is how people give up.
    assert "--check" in lines, "the recoverable case is not offered"
    assert "no fix" not in lines.lower()
    assert "aborts" in lines, "the unrecoverable case is not explained"
    assert "pip install" not in lines
    assert "Drop hand_landmarker.task" not in lines


def test_hand_hint_when_everything_works() -> None:
    from zoomblur.cli import _hand_hint

    assert _hand_hint(True, pathlib.Path("/fake/hand_landmarker.task"), True) == []


def test_preview_key_legend_stays_in_sync(capsys) -> None:
    """Third stale-copy instance on this branch (_STAGES was the second, M7).

    ui._LEGEND is the source of truth for the preview keys. cli.py restates
    it twice more -- the startup banner and --help's epilog -- because
    build_parser() must stay cv2-free for --help to stay instant, so neither
    copy can just import ui._LEGEND. Guard both by key instead of by string,
    so the next key added to _LEGEND fails this instead of shipping silently.
    """
    import re
    import types

    from zoomblur.cli import _describe_start
    from zoomblur.ui import _LEGEND

    keys = [token.split()[0] for token in _LEGEND.split(" | ")]

    def _has_key(text: str, key: str) -> bool:
        # Word-boundary match for alnum keys: single-letter keys like "t" or
        # "s" are substrings of ordinary words ("strength", "save"), so a
        # plain `key in text` check would pass even with the key missing.
        # "+/-" has no word boundary of its own, so fall back to substring.
        if not key.isalnum():
            return key in text
        return re.search(rf"\b{re.escape(key)}\b", text) is not None

    epilog = build_parser().epilog
    for key in keys:
        assert _has_key(epilog, key), f"{key!r} missing from --help's epilog"

    _describe_start(types.SimpleNamespace(), Settings(show_preview=True).clamped(), "fake")
    banner = capsys.readouterr().out
    for key in keys:
        assert _has_key(banner, key), f"{key!r} missing from the startup banner"


# --------------------------------------------------------------------------- #
# face mask flags
# --------------------------------------------------------------------------- #
def test_face_mask_flag_turns_it_on() -> None:
    from zoomblur.cli import _apply_overrides, build_parser

    args = build_parser().parse_args(["--face-mask"])
    settings = _apply_overrides(Settings().clamped(), args)
    assert settings.face_mask is True


def test_no_face_mask_flag_turns_it_off() -> None:
    from zoomblur.cli import _apply_overrides, build_parser

    args = build_parser().parse_args(["--no-face-mask"])
    saved = Settings(face_mask=True).clamped()
    assert _apply_overrides(saved, args).face_mask is False


def test_face_mask_is_untouched_when_neither_flag_is_given() -> None:
    """Like --track-hands, the flag is persisted, so absence must mean 'keep'."""
    from zoomblur.cli import _apply_overrides, build_parser

    args = build_parser().parse_args([])
    saved = Settings(face_mask=True).clamped()
    assert _apply_overrides(saved, args).face_mask is True


def test_face_mask_image_flag_sets_the_path() -> None:
    from zoomblur.cli import _apply_overrides, build_parser

    args = build_parser().parse_args(["--face-mask-image", "/tmp/mine.png"])
    settings = _apply_overrides(Settings().clamped(), args)
    assert settings.face_mask_path == "/tmp/mine.png"


def test_face_mask_without_hand_tracking_does_not_warn(
    capsys: pytest.CaptureFixture[str], fake_camera: list[Any], tmp_path: pathlib.Path
) -> None:
    """--face-mask alone must NOT warn about --track-hands any more.

    It used to: the mask once rendered only inside the window two hands frame,
    so --face-mask on its own drew nothing.  That is no longer true -- with
    hand tracking off the whole frame is the window (see
    zoomblur.ui.PreviewWindow._window) -- and a warning telling the user
    nothing will be drawn is now the opposite of what happens."""
    import zoomblur.pipeline as pipeline_module

    original_run = pipeline_module.Pipeline.run

    def short_run(self: Any, max_frames: int | None = None) -> Any:
        return original_run(self, max_frames=1)

    pipeline_module.Pipeline.run = short_run  # type: ignore[method-assign]
    try:
        code = main(
            [
                "--dry-run",
                "--no-preview",
                "--face-mask",
                "--backend",
                "none",
                "--config",
                str(tmp_path / "config.json"),
            ]
        )
    finally:
        pipeline_module.Pipeline.run = original_run  # type: ignore[method-assign]

    assert code == 0
    err = capsys.readouterr().err
    assert "--track-hands" not in err, (
        "stale warning: --face-mask works on its own now"
    )


def test_face_mask_with_hand_tracking_does_not_warn(
    capsys: pytest.CaptureFixture[str], fake_camera: list[Any], tmp_path: pathlib.Path
) -> None:
    import zoomblur.pipeline as pipeline_module

    original_run = pipeline_module.Pipeline.run

    def short_run(self: Any, max_frames: int | None = None) -> Any:
        return original_run(self, max_frames=1)

    pipeline_module.Pipeline.run = short_run  # type: ignore[method-assign]
    try:
        code = main(
            [
                "--dry-run",
                "--no-preview",
                "--face-mask",
                "--track-hands",
                "--backend",
                "none",
                "--config",
                str(tmp_path / "config.json"),
            ]
        )
    finally:
        pipeline_module.Pipeline.run = original_run  # type: ignore[method-assign]

    assert code == 0
    err = capsys.readouterr().err
    assert "--track-hands" not in err


def test_check_reports_face_mask(capsys, tmp_path, monkeypatch) -> None:
    from zoomblur.cli import _cmd_check

    monkeypatch.setenv("ZOOMBLUR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ZOOMBLUR_FACE_MODEL", raising=False)
    _cmd_check()
    out = capsys.readouterr().out
    assert "face mask" in out


def test_check_probes_face_backends_deeply(monkeypatch, capsys) -> None:
    """--check must use the deep probe: the cheap form can advertise a backend
    that aborts the process, which is exactly what --check exists to prevent."""
    import zoomblur.faces as faces_module
    from zoomblur import cli

    calls: list = []

    def _spy(*, deep=False):
        calls.append(deep)
        return ["none"]

    monkeypatch.setattr(faces_module, "available_face_backends", _spy)
    cli._cmd_check()
    assert True in calls, "--check did not use deep=True"


def test_face_hint_when_mediapipe_is_absent() -> None:
    from zoomblur.cli import _face_hint

    lines = "\n".join(_face_hint(False, None, False))
    assert "pip install" in lines
    assert "reinstall" not in lines.lower()


def test_face_hint_when_the_model_is_missing() -> None:
    from zoomblur.cli import _face_hint

    lines = "\n".join(_face_hint(True, None, False))
    assert "face_landmarker.task" in lines
    assert "install mediapipe" not in lines  # they already have it


def test_face_hint_when_the_probe_says_the_build_is_broken() -> None:
    from zoomblur.cli import _face_hint

    lines = "\n".join(_face_hint(True, pathlib.Path("/fake/face_landmarker.task"), False))
    # A probe reports unsafe for two very different reasons -- the build really
    # aborts, or the machine was too busy to finish in time.  The hint must
    # offer the recoverable one first: telling someone mid-setup that there is
    # "no fix available" when re-running is the fix is how people give up.
    assert "--check" in lines, "the recoverable case is not offered"
    assert "no fix" not in lines.lower()
    assert "aborts" in lines, "the unrecoverable case is not explained"
    assert "pip install" not in lines
    assert "Drop face_landmarker.task" not in lines


def test_face_hint_when_everything_works() -> None:
    from zoomblur.cli import _face_hint

    assert _face_hint(True, pathlib.Path("/fake/face_landmarker.task"), True) == []


# --- --batman-mode --------------------------------------------------------


def _settings_for(argv: list[str]):
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    args = build_parser().parse_args(argv)
    return _apply_overrides(Settings().clamped(), args)


def test_batman_mode_turns_the_whole_thing_on() -> None:
    """One flag, or the feature is a six-flag incantation nobody remembers."""
    settings = _settings_for(["--batman-mode"])

    assert settings.face_mask is True
    assert settings.face_mask_3d is True
    assert settings.portal_scene, "no scene behind you"
    assert settings.augment_output is True, "the meeting would see none of it"
    assert settings.blur_enabled is False


def test_batman_modes_assets_actually_ship() -> None:
    """The preset points at bundled files, not at whatever was on one laptop.

    A preset naming a path that only exists on the machine it was written on is
    worse than no preset: it fails at the point of use, with a blank effect and
    no error.
    """
    settings = _settings_for(["--batman-mode"])

    for label, raw in (("cowl", settings.face_mask_path),
                       ("scene", settings.portal_scene)):
        path = pathlib.Path(raw)
        assert path.is_file(), f"{label} missing: {raw}"
        assert "zoomblur" in path.parts, f"{label} is not bundled with the package"


def test_an_explicit_flag_still_beats_the_preset() -> None:
    """A preset is a set of defaults, never the last word.

    --batman-mode --no-augment-output has to mean what it says, or you cannot
    try the look privately before inflicting it on a meeting.
    """
    settings = _settings_for(["--batman-mode", "--no-augment-output"])
    assert settings.augment_output is False

    settings = _settings_for(["--batman-mode", "--no-face-mask-3d"])
    assert settings.face_mask_3d is False
    assert settings.face_mask is True, "the rest of the preset should survive"

    settings = _settings_for(["--batman-mode", "--face-mask-scale", "2.5"])
    assert settings.face_mask_scale == pytest.approx(2.5)


def test_batman_mode_is_off_unless_asked() -> None:
    settings = _settings_for([])
    assert settings.face_mask is False
    assert settings.augment_output is False


def test_batman_mode_draws_without_hands_in_shot() -> None:
    """The preset must not be invisible on a config that has hands tracked.

    With hand tracking on and no hands raised there is no window, so every
    effect draws nothing -- indistinguishable from the feature being broken.
    A saved config carrying hand_tracking=True must not be able to do that to
    a preset whose whole point is "turn it all on".
    """
    from zoomblur.cli import _apply_overrides, build_parser
    from zoomblur.config import Settings

    persisted = Settings(hand_tracking=True).clamped()
    args = build_parser().parse_args(["--batman-mode"])
    settings = _apply_overrides(persisted, args)
    assert settings.hand_tracking is False

    # ...and asking for the portal explicitly still works.
    args = build_parser().parse_args(["--batman-mode", "--track-hands"])
    assert _apply_overrides(persisted, args).hand_tracking is True


def test_check_names_a_missing_bundled_asset(
    capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    """A packaging mistake must be named, not felt.

    The face mesh is loaded at import time and the preset's artwork at first
    draw, so a missing file surfaces as an ImportError or a silently blank
    effect. --check is the command people run when something is off, so it is
    where the file name belongs.
    """
    from zoomblur.cli import _report_bundled_assets

    _report_bundled_assets()
    healthy = capsys.readouterr().out
    assert "MISSING" not in healthy, healthy
    assert "cowl.png" not in healthy, "healthy output should not name paths"

    # Point everything at files that are not there.
    import zoomblur.cli as cli_module

    monkeypatch.setattr(cli_module, "__file__", "/nonexistent/zoomblur/cli.py")
    monkeypatch.setattr(cli_module, "_PRESETS", {
        "ghost": {"face_mask_path": "/nonexistent/mask.png",
                  "portal_scene": "/nonexistent/scene.jpg"},
    })
    _report_bundled_assets()
    broken = capsys.readouterr().out
    assert broken.count("MISSING") == 3, broken
    assert "canonical_face.npz" in broken
    assert "mask.png" in broken
    assert "pip install -e ." in broken


@pytest.mark.parametrize("look", ["batman", "jerry"])
def test_every_bundled_look_turns_the_whole_thing_on(look) -> None:
    """Each preset is one flag, and each one's artwork actually ships."""
    settings = _settings_for([f"--{look}-mode"])

    assert settings.face_mask is True
    assert settings.face_mask_3d is True
    assert settings.augment_output is True, "the meeting would see none of it"
    assert settings.hand_tracking is False, "invisible until both hands are up"
    assert settings.blur_enabled is False

    for label, raw in (("mask", settings.face_mask_path),
                       ("scene", settings.portal_scene)):
        path = pathlib.Path(raw)
        assert path.is_file(), f"{look} {label} missing: {raw}"
        assert "zoomblur" in path.parts, f"{look} {label} is not bundled"


def test_the_looks_do_not_share_artwork() -> None:
    """A copy-paste in _PRESETS would make one look silently wear the other's."""
    batman = _settings_for(["--batman-mode"])
    jerry = _settings_for(["--jerry-mode"])

    assert batman.face_mask_path != jerry.face_mask_path
    assert batman.portal_scene != jerry.portal_scene
