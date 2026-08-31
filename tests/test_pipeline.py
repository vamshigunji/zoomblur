"""Tests for :mod:`zoomblur.pipeline` — the loop, its stats and its failure modes.

Every collaborator is injected, so no camera, virtual camera or model is ever
touched.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import (
    CountingSegmenter,
    FakeFaceTracker,
    FakeHandTracker,
    FakeSink,
    FakeSource,
    StrictSink,
)
from zoomblur.capture import CameraError
from zoomblur.config import Settings
from zoomblur.pipeline import Pipeline, PipelineError, StageTimings, Stats

_STAGES = ("capture", "segment", "track", "face", "blur", "send", "total")


def _settings(**kwargs: object) -> Settings:
    base = Settings(width=96, height=64, fps=30, blur_strength=60, show_preview=False)
    return base.replace(**kwargs) if kwargs else base


def _pipeline(
    settings: Settings | None = None,
    *,
    source: FakeSource | None = None,
    sink: FakeSink | None = None,
    segmenter: CountingSegmenter | None = None,
    **kwargs: object,
) -> tuple[Pipeline, FakeSource, FakeSink, CountingSegmenter]:
    settings = settings or _settings()
    # Pipeline clamps its settings, so the fake source must be built from the
    # clamped size - a source that delivers anything else is a size mismatch a
    # real sink would reject, and is exercised deliberately elsewhere.
    clamped = settings.clamped()
    source = source or FakeSource(clamped.width, clamped.height)
    sink = sink or FakeSink()
    segmenter = segmenter or CountingSegmenter()
    pipe = Pipeline(settings, source=source, sink=sink, segmenter=segmenter, **kwargs)
    return pipe, source, sink, segmenter


# --------------------------------------------------------------------------- #
# StageTimings / Stats
# --------------------------------------------------------------------------- #
def test_stage_timings_defaults_and_mapping() -> None:
    t = StageTimings()
    assert t.as_dict() == {name: 0.0 for name in _STAGES}
    filled = StageTimings(capture=1.0, segment=2.0, blur=3.0, send=4.0, total=10.0)
    assert filled.as_dict()["blur"] == 3.0


def test_empty_stats_report_zero() -> None:
    stats = Stats()
    assert len(stats) == 0
    assert stats.fps == 0.0
    assert stats.capacity_fps == 0.0
    assert stats.format_line() == "no frames yet"
    assert stats.summary()["frames"] == 0


def test_stats_summary_carries_every_stage() -> None:
    stats = Stats()
    for i in range(5):
        stats.add(StageTimings(capture=1.0, segment=2.0, blur=3.0, send=4.0, total=10.0 + i))
    summary = stats.summary()
    for stage in _STAGES:
        assert stage in summary
        assert set(summary[stage]) == {"mean", "p50", "p95", "max"}
    assert summary["frames"] == 5
    assert summary["total_frames"] == 5
    assert summary["capture"]["mean"] == pytest.approx(1.0)
    assert summary["total"]["max"] == pytest.approx(14.0)
    assert summary["capacity_fps"] == pytest.approx(1000.0 / 12.0)


def test_stats_window_is_rolling() -> None:
    stats = Stats(window=3)
    for i in range(10):
        stats.add(StageTimings(total=float(i)))
    assert len(stats) == 3
    assert stats.total_frames == 10
    assert stats.stage("total")["max"] == pytest.approx(9.0)


def test_stats_reject_an_unknown_stage() -> None:
    with pytest.raises(ValueError):
        Stats().stage("nonsense")


def test_stats_reset() -> None:
    stats = Stats()
    stats.add(StageTimings(total=5.0))
    stats.reset()
    assert len(stats) == 0
    assert stats.total_frames == 0


# --------------------------------------------------------------------------- #
# run()
# --------------------------------------------------------------------------- #
def test_run_sends_exactly_max_frames() -> None:
    pipe, source, sink, segmenter = _pipeline()
    try:
        stats = pipe.run(max_frames=5)
    finally:
        pipe.close()

    assert len(sink.frames) == 5
    assert source.reads == 5
    assert segmenter.calls == 5
    assert pipe.frames_processed == 5
    assert len(stats) == 5


def test_sent_frames_have_the_right_shape_and_dtype() -> None:
    pipe, _source, sink, _seg = _pipeline()
    try:
        pipe.run(max_frames=3)
    finally:
        pipe.close()

    for frame in sink.frames:
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (160, 160, 3)
        assert frame.dtype == np.uint8


def test_run_produces_positive_fps_and_a_full_summary() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    try:
        stats = pipe.run(max_frames=5)
    finally:
        pipe.close()

    assert stats.fps > 0.0
    summary = stats.summary()
    assert summary["fps"] > 0.0
    for stage in _STAGES:
        assert stage in summary
        assert summary[stage]["mean"] >= 0.0
    assert "fps" in stats.format_line()


def test_run_with_zero_or_negative_max_frames_is_a_no_op() -> None:
    pipe, source, sink, _seg = _pipeline()
    try:
        assert isinstance(pipe.run(max_frames=0), Stats)
        assert pipe.run(max_frames=-3) is pipe.stats
    finally:
        pipe.close()
    assert source.reads == 0
    assert sink.frames == []


def test_stop_ends_the_loop_from_a_callback() -> None:
    seen: list[int] = []
    settings = _settings()
    source = FakeSource(settings.width, settings.height)
    sink = FakeSink()

    pipe = Pipeline(
        settings,
        source=source,
        sink=sink,
        segmenter=CountingSegmenter(),
        on_frame=lambda _frame, _timings: (seen.append(1), pipe.stop())[0],
    )
    try:
        pipe.run(max_frames=50)
    finally:
        pipe.close()
    assert len(seen) == 1
    assert len(sink.frames) == 1


def test_on_frame_receives_a_frame_and_timings() -> None:
    captured: list[tuple[np.ndarray, StageTimings]] = []
    pipe, _source, _sink, _seg = _pipeline(on_frame=lambda f, t: captured.append((f, t)))
    try:
        pipe.run(max_frames=2)
    finally:
        pipe.close()

    assert len(captured) == 2
    frame, timings = captured[0]
    assert frame.shape == (160, 160, 3)
    assert isinstance(timings, StageTimings)
    assert timings.total >= 0.0


def test_a_raising_on_frame_callback_does_not_kill_the_loop() -> None:
    def boom(_frame: np.ndarray, _timings: StageTimings) -> None:
        raise RuntimeError("ui exploded")

    pipe, _source, sink, _seg = _pipeline(on_frame=boom)
    try:
        pipe.run(max_frames=3)
    finally:
        pipe.close()
    assert len(sink.frames) == 3


def test_the_sink_is_paced_between_frames() -> None:
    pipe, _source, sink, _seg = _pipeline()
    try:
        pipe.run(max_frames=4)
    finally:
        pipe.close()
    assert sink.sleeps >= 1


# --------------------------------------------------------------------------- #
# blur toggling
# --------------------------------------------------------------------------- #
def test_disabled_blur_skips_segmentation_entirely() -> None:
    pipe, source, sink, segmenter = _pipeline(_settings(blur_enabled=False))
    try:
        pipe.run(max_frames=5)
    finally:
        pipe.close()

    assert segmenter.calls == 0
    assert len(sink.frames) == 5
    assert source.reads == 5


def test_zero_blur_strength_also_skips_segmentation() -> None:
    pipe, _source, sink, segmenter = _pipeline(_settings(blur_strength=0))
    try:
        pipe.run(max_frames=4)
    finally:
        pipe.close()
    assert segmenter.calls == 0
    assert len(sink.frames) == 4


def test_a_full_person_mask_leaves_the_frame_untouched() -> None:
    # A mask of all ones means "everything is the person", so the sink must see
    # the captured frame bit-for-bit.
    settings = _settings(mask_feather=1, mask_smoothing=0.0)
    pipe, source, sink, _seg = _pipeline(settings, segmenter=CountingSegmenter(1.0))
    try:
        pipe.run(max_frames=1)
    finally:
        pipe.close()

    from conftest import make_frame

    assert np.array_equal(sink.frames[0], make_frame(source.width, source.height, seed=1))


def test_a_zero_mask_blurs_the_whole_frame() -> None:
    settings = _settings(blur_strength=100, mask_feather=1, mask_smoothing=0.0)
    pipe, _source, sink, _seg = _pipeline(settings, segmenter=CountingSegmenter(0.0))
    try:
        pipe.run(max_frames=1)
    finally:
        pipe.close()

    from conftest import make_frame

    original = make_frame(96, 64, seed=1)
    assert sink.frames[0].var() < original.var() * 0.5


def test_segmentation_resumes_when_blur_is_switched_back_on() -> None:
    pipe, _source, _sink, segmenter = _pipeline(_settings(blur_enabled=False))
    try:
        pipe.run(max_frames=2)
        assert segmenter.calls == 0
        pipe.update_settings(blur_enabled=True)
        pipe.run(max_frames=2)
    finally:
        pipe.close()
    assert segmenter.calls == 2


# --------------------------------------------------------------------------- #
# update_settings
# --------------------------------------------------------------------------- #
def test_update_settings_clamps_values() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    try:
        updated = pipe.update_settings(blur_strength=5_000)
        assert updated.blur_strength == 100
        assert pipe.settings.blur_strength == 100

        assert pipe.update_settings(blur_strength=-40).blur_strength == 0
        assert pipe.update_settings(mask_feather=8).mask_feather == 9
        assert pipe.update_settings(mask_smoothing=9.0).mask_smoothing <= 0.95
        assert pipe.update_settings(fps=1_000).fps == 60
        assert pipe.update_settings(segmentation_backend="bogus").segmentation_backend == "auto"
    finally:
        pipe.close()


def test_update_settings_rejects_unknown_fields() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    try:
        with pytest.raises(TypeError):
            pipe.update_settings(banana=1)
    finally:
        pipe.close()


def test_update_settings_with_no_arguments_returns_the_current_snapshot() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    try:
        assert pipe.update_settings() == pipe.settings
    finally:
        pipe.close()


def test_update_settings_takes_effect_mid_run() -> None:
    sink = FakeSink()
    segmenter = CountingSegmenter()

    def on_frame(_frame: np.ndarray, _timings: StageTimings) -> None:
        if len(sink.frames) == 2:
            pipe.update_settings(blur_enabled=False)

    pipe = Pipeline(
        _settings(),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=segmenter,
        on_frame=on_frame,
    )
    try:
        pipe.run(max_frames=5)
    finally:
        pipe.close()
    # Segmentation stops once the blur is switched off part-way through.
    assert 0 < segmenter.calls < 5


def test_an_injected_segmenter_is_not_replaced_on_a_backend_change() -> None:
    pipe, _source, _sink, segmenter = _pipeline()
    try:
        pipe.start()
        pipe.update_settings(segmentation_backend="none")
        assert pipe.segmenter is segmenter
        assert segmenter.closes == 0
    finally:
        pipe.close()


def test_the_pipeline_feathers_the_mask_at_inference_scale() -> None:
    """The settings-driven post-processor must see the *small* mask.

    A segmenter that offers ``mask_raw`` hands over the network's 256x144
    output; if the pipeline called ``mask()`` instead it would feather an
    already-feathered 1280x720 mask, which is ~6x the work and makes
    ``mask_feather`` look inert.
    """
    from zoomblur.segmentation import create_segmenter

    segmenter = create_segmenter("none", inference_size=(64, 32))
    # The raw hand-off really is at inference scale, unlike mask().
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    assert segmenter.mask_raw(frame).shape[:2] == (32, 64)
    assert segmenter.mask(frame).shape == (64, 96)

    calls: list[str] = []

    class RecordingSegmenter:
        name = "recording"
        inference_size = (64, 32)

        def mask_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
            calls.append("mask_raw")
            return np.ones((32, 64), dtype=np.float32)

        def mask(self, frame_bgr: np.ndarray) -> np.ndarray:  # pragma: no cover
            calls.append("mask")
            height, width = frame_bgr.shape[:2]
            return np.ones((height, width), dtype=np.float32)

        def close(self) -> None:
            pass

    sink = FakeSink()
    settings = _settings()
    clamped = settings.clamped()
    pipe = Pipeline(
        settings,
        source=FakeSource(clamped.width, clamped.height),
        sink=sink,
        segmenter=RecordingSegmenter(),
    )
    try:
        pipe.run(max_frames=2)
    finally:
        pipe.close()

    assert calls == ["mask_raw", "mask_raw"]
    # ...and the frame still leaves the pipeline at the sink's resolution.
    assert sink.frames[0].shape == (clamped.height, clamped.width, 3)


def test_a_segmenter_without_mask_raw_still_works() -> None:
    """Third-party segmenters that only implement ``mask()`` keep working."""
    pipe, _source, sink, segmenter = _pipeline()
    try:
        pipe.run(max_frames=3)
    finally:
        pipe.close()
    assert segmenter.calls == 3
    assert len(sink.frames) == 3


def test_a_replaced_segmenter_is_not_closed_on_the_calling_thread() -> None:
    """Closing the outgoing segmenter mid-inference would crash native code.

    ``update_settings`` is documented as safe from a UI thread, so it may only
    *retire* the old segmenter; the loop thread closes it once it is provably
    not inside ``mask()``.
    """
    settings = _settings(segmentation_backend="none")
    pipe = Pipeline(settings, source=FakeSource(96, 64), sink=FakeSink())
    try:
        pipe.start()
        old = pipe.segmenter
        pipe._running = True  # pretend a loop thread is live
        pipe.update_settings(inference_width=64, inference_height=64)
        assert pipe.segmenter is not old
        assert old in pipe._retired
        pipe._running = False
        pipe._drain_retired()
        assert pipe._retired == []
    finally:
        pipe.close()


def test_update_settings_rebuilds_the_segmenter_for_a_new_inference_size() -> None:
    """inference_* and high_quality are baked in at construction time."""
    settings = _settings(segmentation_backend="none", inference_width=256, inference_height=144)
    pipe = Pipeline(settings, source=FakeSource(96, 64), sink=FakeSink())
    try:
        pipe.start()
        assert pipe.segmenter.inference_size == (256, 144)
        pipe.update_settings(inference_width=128, inference_height=64)
        assert pipe.segmenter.inference_size == (128, 64)
    finally:
        pipe.close()


def test_the_pipeline_never_mutates_the_caller_settings() -> None:
    original = Settings(width=96, height=64, blur_strength=50)
    pipe = Pipeline(original, source=FakeSource(96, 64), sink=FakeSink(), segmenter=CountingSegmenter())
    try:
        pipe.update_settings(blur_strength=99)
        assert original.blur_strength == 50
    finally:
        pipe.close()


# --------------------------------------------------------------------------- #
# failures
# --------------------------------------------------------------------------- #
def test_a_camera_error_mid_run_is_recorded_and_propagated() -> None:
    """A camera that never comes back still ends the run.

    The pipeline now retries a lost camera (another app grabbed it, USB blip)
    rather than dying on the first failure, but a permanently dead device must
    still surface as CameraError once the retries are spent.
    """
    source = FakeSource(96, 64, fail_at=3)
    pipe, _source, sink, _seg = _pipeline(source=source)
    pipe.reconnect_delay = 0  # no point sleeping through a doomed ladder
    try:
        with pytest.raises(CameraError):
            pipe.run(max_frames=10)

        # 3 real frames, then one held frame per recovery attempt: while the
        # camera is being reopened the sink keeps receiving the last good frame,
        # so the conferencing app shows a held picture instead of freezing.
        assert pipe.frames_processed == 3
        assert len(sink.frames) > 3
        assert all(f.shape == sink.frames[0].shape for f in sink.frames)
        assert isinstance(pipe.last_error, CameraError)
        assert "unplugged" in str(pipe.error_message)
        assert pipe.running is False
    finally:
        pipe.close()


def test_a_single_bad_frame_does_not_kill_the_loop() -> None:
    class FlakySegmenter(CountingSegmenter):
        def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("transient inference glitch")
            return np.ones(frame_bgr.shape[:2], dtype=np.float32)

    segmenter = FlakySegmenter()
    pipe, _source, sink, _seg = _pipeline(segmenter=segmenter)
    try:
        pipe.run(max_frames=4)
    finally:
        pipe.close()

    # Four good frames were delivered even though one attempt blew up.
    assert len(sink.frames) == 4
    assert segmenter.calls == 5


def test_relentless_frame_failures_eventually_raise_pipeline_error() -> None:
    class AlwaysBroken(CountingSegmenter):
        def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
            self.calls += 1
            raise RuntimeError("inference is permanently broken")

    pipe, _source, sink, _seg = _pipeline(segmenter=AlwaysBroken())
    try:
        with pytest.raises(PipelineError):
            pipe.run(max_frames=1000)
        assert sink.frames == []
        assert isinstance(pipe.last_error, PipelineError)
    finally:
        pipe.close()


# --------------------------------------------------------------------------- #
# lifecycle
# --------------------------------------------------------------------------- #
def test_start_is_idempotent_and_keeps_injected_collaborators() -> None:
    pipe, source, sink, segmenter = _pipeline()
    try:
        pipe.start()
        pipe.start()
        assert pipe.source is source
        assert pipe.sink is sink
        assert pipe.segmenter is segmenter
    finally:
        pipe.close()


def test_close_is_idempotent() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    pipe.run(max_frames=2)
    pipe.close()
    pipe.close()
    pipe.close()


def test_close_releases_the_injected_devices_start_had_to_open() -> None:
    """"We close what we opened": a claimed OS device has to be handed back.

    ``start()`` opens an injected source/sink that arrived closed, so a real
    ``VirtualCameraSink`` or ``CameraSource`` would otherwise stay claimed
    after ``close()`` and the next run could not open it.  The segmenter is
    never opened, so it is never closed either.
    """
    pipe, source, sink, segmenter = _pipeline()
    pipe.run(max_frames=2)
    pipe.close()
    assert source.closes == 1
    assert sink.closes == 1
    assert segmenter.closes == 0


def test_an_already_open_injected_collaborator_is_left_alone() -> None:
    """A collaborator that reports ``is_open`` keeps its lifetime to itself."""

    class AlreadyOpenSource(FakeSource):
        is_open = True

    class AlreadyOpenSink(FakeSink):
        is_open = True

    source = AlreadyOpenSource(96, 64)
    sink = AlreadyOpenSink()
    pipe, _source, _sink, _seg = _pipeline(source=source, sink=sink)
    pipe.run(max_frames=2)
    pipe.close()
    assert source.opens == 0
    assert source.closes == 0
    assert sink.opens == 0
    assert sink.closes == 0


def test_a_closed_pipeline_refuses_to_start_again() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    pipe.close()
    with pytest.raises(PipelineError):
        pipe.start()


def test_pipeline_works_as_a_context_manager() -> None:
    settings = _settings()
    sink = FakeSink()
    with Pipeline(
        settings,
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=CountingSegmenter(),
    ) as pipe:
        pipe.run(max_frames=2)
    assert len(sink.frames) == 2


def test_an_injected_sink_is_opened_by_start() -> None:
    pipe, _source, sink, _seg = _pipeline()
    try:
        pipe.start()
    finally:
        pipe.close()
    assert sink.opens == 1


def test_an_injected_source_is_opened_by_start() -> None:
    """A handed-in source must be opened too, exactly like a handed-in sink.

    A real :class:`~zoomblur.capture.CameraSource` raises ``CameraError`` from
    ``read()`` until ``open()`` has run, and the loop treats ``CameraError`` as
    fatal — so skipping this turned "inject your own camera" into an immediate
    crash.
    """
    pipe, source, _sink, _seg = _pipeline()
    try:
        pipe.start()
    finally:
        pipe.close()
    assert source.opens == 1


def test_running_flag_is_false_outside_the_loop() -> None:
    pipe, _source, _sink, _seg = _pipeline()
    try:
        assert pipe.running is False
        pipe.run(max_frames=1)
        assert pipe.running is False
    finally:
        pipe.close()


# --------------------------------------------------------------------------- #
# Capture size drift
#
# A webcam can change format mid-run: on macOS another application opening the
# same camera renegotiates the shared format, turning a 1280x720 feed into
# 640x480 without warning. The sink's geometry is fixed at open, so this used to
# kill the pipeline after 60 consecutive send failures - a feed that goes black
# mid-meeting. Observed live, with Zoom as the other application.
# --------------------------------------------------------------------------- #


def test_a_camera_that_changes_size_mid_run_is_rescaled_not_fatal() -> None:
    """The output must keep the size the sink was opened with."""
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(clamped.width, clamped.height)
    sink = FakeSink()
    pipe, _s, _k, _g = _pipeline(settings, source=source, sink=sink)

    pipe.start()
    pipe.run(max_frames=2)
    # The camera renegotiates to something smaller behind our back.
    source.width, source.height = 160, 160
    pipe.run(max_frames=2)
    pipe.close()

    assert len(sink.frames) == 4
    for frame in sink.frames:
        assert frame.shape == (clamped.height, clamped.width, 3)


def test_a_larger_capture_is_also_conformed() -> None:
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(clamped.width * 2, clamped.height * 2)
    sink = FakeSink()
    pipe, _s, _k, _g = _pipeline(settings, source=source, sink=sink)

    pipe.start()
    pipe.run(max_frames=2)
    pipe.close()

    assert all(f.shape == (clamped.height, clamped.width, 3) for f in sink.frames)


def test_conform_warns_once_per_new_size(caplog) -> None:
    """At 30fps a per-frame warning would be its own outage."""
    import logging

    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(160, 160)
    pipe, _s, _k, _g = _pipeline(settings, source=source, sink=FakeSink())

    with caplog.at_level(logging.WARNING, logger="zoomblur.pipeline"):
        pipe.start()
        pipe.run(max_frames=5)
        pipe.close()

    rescale_warnings = [r for r in caplog.records if "rescaling" in r.getMessage()]
    assert len(rescale_warnings) == 1



# --------------------------------------------------------------------------- #
# Output geometry
#
# The sink's geometry is fixed when it opens and is the only size it accepts.
# A camera that negotiates 640x480 against a 1280x720 request is normal - it is
# exactly what happens when another application already holds the device - and
# conforming frames to the *requested* size instead of the sink's failed every
# send, which is the outage these tests exist to prevent.
# --------------------------------------------------------------------------- #


def test_frames_match_the_sink_when_the_camera_negotiates_a_smaller_size() -> None:
    settings = _settings(width=320, height=240)
    negotiated = (160, 160)
    source = FakeSource(*negotiated)  # actual_size follows width/height
    sink = StrictSink(*negotiated)

    pipe = Pipeline(settings, source=source, sink=sink, segmenter=CountingSegmenter())
    try:
        pipe.run(max_frames=70)  # more than the 60-failure death threshold
    finally:
        pipe.close()

    assert len(sink.frames) == 70
    assert all(f.shape == (negotiated[1], negotiated[0], 3) for f in sink.frames)


def test_frames_match_the_sink_when_the_camera_drifts_mid_run() -> None:
    """The sink cannot be reopened, so a drifting camera is rescaled to it."""
    settings = _settings(width=320, height=240)
    opened_at = (320, 240)
    source = FakeSource(*opened_at)
    sink = StrictSink(*opened_at)

    pipe = Pipeline(settings, source=source, sink=sink, segmenter=CountingSegmenter())
    try:
        pipe.start()
        pipe.run(max_frames=2)
        source.width, source.height = 160, 160  # another app renegotiates
        pipe.run(max_frames=70)
    finally:
        pipe.close()

    assert len(sink.frames) == 72
    assert all(f.shape == (opened_at[1], opened_at[0], 3) for f in sink.frames)


# --------------------------------------------------------------------------- #
# Thread safety
#
# update_settings is documented as safe to call from the UI thread while the
# loop runs, and there is real machinery behind that claim (a lock, a retired-
# segmenter list, and a drain that must happen on the loop thread, because
# closing a segmenter while it is mid-mask() is a crash rather than an
# exception). Nothing exercised it with an actual thread.
# --------------------------------------------------------------------------- #


def test_update_settings_is_safe_while_the_loop_is_running() -> None:
    import threading

    closes: list[int] = []

    class ThreadRecordingSegmenter(CountingSegmenter):
        def close(self) -> None:
            closes.append(threading.get_ident())
            super().close()

    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(clamped.width, clamped.height)
    sink = StrictSink(clamped.width, clamped.height)
    pipe = Pipeline(
        settings, source=source, sink=sink, segmenter=ThreadRecordingSegmenter()
    )

    escaped: list[BaseException] = []
    loop_thread_id: list[int] = []

    def run() -> None:
        loop_thread_id.append(threading.get_ident())
        try:
            pipe.run(max_frames=200)
        except BaseException as exc:  # noqa: BLE001 - the point is to catch any
            escaped.append(exc)

    worker = threading.Thread(target=run)
    pipe.start()
    worker.start()
    try:
        for i in range(120):
            pipe.update_settings(blur_strength=i % 101)
            if i % 20 == 0:
                # forces a segmenter rebuild, exercising the retirement path
                pipe.update_settings(inference_width=192 if i % 40 else 256)
    finally:
        worker.join(timeout=30)
        pipe.close()

    assert not escaped, f"exception escaped the loop thread: {escaped[0]!r}"
    assert not worker.is_alive()
    assert len(sink.frames) == 200
    # An INJECTED segmenter is owned by the caller, so the pipeline never
    # rebuilds or retires it - `closes` staying empty is correct here. What this
    # test pins is that hammering update_settings from another thread while the
    # loop runs neither corrupts the stream nor lets an exception escape. If a
    # segmenter ever is retired, it must be closed on the loop thread.
    assert all(ident == loop_thread_id[0] for ident in closes), (
        "a segmenter was closed off the loop thread"
    )


# --------------------------------------------------------------------------- #
# --debug-overlay
#
# The flag answers one question: is the conferencing app seeing THIS process's
# current frames? Drawing the stamp on the preview too would make that question
# unanswerable, and stamping in place would scribble into CameraSource's
# reusable capture buffer whenever blur is off.
# --------------------------------------------------------------------------- #


class _SolidSource(FakeSource):
    """A uniform mid-grey frame, so any drawn pixel is unambiguous.

    FakeSource emits random noise, whose variance would swamp the stamp.
    """

    def read(self) -> np.ndarray:
        return np.full((self.height, self.width, 3), 128, dtype=np.uint8)


def _has_stamp(frame: np.ndarray) -> bool:
    """True when anything was drawn over the uniform grey."""
    return bool((frame[:110, :320] != 128).any())


def test_the_debug_stamp_reaches_the_sink_but_not_the_preview() -> None:
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    preview: list[np.ndarray] = []
    sink = StrictSink(clamped.width, clamped.height)
    pipe = Pipeline(
        settings,
        source=_SolidSource(clamped.width, clamped.height),
        sink=sink,
        segmenter=CountingSegmenter(),
        debug_overlay=True,
        on_frame=lambda frame, _t: preview.append(frame.copy()),
    )
    try:
        pipe.run(max_frames=2)
    finally:
        pipe.close()

    assert _has_stamp(sink.frames[0]), "the outgoing frame must carry the stamp"
    assert not _has_stamp(preview[0]), "the preview must stay clean"


def test_no_stamp_anywhere_when_the_flag_is_off() -> None:
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    sink = StrictSink(clamped.width, clamped.height)
    pipe = Pipeline(
        settings,
        source=_SolidSource(clamped.width, clamped.height),
        sink=sink,
        segmenter=CountingSegmenter(),
    )
    try:
        pipe.run(max_frames=2)
    finally:
        pipe.close()
    assert not _has_stamp(sink.frames[0])


def test_a_retry_after_failure_reuses_the_injected_source() -> None:
    """_release() must restore injected collaborators, not discard them.

    Nulling them made the next start() construct a real CameraSource and grab
    the physical camera - voiding the injection contract and blocking any
    reconnect design.
    """
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(clamped.width, clamped.height)
    sink = StrictSink(clamped.width, clamped.height)
    pipe = Pipeline(settings, source=source, sink=sink, segmenter=CountingSegmenter())
    try:
        pipe.run(max_frames=2)
        pipe._release()
        assert pipe._source is source, "injected source was discarded"
        assert pipe._sink is sink, "injected sink was discarded"
        assert pipe._owns_source is False
        pipe.run(max_frames=2)  # must not touch real hardware
    finally:
        pipe.close()
    assert len(sink.frames) == 4


def test_a_flapping_camera_warns_on_every_size_change(caplog) -> None:
    import logging

    settings = _settings(width=320, height=240)
    clamped = settings.clamped()
    source = FakeSource(clamped.width, clamped.height)
    pipe = Pipeline(
        settings, source=source, sink=FakeSink(), segmenter=CountingSegmenter()
    )
    with caplog.at_level(logging.WARNING, logger="zoomblur.pipeline"):
        try:
            pipe.start()
            source.width, source.height = 160, 160
            pipe.run(max_frames=2)
            source.width, source.height = clamped.width, clamped.height
            pipe.run(max_frames=2)
            source.width, source.height = 160, 160  # flaps back
            pipe.run(max_frames=2)
        finally:
            pipe.close()

    warnings = [r for r in caplog.records if "rescaling" in r.getMessage()]
    assert len(warnings) == 2, f"expected a warning per change, got {len(warnings)}"


# --------------------------------------------------------------------------- #
# fingertip tracking
# --------------------------------------------------------------------------- #
def _tracking_settings(**kwargs):
    """Base settings with tracking on and a tiny frame, for the tests below."""
    return Settings(
        width=96, height=64, fps=30, hand_tracking=True, **kwargs
    ).clamped()


def test_track_is_a_timed_stage() -> None:
    from zoomblur.pipeline import _STAGES

    assert "track" in _STAGES
    assert _STAGES.index("track") == _STAGES.index("segment") + 1
    assert _STAGES.index("track") < _STAGES.index("blur")


def test_the_tracker_is_called_once_per_frame() -> None:
    from zoomblur.hands import Fingertips

    tracker = FakeHandTracker((Fingertips(tips=((0.5, 0.5),) * 5),))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=3)
    assert tracker.calls == 3


def test_fingertips_are_published_on_the_pipeline() -> None:
    from zoomblur.hands import Fingertips

    hand = Fingertips(tips=((0.25, 0.75),) * 5, handedness="Left", score=0.9)
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=FakeHandTracker((hand,)),
    )
    assert pipeline.fingertips == ()  # valid before the first frame
    with pipeline:
        pipeline.run(max_frames=1)
    assert pipeline.fingertips == (hand,)


def test_the_tracker_sees_the_sharp_frame_not_the_blurred_one() -> None:
    """Tracking a blurred image would be slower to converge and simply wrong."""
    tracker = FakeHandTracker()
    sink = FakeSink()
    pipeline = Pipeline(
        _tracking_settings(blur_strength=100),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=CountingSegmenter(value=0.0),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
    # The frame handed to the tracker is not the one that reached the sink.
    assert not np.array_equal(tracker.frames[0], sink.frames[0])


def test_tracking_disabled_never_calls_the_tracker_and_costs_nothing() -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        Settings(width=96, height=64, hand_tracking=False).clamped(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=3)
    assert tracker.calls == 0
    assert stats.stage("track")["mean"] == 0.0


def test_tracking_runs_even_with_the_blur_off() -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        _tracking_settings(blur_enabled=False),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=2)
    assert tracker.calls == 2


def test_a_permanently_broken_tracker_does_not_stop_the_camera() -> None:
    """The regression test for the failure-counter hazard: routing tracker
    errors through _log_frame_failure would trip _MAX_CONSECUTIVE_FAILURES and
    abort the pipeline, which is the exact opposite of the rule."""
    from zoomblur.pipeline import _MAX_CONSECUTIVE_FAILURES

    frames = _MAX_CONSECUTIVE_FAILURES + 10
    sink = FakeSink()
    tracker = FakeHandTracker(raises=RuntimeError("landmarker exploded"))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=frames)

    assert stats.total_frames == frames
    assert len(sink.frames) == frames
    assert pipeline.last_error is None


def test_a_failing_tracker_leaves_the_previous_fingertips_in_place() -> None:
    from zoomblur.hands import Fingertips

    hand = Fingertips(tips=((0.5, 0.5),) * 5)
    tracker = FakeHandTracker((hand,))
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
        assert pipeline.fingertips == (hand,)
        tracker.raises = RuntimeError("gone")
        pipeline.run(max_frames=1)
        assert pipeline.fingertips == (hand,)


def test_close_closes_an_owned_tracker_but_not_an_injected_one(monkeypatch) -> None:
    tracker = FakeHandTracker()
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        hand_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=1)
    pipeline.close()
    assert tracker.closes == 0  # injected: the caller owns it

    # The other half: a tracker the pipeline built itself (nothing passed as
    # hand_tracker=) must actually be released by close().
    import zoomblur.hands as hands_module

    owned = FakeHandTracker()
    monkeypatch.setattr(hands_module, "create_hand_tracker", lambda *args, **kwargs: owned)
    owned_pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
    )
    with owned_pipeline:
        owned_pipeline.run(max_frames=1)
    owned_pipeline.close()
    assert owned.closes == 1  # owned: the pipeline built it, so close() must release it


def test_turning_tracking_on_mid_run_builds_a_tracker() -> None:
    pipeline = Pipeline(
        Settings(width=96, height=64, hand_tracking=False).clamped(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        assert pipeline.hand_tracker is None
        pipeline.update_settings(hand_tracking=True)
        assert pipeline.hand_tracker is not None
        pipeline.run(max_frames=1)


def test_update_settings_does_not_build_a_tracker_while_tracking_is_off() -> None:
    """I3(a): a disabled feature must never build a tracker on the frame-loop
    thread, whatever else changes in the same update_settings() call.
    """
    pipeline = Pipeline(
        Settings(width=96, height=64, hand_tracking=False).clamped(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        assert pipeline.hand_tracker is None
        pipeline.update_settings(max_hands=4)
        assert pipeline.hand_tracker is None


def test_changing_max_hands_retires_the_old_tracker() -> None:
    pipeline = Pipeline(
        _tracking_settings(max_hands=2),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        first = pipeline.hand_tracker
        pipeline._running = True  # pretend a loop thread is live, like the segmenter test
        pipeline.update_settings(max_hands=4)
        assert first in pipeline._retired  # retired, not closed inline on this thread
        pipeline._running = False
        pipeline.run(max_frames=1)
        assert pipeline.hand_tracker is not first


def test_turning_tracking_off_retires_the_tracker() -> None:
    """I3(b): toggling tracking off retires the tracker through the existing
    _retired hand-off (never closed inline on this thread), mirroring
    test_changing_max_hands_retires_the_old_tracker above.
    """
    pipeline = Pipeline(
        _tracking_settings(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
    )
    with pipeline:
        pipeline.run(max_frames=1)
        first = pipeline.hand_tracker
        assert first is not None
        pipeline._running = True  # pretend a loop thread is live
        pipeline.update_settings(hand_tracking=False)
        assert pipeline.hand_tracker is None
        assert first in pipeline._retired  # retired, not closed inline on this thread
        pipeline._running = False
        pipeline._drain_retired()
        assert pipeline._retired == []


@pytest.mark.parametrize("blur_enabled", [True, False])
def test_tracking_does_not_change_the_outgoing_frame(blur_enabled: bool) -> None:
    """The spec's load-bearing promise: the tracker reads, never writes.

    Nobody in the meeting may see anything. Run the same seeded source twice —
    tracking (hand and face) off, then on with a hand tracker that *writes*
    into the frame it is handed — and require the frames that reached the
    sink to be byte-identical, with blur on or off.  Real trackers never
    write to their input, but this test does not trust that -- it proves the
    pipeline protects the outgoing frame regardless (see I5 in the final
    review: with blur off, ``output = frame`` is the exact array a writing
    tracker was handed, so a fake that never writes cannot catch a pipeline
    that fails to isolate it).  Face tracking is exercised alongside hand
    tracking here so the same byte-identical guarantee is proven with the
    face stage on too.
    """
    frames: dict[bool, list[np.ndarray]] = {}
    for tracking in (False, True):
        sink = FakeSink()
        pipeline = Pipeline(
            Settings(
                width=96,
                height=64,
                hand_tracking=tracking,
                face_mask=tracking,
                blur_enabled=blur_enabled,
            ).clamped(),
            source=FakeSource(96, 64),
            sink=sink,
            segmenter=CountingSegmenter(),
            hand_tracker=FakeHandTracker(writes=True),
            face_tracker=FakeFaceTracker(pose="a-pose"),
        )
        with pipeline:
            pipeline.run(max_frames=2)
        frames[tracking] = sink.frames

    assert len(frames[False]) == len(frames[True]) == 2
    for off_frame, on_frame in zip(frames[False], frames[True]):
        assert np.array_equal(off_frame, on_frame)


# --------------------------------------------------------------------------- #
# face tracking
# --------------------------------------------------------------------------- #
def test_face_is_a_timed_stage() -> None:
    from zoomblur.pipeline import _STAGES as PIPELINE_STAGES

    assert "face" in PIPELINE_STAGES
    assert PIPELINE_STAGES.index("face") == PIPELINE_STAGES.index("track") + 1
    assert PIPELINE_STAGES.index("face") < PIPELINE_STAGES.index("blur")


def test_the_face_tracker_is_called_once_per_frame() -> None:
    tracker = FakeFaceTracker(pose="a-pose")
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=True).clamped(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        face_tracker=tracker,
    )
    with pipeline:
        pipeline.run(max_frames=3)
    assert tracker.calls == 3
    assert pipeline.face_pose == "a-pose"


def test_face_tracking_disabled_never_calls_the_tracker() -> None:
    tracker = FakeFaceTracker(pose="a-pose")
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=False).clamped(),
        source=FakeSource(96, 64),
        sink=FakeSink(),
        segmenter=CountingSegmenter(),
        face_tracker=tracker,
    )
    with pipeline:
        stats = pipeline.run(max_frames=3)
    assert tracker.calls == 0
    assert stats.stage("face")["mean"] == 0.0


def test_a_broken_face_tracker_does_not_stop_the_camera() -> None:
    """Routing face faults through _log_frame_failure would abort the pipeline
    after _MAX_CONSECUTIVE_FAILURES frames -- a cosmetic bug becoming a
    dropped meeting."""
    from zoomblur.pipeline import _MAX_CONSECUTIVE_FAILURES

    frames = _MAX_CONSECUTIVE_FAILURES + 10
    sink = FakeSink()
    pipeline = Pipeline(
        Settings(width=96, height=64, face_mask=True).clamped(),
        source=FakeSource(96, 64),
        sink=sink,
        segmenter=CountingSegmenter(),
        face_tracker=FakeFaceTracker(raises=RuntimeError("landmarker exploded")),
    )
    with pipeline:
        stats = pipeline.run(max_frames=frames)

    assert stats.total_frames == frames
    assert len(sink.frames) == frames
    assert pipeline.last_error is None


def test_a_camera_that_comes_back_keeps_the_stream_alive() -> None:
    """A blip must not end the run, and must not drop the virtual camera.

    Tearing down the sink on a camera failure made the device vanish from
    Zoom's menu mid-meeting, so recovery is source-scoped.
    """
    settings = _settings(width=320, height=240)
    clamped = settings.clamped()

    class BlipSource(FakeSource):
        """Fails once, then recovers when reopened."""

        def __init__(self, *a: object, **k: object) -> None:
            super().__init__(*a, **k)  # type: ignore[arg-type]
            self.reads = 0
            self.reopened = 0
            self._opens_at_start = 1  # start() opens once before any failure

        def read(self) -> np.ndarray:
            self.reads += 1
            if self.reads >= 3 and self.reopened <= self._opens_at_start:
                raise CameraError("camera was unplugged")
            return super().read()

        def open(self) -> None:
            self.reopened += 1

    source = BlipSource(clamped.width, clamped.height)
    sink = StrictSink(clamped.width, clamped.height)
    pipe = Pipeline(settings, source=source, sink=sink, segmenter=CountingSegmenter())
    pipe.reconnect_delay = 0
    pipe.start()
    opens_after_start = source.reopened  # start() opens it once
    try:
        pipe.run(max_frames=8)  # must not raise
    finally:
        pipe.close()

    assert source.reopened > opens_after_start, "the camera was never REopened"
    assert pipe.frames_processed == 8
    assert pipe.last_error is None, "a recovered error must be cleared"
    assert sink is pipe._sink, "the sink must survive a camera failure"


# --- augmenting the outgoing frame ---------------------------------------


def _augmenting_settings(**over):
    """Settings with an effect on, and a stub scene/mask that always draws."""
    from zoomblur.config import Settings

    base = dict(
        blur_enabled=False,
        hand_tracking=False,   # so the whole frame is the window
        face_mask=True,
        segmentation_backend="none",
        show_preview=False,
    )
    base.update(over)
    return Settings(**base).clamped()


def _pose_facing_camera():
    from zoomblur.faces import FacePose

    return FacePose(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 600.0),
                    anchors=((0.0, 0.0),) * 6)


class _StubFaceTracker:
    """Always reports the same head-on face.

    Injected rather than left to the real tracker, which finds no face in a
    synthetic test frame and clears the pose -- leaving nothing to draw and a
    test that cannot tell "the effect is off" from "there was no face".
    """

    name = "stub"

    def track(self, frame_bgr):
        return _pose_facing_camera()

    def close(self) -> None:
        pass


def test_the_virtual_camera_gets_the_effects_when_asked(fake_camera) -> None:
    """--augment-output is the difference between a private demo and a filter.

    Without it the preview shows a Batman mask and the meeting sees a plain
    face, which is the one failure mode a user cannot detect from their own
    screen.
    """
    from zoomblur.pipeline import Pipeline

    def _sent_frame(augment: bool):
        sink = FakeSink()
        pipeline = Pipeline(
            _augmenting_settings(augment_output=augment),
            sink=sink,
            face_tracker=_StubFaceTracker(),
        )
        pipeline.run(max_frames=1)
        assert sink.frames, "nothing reached the sink"
        return sink.frames[-1].copy()

    plain = _sent_frame(False)
    augmented = _sent_frame(True)

    # Two real runs of the same pipeline, differing only in the flag.  Compared
    # against each other rather than against the camera's frame: reaching into
    # the fixture for a "source" that may not exist makes the assertion vanish
    # instead of fail.
    assert not np.array_equal(plain, augmented), (
        "the outgoing frame is identical with and without --augment-output -- "
        "the effects never reached the sink"
    )
    changed = float(np.mean(np.any(plain != augmented, axis=2)))
    assert changed > 0.01, f"only {changed:.2%} of the outgoing frame changed"


def test_the_virtual_camera_is_left_alone_by_default(fake_camera) -> None:
    """The default must stay preview-only: a meeting is not a thing to change
    by accident."""
    from zoomblur.pipeline import Pipeline

    drawn: list[bool] = []
    import zoomblur.overlay as overlay_module

    original = overlay_module.augment

    def _spy(canvas, settings, **kw):
        drawn.append(True)
        return canvas

    overlay_module.augment = _spy
    try:
        sink = FakeSink()
        pipeline = Pipeline(
            _augmenting_settings(augment_output=False), sink=sink,
            face_tracker=_StubFaceTracker(),
        )
        pipeline.run(max_frames=1)
    finally:
        overlay_module.augment = original

    assert not drawn, "the outgoing frame was augmented without being asked"


def test_a_broken_overlay_does_not_stall_the_outgoing_feed(fake_camera) -> None:
    """A drawing bug mid-meeting must cost an effect, never the video."""
    import zoomblur.overlay as overlay_module

    from zoomblur.pipeline import Pipeline

    original = overlay_module.augment

    def _explode(canvas, settings, **kw):
        raise RuntimeError("overlay bug")

    overlay_module.augment = _explode
    try:
        sink = FakeSink()
        pipeline = Pipeline(
            _augmenting_settings(augment_output=True), sink=sink,
            face_tracker=_StubFaceTracker(),
        )
        pipeline.run(max_frames=2)
    finally:
        overlay_module.augment = original

    assert len(sink.frames) == 2, "the feed stopped when an overlay raised"
