"""Frame pipeline: capture -> segment -> track -> face -> blur/composite ->
virtual camera.

This module owns the hot loop and nothing else.  Every collaborator (camera
source, virtual-camera sink, segmenter, hand tracker, face tracker) is
injectable through :class:`Pipeline`'s constructor; when a collaborator is
*not* injected it is built lazily from :class:`zoomblur.config.Settings` the
first time the pipeline starts.  That is what makes the loop testable
without hardware: tests pass fakes, production passes nothing.

The track and face stages are side branches, not links in the chain: their
output goes to the preview window, and to the outgoing frame only when
``augment_output`` is set - see :mod:`zoomblur.hands` and :mod:`zoomblur.faces` for
why.

Design contract
---------------
* Importing this module costs a ``logging``/``threading``/``numpy`` import and
  nothing else.  ``cv2``, ``mediapipe``, ``onnxruntime`` and ``pyvirtualcam``
  are reached only through the sibling modules, which are themselves imported
  lazily inside :meth:`Pipeline.start`.
* A single bad frame is logged and skipped; the loop keeps running.
* A :class:`zoomblur.capture.CameraError` is fatal: resources are released and
  the exception propagates to the caller after ``last_error`` is recorded.
* :meth:`Pipeline.update_settings` is safe to call from a UI thread while the
  loop is running.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, fields
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from zoomblur.config import Settings

logger = logging.getLogger(__name__)

__all__ = [
    "StageTimings",
    "Stats",
    "Pipeline",
    "PipelineError",
    "STATS_WINDOW",
]

#: Number of frames kept for the rolling statistics window.
STATS_WINDOW: int = 120

#: How many consecutive frame failures we tolerate before giving up.
_MAX_CONSECUTIVE_FAILURES: int = 60

#: Seconds between two "frame failed" warnings for the same cause.
_FAILURE_LOG_INTERVAL: float = 2.0
#: Consecutive camera recoveries before giving up. A camera that reopens but
#: never delivers is unplugged, not blipping.
_MAX_RECOVERIES: int = 3

_STAGES: tuple[str, ...] = ("capture", "segment", "track", "face", "blur", "send", "total")


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot keep going (e.g. every frame fails)."""


class _NeverRaised(Exception):
    """Sentinel used as an ``except`` target when a real class is unavailable."""


class _FrameSource(Protocol):  # pragma: no cover - structural typing only
    def read(self) -> np.ndarray: ...
    def close(self) -> None: ...


class _FrameSink(Protocol):  # pragma: no cover - structural typing only
    def send(self, frame_bgr: np.ndarray) -> None: ...
    def sleep_until_next_frame(self) -> None: ...
    def close(self) -> None: ...


@dataclass
class StageTimings:
    """Wall-clock cost of one frame, in milliseconds."""

    capture: float = 0.0
    segment: float = 0.0
    track: float = 0.0
    face: float = 0.0
    blur: float = 0.0
    send: float = 0.0
    total: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the timings as a plain ``stage -> milliseconds`` mapping."""
        return {name: float(getattr(self, name)) for name in _STAGES}


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile of an already-sorted sequence."""
    count = len(ordered)
    if count == 0:
        return 0.0
    if count == 1:
        return float(ordered[0])
    position = fraction * (count - 1)
    low = int(position)
    high = min(low + 1, count - 1)
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


class Stats:
    """Rolling per-stage timing statistics over the last ``window`` frames.

    Cheap by construction: :meth:`add` is O(1) and only the (rare) reporting
    calls sort the window.
    """

    def __init__(self, window: int = STATS_WINDOW) -> None:
        self._window = max(1, int(window))
        self._samples: deque[StageTimings] = deque(maxlen=self._window)
        self._stamps: deque[float] = deque(maxlen=self._window)
        self._total_frames = 0

    # -- recording ------------------------------------------------------
    def add(self, t: StageTimings) -> None:
        """Record the timings of one completed frame."""
        self._samples.append(t)
        self._stamps.append(time.perf_counter())
        self._total_frames += 1

    def reset(self) -> None:
        """Forget every recorded sample."""
        self._samples.clear()
        self._stamps.clear()
        self._total_frames = 0

    # -- reporting ------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    @property
    def total_frames(self) -> int:
        """Frames recorded since the last :meth:`reset` (not window-limited)."""
        return self._total_frames

    @property
    def fps(self) -> float:
        """Observed throughput across the window, including pacing sleep."""
        if len(self._stamps) < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._stamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._stamps) - 1) / elapsed

    @property
    def capacity_fps(self) -> float:
        """Frames per second the loop could sustain if it never slept."""
        if not self._samples:
            return 0.0
        mean_total = sum(s.total for s in self._samples) / len(self._samples)
        if mean_total <= 0.0:
            return 0.0
        return 1000.0 / mean_total

    def stage(self, name: str) -> dict[str, float]:
        """Return ``{"mean", "p50", "p95", "max"}`` for one stage, in ms."""
        # Snapshot: the loop thread appends here, and a deque at maxlen
        # evicts on append, which raises if we are mid-iteration.
        samples = list(self._samples)
        if name not in _STAGES:
            raise ValueError(f"unknown stage {name!r}; expected one of {_STAGES}")
        values = [float(getattr(s, name)) for s in samples]
        if not values:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        ordered = sorted(values)
        return {
            "mean": sum(values) / len(values),
            "p50": _percentile(ordered, 0.50),
            "p95": _percentile(ordered, 0.95),
            "max": ordered[-1],
        }

    def summary(self) -> dict[str, Any]:
        """Machine-readable snapshot: fps plus mean/p50/p95/max per stage."""
        data: dict[str, Any] = {
            "frames": len(self._samples),
            "total_frames": self._total_frames,
            "window": self._window,
            "fps": self.fps,
            "capacity_fps": self.capacity_fps,
        }
        for name in _STAGES:
            data[name] = self.stage(name)
        return data

    def format_line(self) -> str:
        """One-line human summary, suitable for a HUD or a benchmark report."""
        if not self._samples:
            return "no frames yet"
        parts = [f"{self.fps:5.1f} fps"]
        for name in _STAGES[:-1]:  # everything but "total", which gets its own field below
            parts.append(f"{name[:3]} {self.stage(name)['mean']:4.1f}")
        total = self.stage("total")
        parts.append(f"total {total['mean']:4.1f}ms (p95 {total['p95']:4.1f})")
        return " | ".join(parts)


class Pipeline:
    """Owns the capture -> segment -> track -> face -> blur -> send loop.

    Parameters
    ----------
    settings:
        Effective settings; a clamped copy is stored, the caller's object is
        never mutated.
    source, sink, segmenter, hand_tracker, face_tracker:
        Optional collaborators.  The rule is "we close what we opened":
        anything the pipeline builds itself is closed by :meth:`close`; an
        injected ``segmenter``/``hand_tracker``/``face_tracker`` is never
        opened and never closed; an injected ``source``/``sink`` is opened by
        :meth:`start`
        only if it does not already report ``is_open``, and is closed again
        only in that case.  Hand in an already-open collaborator (or one
        without ``open()``) and its lifetime stays entirely yours, so tests
        can reuse their fakes.
    on_frame:
        Called with ``(output_frame_bgr, timings)`` after every successfully
        processed frame.  Returning ``False`` asks the loop to stop (that is
        how :class:`zoomblur.ui.PreviewWindow` reports a quit key); any other
        return value, including ``None``, continues.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        source: Any | None = None,
        sink: Any | None = None,
        segmenter: Any | None = None,
        hand_tracker: Any | None = None,
        face_tracker: Any | None = None,
        on_frame: Callable[[np.ndarray, StageTimings], Any] | None = None,
        debug_overlay: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._settings = settings.clamped()
        self._on_frame = on_frame

        self._source = source
        self._sink = sink
        self._segmenter = segmenter
        self._hand_tracker = hand_tracker
        self._face_tracker = face_tracker
        # Injected collaborators belong to the caller; we only close our own —
        # plus any injected source/sink that arrived closed and that start()
        # therefore had to open (see _release).
        self._owns_source = source is None
        self._owns_sink = sink is None
        self._owns_segmenter = segmenter is None
        self._owns_hand_tracker = hand_tracker is None
        self._owns_face_tracker = face_tracker is None
        self._opened_source = False
        self._opened_sink = False

        self._post: Any | None = None
        # Segmenters swapped out mid-run; closed on the loop thread, never on
        # the thread that called update_settings.  See _drain_retired().
        self._retired: list[Any] = []
        #: Fingertips from the most recent tracked frame.  Read by the preview;
        #: an immutable tuple replaced by a single assignment, so a reader always
        #: sees one complete frame's worth of points.
        self._fingertips: tuple[Any, ...] = ()
        self._person_mask: Any = None
        #: Throttle for tracker-failure logging.  Deliberately separate from
        #: _last_failure_log: tracker faults must not touch the frame-failure
        #: counter (see _track_quietly).
        self._last_track_log = 0.0
        #: Pose from the most recent tracked frame, or ``None`` when no face
        #: was found (or face tracking is off).  Read by the preview/overlay;
        #: a single assignment, like _fingertips.
        self._face_pose: Any | None = None
        #: Throttle for face-tracker-failure logging.  Deliberately separate
        #: from _last_failure_log, for the same reason as _last_track_log: a
        #: face fault must not touch the frame-failure counter (see
        #: _face_quietly).
        self._last_face_log = 0.0
        #: The collaborators the caller injected, restored by _release() so a
        #: retry after a failure reuses them instead of silently constructing
        #: real hardware.
        self._injected_source = source
        self._injected_sink = sink
        #: Stamp diagnostics into the OUTGOING frame (see _stamp).
        self.debug_overlay: bool = bool(debug_overlay)
        #: Last mismatched capture size, so the rescale warning fires once.
        self._last_conform_size: tuple[int, int] | None = None
        #: Geometry the sink was actually opened at; frames must match it.
        self._output_geometry: tuple[int, int] | None = None
        #: Last frame sent, replayed while the camera is being reopened.
        self._last_good_frame: np.ndarray | None = None
        #: Consecutive recovery attempts; reset by any healthy frame.
        self._recoveries = 0
        #: Initial backoff between reopen attempts, doubling to 2s. Zero it in
        #: tests so a dead-camera case does not sleep through the retry ladder.
        self.reconnect_delay = 0.25
        self._stats = Stats()
        self._stop_event = threading.Event()
        self._started = False
        self._closed = False
        self._running = False
        self._frames_processed = 0
        self._failed_frames = 0
        self._last_failure_log = 0.0

        # Exception classes resolved once at start(); until then nothing of
        # ours can raise them anyway.
        self._camera_error: type[BaseException] = _NeverRaised
        self._vcam_error: type[BaseException] = _NeverRaised

        self.last_error: BaseException | None = None
        self.error_message: str | None = None

    # -- introspection --------------------------------------------------
    @property
    def settings(self) -> Settings:
        """A snapshot of the current settings (safe to read from any thread)."""
        with self._lock:
            return self._settings

    @property
    def stats(self) -> Stats:
        """The rolling statistics object fed by :meth:`run`."""
        return self._stats

    @property
    def running(self) -> bool:
        """``True`` while :meth:`run` is inside its loop."""
        return self._running

    @property
    def frames_processed(self) -> int:
        """Frames successfully sent to the sink since construction."""
        return self._frames_processed

    @property
    def source(self) -> Any | None:
        """The camera source, once :meth:`start` has built or accepted one."""
        return self._source

    @property
    def sink(self) -> Any | None:
        """The virtual-camera sink, once :meth:`start` has resolved it."""
        return self._sink

    @property
    def segmenter(self) -> Any | None:
        """The segmenter, once :meth:`start` has resolved it."""
        return self._segmenter

    @property
    def hand_tracker(self) -> Any | None:
        """The hand tracker, once :meth:`start` has resolved it (or ``None``)."""
        return self._hand_tracker

    @property
    def person_mask(self) -> Any:
        """The segmenter's alpha for the most recent frame, or ``None``.

        Published like :attr:`fingertips` and :attr:`face_pose` -- a plain
        property, so ``on_frame``'s two-argument signature stays as it is.
        """
        return self._person_mask

    @property
    def fingertips(self) -> tuple[Any, ...]:
        """Fingertips from the most recent tracked frame; ``()`` when idle.

        Safe to read from any thread: the value is an immutable tuple swapped in
        by a single assignment.
        """
        return self._fingertips

    @property
    def face_tracker(self) -> Any | None:
        """The face tracker, once :meth:`start` has resolved it (or ``None``)."""
        return self._face_tracker

    @property
    def face_pose(self) -> Any | None:
        """Pose from the most recent tracked frame; ``None`` when idle or no face.

        Safe to read from any thread: the value is swapped in by a single
        assignment.
        """
        return self._face_pose

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        """Build and open every missing collaborator.  Idempotent."""
        if self._closed:
            raise PipelineError("pipeline is closed; construct a new Pipeline")
        if self._started:
            return

        settings = self.settings
        self._resolve_error_classes()
        try:
            self._ensure_post_processor(settings)
            self._ensure_segmenter(settings)
            self._ensure_hand_tracker(settings)
            self._ensure_face_tracker(settings)
            self._ensure_source(settings)
            self._ensure_sink(settings)
        except BaseException as exc:
            self._record_error(exc)
            self._release()
            raise

        self._started = True
        self._stop_event.clear()
        logger.info(
            "Pipeline started: %dx%d @%dfps, segmenter=%s, sink=%s",
            settings.width,
            settings.height,
            settings.fps,
            getattr(self._segmenter, "name", type(self._segmenter).__name__),
            type(self._sink).__name__,
        )

    def stop(self) -> None:
        """Ask a running :meth:`run` loop to finish after the current frame."""
        self._stop_event.set()

    def close(self) -> None:
        """Release everything the pipeline created.  Idempotent."""
        if self._closed:
            return
        self._stop_event.set()
        self._release()
        self._closed = True
        self._started = False
        logger.debug("Pipeline closed after %d frames", self._frames_processed)

    def __enter__(self) -> "Pipeline":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- live settings --------------------------------------------------
    def update_settings(self, **kwargs: Any) -> Settings:
        """Apply a clamped settings change while the loop is running.

        Only the fields defined on :class:`~zoomblur.config.Settings` are
        accepted; anything else raises :class:`TypeError`.  Changing
        ``mask_feather`` or ``mask_smoothing`` resets the mask post-processor
        so the temporal filter does not smear the old parameters forward.
        Changing ``segmentation_backend``, ``inference_width``/
        ``inference_height`` or ``high_quality`` rebuilds the segmenter, since
        all four are fixed at construction time.
        Capture/output geometry (``width``, ``height``, ``fps``,
        ``camera_index``) is honoured on the next :meth:`start`, not mid-run,
        and says so in a warning.
        """
        known = {f.name for f in fields(Settings)}
        unknown = set(kwargs) - known
        if unknown:
            raise TypeError(f"unknown setting(s): {', '.join(sorted(unknown))}")
        if not kwargs:
            return self.settings

        with self._lock:
            old = self._settings
            new = old.replace(**kwargs)
            self._settings = new
            post = self._post

        if self._started:
            changed_geometry = [
                name
                for name in ("camera_index", "width", "height", "fps")
                if getattr(old, name) != getattr(new, name)
            ]
            if changed_geometry:
                logger.warning(
                    "%s changed; restart the pipeline for it to take effect",
                    ", ".join(changed_geometry),
                )

        if post is not None and (
            old.mask_feather != new.mask_feather or old.mask_smoothing != new.mask_smoothing
        ):
            self._rebuild_post_processor(new)

        # inference_width/height and high_quality are baked into the segmenter
        # at construction time, so honouring them means rebuilding it.  Silently
        # keeping the old geometry while reporting (and persisting) the new one
        # is the one outcome that is definitely wrong.
        rebuild = (
            old.segmentation_backend != new.segmentation_backend
            or old.inference_size != new.inference_size
            or old.high_quality != new.high_quality
        )
        if rebuild and self._owns_segmenter:
            self._rebuild_segmenter(new)

        # max_hands and hand_confidence are baked into the tracker at
        # construction time, so honouring them means rebuilding it.  Turning
        # tracking on for the first time builds one lazily here rather than at
        # start(), so a session that never enables it never pays for the model.
        # Gated on new.hand_tracking: a disabled feature must never build a
        # tracker, whatever else changed in the same call.
        retrack = new.hand_tracking and (
            old.max_hands != new.max_hands
            or old.hand_confidence != new.hand_confidence
            or not old.hand_tracking
        )
        if retrack and self._owns_hand_tracker and self._started:
            self._rebuild_hand_tracker(new)
        elif old.hand_tracking and not new.hand_tracking and self._owns_hand_tracker:
            # Toggling off retires the tracker (existing _retired hand-off,
            # never closed inline: the loop thread may be inside track()
            # right now) rather than closing it -- see _rebuild_hand_tracker.
            with self._lock:
                old_tracker = self._hand_tracker
                self._hand_tracker = None
                if old_tracker is not None:
                    self._retired.append(old_tracker)
            if old_tracker is not None and not self._running:
                # Nobody is going to reach _drain_retired(); do it ourselves.
                self._drain_retired()

        # Unlike the hand tracker, nothing about the face tracker's
        # construction is tunable -- gated on new.face_mask alone.
        retrack_face = new.face_mask and not old.face_mask
        if retrack_face and self._owns_face_tracker and self._started:
            self._rebuild_face_tracker(new)
        elif old.face_mask and not new.face_mask and self._owns_face_tracker:
            # Toggling off retires the tracker (existing _retired hand-off,
            # never closed inline: the loop thread may be inside track()
            # right now) rather than closing it -- see _rebuild_face_tracker.
            with self._lock:
                old_face_tracker = self._face_tracker
                self._face_tracker = None
                if old_face_tracker is not None:
                    self._retired.append(old_face_tracker)
            if old_face_tracker is not None and not self._running:
                # Nobody is going to reach _drain_retired(); do it ourselves.
                self._drain_retired()

        return new

    # -- the loop -------------------------------------------------------
    def run(self, max_frames: int | None = None) -> Stats:
        """Run the loop until :meth:`stop`, ``max_frames``, or a fatal error.

        Returns the :class:`Stats` object so a benchmark can print it.
        """
        if max_frames is not None and max_frames <= 0:
            return self._stats

        self.start()
        self._stop_event.clear()
        self._running = True
        consecutive_failures = 0
        frames_this_run = 0
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and frames_this_run >= max_frames:
                    break
                try:
                    timings, output, keep_going = self._process_one_frame()
                except self._camera_error as exc:
                    self._record_error(exc)
                    logger.debug("Camera failure: %s", exc, exc_info=True)
                    # Source-scoped recovery: the SINK must survive, or the
                    # virtual camera disappears from Zoom's menu mid-meeting and
                    # the user has to re-pick it. Losing the camera for a moment
                    # (another app grabbed it, USB blip) is normal, not fatal.
                    self._recoveries += 1
                    if self._recoveries <= _MAX_RECOVERIES and self._reopen_source():
                        self.last_error = None
                        self.error_message = None
                        continue
                    self._release()
                    raise
                except self._vcam_error as exc:
                    self._record_error(exc)
                    logger.debug("Virtual camera failure: %s", exc, exc_info=True)
                    self._release()
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad frame is survivable
                    consecutive_failures += 1
                    self._failed_frames += 1
                    self._log_frame_failure(exc, consecutive_failures)
                    if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                        err = PipelineError(
                            f"{consecutive_failures} consecutive frame failures; "
                            f"last error: {exc}"
                        )
                        self._record_error(err)
                        self._release()
                        raise err from exc
                    continue

                consecutive_failures = 0
                frames_this_run += 1
                self._frames_processed += 1
                self._stats.add(timings)

                if not keep_going:
                    break
                if self._invoke_callback(output, timings) is False:
                    break
                self._sleep_until_next_frame()
        finally:
            self._running = False
        return self._stats

    # -- one frame ------------------------------------------------------
    def _augment_quietly(self, frame: np.ndarray, settings: Settings) -> np.ndarray:
        """Draw the effects onto the outgoing frame; never let one stop the feed.

        Unmirrored, unlike the preview: a virtual camera sends the real
        orientation and the conferencing app mirrors your self-view itself.

        This is the one place the preview-only rule is deliberately suspended
        (see the module docstring).  It stays opt-in, and it stays guarded --
        during a meeting a drawing bug must cost an effect, not the video.
        """
        try:
            from zoomblur import overlay  # noqa: PLC0415 - optional at import time

            return overlay.augment(
                frame,
                settings,
                fingertips=self.fingertips,
                face_pose=self.face_pose,
                person_mask=self.person_mask,
                mirrored=False,
            )
        except Exception:  # noqa: BLE001 - a broken overlay must not stall the feed
            logger.debug("Outgoing augmentation failed", exc_info=True)
            return frame

    def _stamp(self, frame: np.ndarray, settings: Settings) -> np.ndarray:
        """Burn live state into the frame that goes OUT to the virtual camera.

        Deliberately not drawn on the preview: the preview is trusted by
        definition, and the question this answers is whether the *conferencing
        app* is seeing this process's current frames. With the PID and a frame
        counter visible in Zoom, "the slider does nothing" resolves in one
        glance into one of: a second instance is winning (different PID), the
        stream is frozen (counter stuck), or the setting genuinely is not
        applied (counter moves, strength does not).
        """
        import cv2

        lines = [
            f"pid {os.getpid()}  frame {self._frames_processed}",
            f"blur {'ON ' if settings.blur_enabled else 'OFF'} {settings.blur_strength}/100",
            time.strftime("%H:%M:%S"),
        ]
        y = 28
        for line in lines:
            cv2.putText(
                frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                cv2.LINE_AA,
            )
            y += 30
        return frame

    def _conform(self, frame: np.ndarray, settings: Settings) -> np.ndarray:
        """Resize a captured frame to the configured output size if it drifted.

        A webcam can change format underneath us at any time: on macOS, another
        application opening the same camera renegotiates the shared format, so a
        1280x720 feed silently becomes 640x480 mid-call. The sink's geometry is
        fixed at open, so the mismatch used to kill the pipeline after 60
        consecutive send failures - during a meeting, that is a feed that goes
        black and stays black.

        The output resolution is what we promised the sink, so it wins; the
        capture is rescaled to match. Logged once per new size rather than per
        frame, because at 30 fps a per-frame warning is its own outage.
        """
        # The sink's geometry is fixed when it opens and is the only size it
        # will accept, so it - not the requested size - is what frames must
        # match. A camera that negotiates 640x480 against a 1280x720 request is
        # the normal case, and targeting the request here would fail every
        # single send.
        target = self._output_geometry or (int(settings.width), int(settings.height))
        height, width = frame.shape[:2]
        if (width, height) == target:
            # Reset, so a camera that flaps between sizes warns on each change
            # rather than only the first time.
            self._last_conform_size = None
            return frame
        if (width, height) != self._last_conform_size:
            self._last_conform_size = (width, height)
            logger.warning(
                "camera delivered %dx%d but the output is %dx%d; rescaling. "
                "Another application may have renegotiated the camera format.",
                width,
                height,
                target[0],
                target[1],
            )
        import cv2

        interpolation = (
            cv2.INTER_AREA
            if width > target[0] or height > target[1]
            else cv2.INTER_LINEAR
        )
        return cv2.resize(frame, target, interpolation=interpolation)

    def _process_one_frame(self) -> tuple[StageTimings, np.ndarray, bool]:
        """Capture, process and send exactly one frame."""
        with self._lock:
            settings = self._settings
            post = self._post
            segmenter = self._segmenter
            tracker = self._hand_tracker
            face_tracker = self._face_tracker
        source = self._source
        sink = self._sink
        if source is None or sink is None:  # pragma: no cover - start() guarantees these
            raise PipelineError("pipeline was not started")

        t_start = time.perf_counter()
        frame = source.read()
        frame = self._conform(frame, settings)
        t_capture = time.perf_counter()

        blur_wanted = bool(settings.blur_enabled) and settings.blur_strength > 0
        mask: np.ndarray | None = None
        t_segment = t_capture
        # The portal needs the person mask even with blur off.
        if (blur_wanted or settings.portal_scene) and segmenter is not None:
            raw = self._raw_mask(segmenter, frame, post is not None)
            height, width = frame.shape[:2]
            mask = post.process(raw, (width, height)) if post is not None else raw
            t_segment = time.perf_counter()
        self._person_mask = mask

        # Tracking reads the sharp captured frame and never writes to it, which
        # is what keeps the outgoing feed clean by construction.  It is
        # independent of blur_enabled: you can track with the blur off.  The
        # tracker gets a copy, not `frame` itself: real trackers are read-only,
        # but with blur off `output = frame` below hands the same array to the
        # sink, so a tracker that ever wrote to its input would leak straight
        # through -- the copy makes that structurally impossible, not just
        # something the real backends happen to honour.
        t_track = t_segment
        if settings.hand_tracking and tracker is not None:
            self._fingertips = self._track_quietly(tracker, frame.copy())
            t_track = time.perf_counter()

        # Face tracking is the same side branch as hand tracking above: it
        # reads the sharp captured frame, never writes to it, and runs
        # independently of blur_enabled.
        t_face = t_track
        if settings.face_mask and face_tracker is not None:
            self._face_pose = self._face_quietly(face_tracker, frame.copy())
            t_face = time.perf_counter()

        if mask is not None:
            output = self._effects().process_frame(
                frame,
                mask,
                settings.blur_strength,
                downscale=1.0 if settings.high_quality else 0.5,
            )
        else:
            output = frame

        # The stamp goes ONLY to the sink, on a copy. Drawing it on the frame
        # the preview also receives would defeat the whole point of the flag -
        # you could no longer tell "the conferencing app is seeing this
        # process" from "the preview is". The copy also keeps putText out of
        # CameraSource's reusable capture buffer, which `output` aliases when
        # blur is off.
        # Augmentation time is folded into the "blur" stage rather than given
        # its own: three copies of _STAGES would have to agree, and `total`
        # already carries the cost.  Worth knowing when reading a slow frame.
        if settings.augment_output:
            outgoing = self._augment_quietly(output.copy(), settings)
        else:
            outgoing = output
        if self.debug_overlay:
            outgoing = self._stamp(
                outgoing if outgoing is not output else output.copy(), settings
            )
        t_blur = time.perf_counter()

        sink.send(outgoing)
        self._last_good_frame = outgoing
        self._recoveries = 0
        t_send = time.perf_counter()

        self._drain_retired()

        timings = StageTimings(
            capture=(t_capture - t_start) * 1000.0,
            segment=(t_segment - t_capture) * 1000.0,
            track=(t_track - t_segment) * 1000.0,
            face=(t_face - t_track) * 1000.0,
            blur=(t_blur - t_face) * 1000.0,
            send=(t_send - t_blur) * 1000.0,
            total=(t_send - t_start) * 1000.0,
        )
        return timings, output, True

    @staticmethod
    def _raw_mask(segmenter: Any, frame: np.ndarray, have_post: bool) -> np.ndarray:
        """Get the smallest mask this segmenter is willing to hand over.

        ``mask_raw()`` returns the network's output at *inference* scale, so our
        :class:`~zoomblur.segmentation.MaskPostProcessor` — the only one built
        from :class:`~zoomblur.config.Settings` — feathers and blends 256x144
        pixels and upscales once, instead of doing that work a second time on a
        1280x720 mask the segmenter already feathered and upscaled.

        A segmenter without ``mask_raw`` (an old fake, a third-party
        implementation of the protocol) still works: we fall back to ``mask()``
        and post-process its frame-sized result, exactly as before.
        """
        if have_post:
            raw_mask = getattr(segmenter, "mask_raw", None)
            if callable(raw_mask):
                return raw_mask(frame)
        return segmenter.mask(frame)

    def _drain_retired(self) -> None:
        """Close segmenters retired by a mid-run backend change.

        :meth:`update_settings` may run on a UI thread while this loop is inside
        ``segmenter.mask()``; closing the outgoing segmenter there would free a
        native MediaPipe/onnxruntime graph out from under an in-flight inference
        call.  So it only hands the old object over, and it is closed here — on
        the loop thread, which by construction is not inside ``mask()``.
        """
        if not self._retired:
            return
        with self._lock:
            retired, self._retired = self._retired, []
        for obj in retired:
            self._close_quietly(obj, "retired collaborator")

    def _invoke_callback(self, frame: np.ndarray, timings: StageTimings) -> Any:
        """Run ``on_frame``; a raised exception must never kill the loop."""
        if self._on_frame is None:
            return None
        try:
            return self._on_frame(frame, timings)
        except Exception:  # noqa: BLE001 - a UI bug should not stop the camera
            logger.exception("on_frame callback raised; continuing")
            return None

    def _track_quietly(self, tracker: Any, frame: np.ndarray) -> tuple[Any, ...]:
        """Run the tracker; a failure degrades to 'no new points', never a stop.

        This deliberately does **not** go through :meth:`_log_frame_failure`.
        That path drives the ``_MAX_CONSECUTIVE_FAILURES`` counter, so a tracker
        that failed on every frame would abort the pipeline after 60 frames —
        the exact opposite of the rule that a hand-tracking fault must never
        stop the camera.  Losing the dots is acceptable; dropping the meeting is
        not.
        """
        try:
            result = tracker.track(frame)
        except Exception:  # noqa: BLE001 - a tracker bug must not stop the camera
            now = time.monotonic()
            if now - self._last_track_log >= _FAILURE_LOG_INTERVAL:
                self._last_track_log = now
                logger.exception("Hand tracking failed; keeping the previous fingertips")
            return self._fingertips
        return tuple(result) if result else ()

    def _face_quietly(self, face_tracker: Any, frame: np.ndarray) -> Any | None:
        """Run the face tracker; a failure degrades to 'no new pose', never a stop.

        This deliberately does **not** go through :meth:`_log_frame_failure`.
        That path drives the ``_MAX_CONSECUTIVE_FAILURES`` counter, so a face
        tracker that failed on every frame would abort the pipeline after 60
        frames — the exact opposite of the rule that a face-tracking fault
        must never stop the camera.  Losing the mask is acceptable; dropping
        the meeting is not.
        """
        try:
            result = face_tracker.track(frame)
        except Exception:  # noqa: BLE001 - a tracker bug must not stop the camera
            now = time.monotonic()
            if now - self._last_face_log >= _FAILURE_LOG_INTERVAL:
                self._last_face_log = now
                logger.exception("Face tracking failed; keeping the previous pose")
            return self._face_pose
        return result

    def _sleep_until_next_frame(self) -> None:
        """Let the sink pace us; a sink without pacing simply does nothing."""
        sink = self._sink
        sleeper = getattr(sink, "sleep_until_next_frame", None)
        if sleeper is None:
            return
        try:
            sleeper()
        except Exception:  # noqa: BLE001 - pacing is best-effort
            logger.debug("sleep_until_next_frame failed; not pacing", exc_info=True)

    def _log_frame_failure(self, exc: BaseException, consecutive: int) -> None:
        """Warn about a dropped frame at most once every couple of seconds."""
        now = time.perf_counter()
        if now - self._last_failure_log < _FAILURE_LOG_INTERVAL and consecutive > 1:
            logger.debug("Dropped frame (%s): %s", type(exc).__name__, exc)
            return
        self._last_failure_log = now
        logger.warning(
            "Dropped frame (%s): %s [%d consecutive, %d total]",
            type(exc).__name__,
            exc,
            consecutive,
            self._failed_frames,
        )

    # -- collaborator construction --------------------------------------
    def _resolve_error_classes(self) -> None:
        """Look up the sibling exception types, tolerating missing modules."""
        try:
            from zoomblur.capture import CameraError

            self._camera_error = CameraError
        except Exception:  # noqa: BLE001 - keep running with a sentinel
            logger.debug("zoomblur.capture unavailable; camera errors unclassified")
        try:
            from zoomblur.vcam import VirtualCameraError

            self._vcam_error = VirtualCameraError
        except Exception:  # noqa: BLE001
            logger.debug("zoomblur.vcam unavailable; sink errors unclassified")

    @staticmethod
    def _effects() -> Any:
        """Lazily import :mod:`zoomblur.effects` (needs cv2)."""
        from zoomblur import effects

        return effects

    def _ensure_post_processor(self, settings: Settings) -> None:
        if self._post is not None:
            return
        self._rebuild_post_processor(settings)

    def _rebuild_post_processor(self, settings: Settings) -> None:
        """(Re)create the feather/EMA helper and drop its temporal history."""
        from zoomblur.segmentation import MaskPostProcessor

        post = MaskPostProcessor(
            feather=settings.mask_feather,
            smoothing=settings.mask_smoothing,
        )
        with self._lock:
            self._post = post
        logger.debug(
            "Mask post-processor rebuilt (feather=%d, smoothing=%.2f)",
            settings.mask_feather,
            settings.mask_smoothing,
        )

    def _ensure_segmenter(self, settings: Settings) -> None:
        if self._segmenter is not None:
            return
        self._rebuild_segmenter(settings)

    def _rebuild_segmenter(self, settings: Settings) -> None:
        """Build a segmenter for the requested backend; never raises."""
        from zoomblur.segmentation import create_segmenter

        new = create_segmenter(
            settings.segmentation_backend,
            inference_size=(settings.inference_width, settings.inference_height),
            high_quality=settings.high_quality,
        )
        with self._lock:
            old = self._segmenter if self._owns_segmenter else None
            self._segmenter = new
            self._owns_segmenter = True
            if old is not None and old is not new:
                # Do NOT close it here.  update_settings() is documented as safe
                # from a UI thread, and the loop thread may be inside
                # old.mask() right now; tearing down a native graph under an
                # in-flight inference call is a crash, not an exception.
                self._retired.append(old)
        if old is not None and old is not new:
            if not self._running:
                # Nobody is going to reach _drain_retired(); do it ourselves.
                self._drain_retired()
            # A different backend produces differently-shaped masks; drop the
            # temporal history so the EMA does not blend across backends.
            if self._post is not None:
                self._rebuild_post_processor(settings)
        logger.info("Segmenter: %s", getattr(new, "name", type(new).__name__))

    def _ensure_hand_tracker(self, settings: Settings) -> None:
        """Build a tracker only when tracking is actually on.

        Loading the landmarker costs real time and memory, so a session that
        never enables tracking never pays for it.
        """
        if self._hand_tracker is not None or not settings.hand_tracking:
            return
        self._rebuild_hand_tracker(settings)

    def _rebuild_hand_tracker(self, settings: Settings) -> None:
        """Build a hand tracker for the current settings; never raises."""
        from zoomblur.hands import create_hand_tracker  # noqa: PLC0415

        new = create_hand_tracker(
            "auto",
            max_hands=settings.max_hands,
            confidence=settings.hand_confidence,
        )
        with self._lock:
            old = self._hand_tracker if self._owns_hand_tracker else None
            self._hand_tracker = new
            self._owns_hand_tracker = True
            if old is not None and old is not new:
                self._retired.append(old)
        if old is not None and old is not new and not self._running:
            # Nobody is going to reach _drain_retired(); do it ourselves.
            self._drain_retired()
        logger.debug(
            "Hand tracker rebuilt (max_hands=%d, confidence=%.2f)",
            settings.max_hands,
            settings.hand_confidence,
        )

    def _ensure_face_tracker(self, settings: Settings) -> None:
        """Build a face tracker only when face masking is actually on.

        Loading the landmarker costs real time and memory, so a session that
        never enables it never pays for it.
        """
        if self._face_tracker is not None or not settings.face_mask:
            return
        self._rebuild_face_tracker(settings)

    def _rebuild_face_tracker(self, settings: Settings) -> None:
        """Build a face tracker; never raises (see create_face_tracker)."""
        from zoomblur.faces import create_face_tracker  # noqa: PLC0415

        new = create_face_tracker("auto")
        with self._lock:
            old = self._face_tracker if self._owns_face_tracker else None
            self._face_tracker = new
            self._owns_face_tracker = True
            if old is not None and old is not new:
                self._retired.append(old)
        if old is not None and old is not new and not self._running:
            # Nobody is going to reach _drain_retired(); do it ourselves.
            self._drain_retired()
        logger.debug("Face tracker rebuilt (backend=%s)", getattr(new, "name", type(new).__name__))

    def _ensure_source(self, settings: Settings) -> None:
        if self._source is not None:
            # Symmetry with _ensure_sink: an injected collaborator that offers
            # open() gets opened here, so callers can hand us a constructed
            # CameraSource without having to remember to open it themselves.
            # Whatever we open, we close again in _release().
            self._opened_source = self._open_quietly(self._source)
            return
        from zoomblur.capture import CameraSource

        source = CameraSource(
            index=settings.camera_index,
            width=settings.width,
            height=settings.height,
            fps=settings.fps,
        )
        source.open()
        self._source = source
        self._owns_source = True
        note = getattr(source, "negotiated_note", None)
        if note:
            logger.info("Camera negotiated a different mode: %s", note)

    def _ensure_sink(self, settings: Settings) -> None:
        if self._sink is not None:
            self._opened_sink = self._open_quietly(self._sink)
            self._output_geometry = self._sink_geometry(self._sink, settings)
            return
        from zoomblur.vcam import VirtualCameraSink

        width, height = self._output_size(settings)
        sink = VirtualCameraSink(width=width, height=height, fps=settings.fps)
        sink.open()
        self._sink = sink
        self._owns_sink = True
        self._output_geometry = (width, height)
        device = getattr(sink, "device", None)
        if device:
            logger.info("Virtual camera device: %s", device)

    @staticmethod
    def _sink_geometry(sink: Any, settings: Settings) -> tuple[int, int]:
        """Return the geometry ``sink`` will accept.

        An injected sink was opened by whoever built it, so its own dimensions
        are authoritative; a sink that does not expose them (a test double that
        accepts anything) falls back to the configured size.
        """
        width = getattr(sink, "width", None)
        height = getattr(sink, "height", None)
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            return width, height
        return int(settings.width), int(settings.height)

    def _output_size(self, settings: Settings) -> tuple[int, int]:
        """Prefer the size the camera actually negotiated over the request."""
        actual = getattr(self._source, "actual_size", None)
        if isinstance(actual, tuple) and len(actual) == 2:
            width, height = actual
            if int(width) > 0 and int(height) > 0:
                return int(width), int(height)
        return settings.width, settings.height

    @staticmethod
    def _open_quietly(obj: Any) -> bool:
        """Open an injected collaborator; report whether *we* opened it.

        ``False`` means "leave it alone at teardown": either it has no
        ``open()``, or it told us via ``is_open`` that it was already open (so
        the caller owns its lifetime), or opening failed.
        """
        opener = getattr(obj, "open", None)
        if opener is None:
            return False
        if getattr(obj, "is_open", None) is True:
            return False
        try:
            opener()
        except Exception:  # noqa: BLE001 - an already-open fake is fine
            logger.debug("open() on injected %r failed", type(obj).__name__, exc_info=True)
            return False
        return True

    @staticmethod
    def _close_quietly(obj: Any, label: str) -> None:
        closer = getattr(obj, "close", None)
        if closer is None:
            return
        try:
            closer()
        except Exception:  # noqa: BLE001 - shutdown must never raise
            logger.debug("Closing %s failed", label, exc_info=True)

    def _release(self) -> None:
        """Close everything the pipeline owns or opened, in reverse build order.

        "Owns" means *we* built it.  "Opened" covers an injected collaborator
        that arrived closed and was opened by :meth:`start`: a real
        ``VirtualCameraSink`` or ``CameraSource`` holds an OS device, and a
        pipeline that claims one has to give it back or the next run (or the
        next process) cannot open it.  An injected collaborator that was
        already open when we got it is left exactly as it was found.
        """
        # Restore the injected collaborators rather than nulling them: a
        # start() after a failure would otherwise see source=None, construct a
        # real CameraSource, and grab the physical camera - silently voiding
        # the injection contract and blocking any reconnect-and-retry design.
        if self._sink is not None and (self._owns_sink or self._opened_sink):
            self._close_quietly(self._sink, "sink")
            self._sink = self._injected_sink
            self._owns_sink = self._injected_sink is None
            self._opened_sink = False
        if self._source is not None and (self._owns_source or self._opened_source):
            self._close_quietly(self._source, "source")
            self._source = self._injected_source
            self._owns_source = self._injected_source is None
            self._opened_source = False
        self._output_geometry = None
        self._drain_retired()
        if self._segmenter is not None and self._owns_segmenter:
            self._close_quietly(self._segmenter, "segmenter")
            self._segmenter = None
        if self._hand_tracker is not None and self._owns_hand_tracker:
            self._close_quietly(self._hand_tracker, "hand tracker")
            self._hand_tracker = None
        if self._face_tracker is not None and self._owns_face_tracker:
            self._close_quietly(self._face_tracker, "face tracker")
            self._face_tracker = None
        # Deliberately not reset: fingertips/face_pose are a "last known"
        # reading, like frames_processed, that a UI may still want after the
        # camera stops - see test_fingertips_are_published_on_the_pipeline.
        post = self._post
        if post is not None:
            reset = getattr(post, "reset", None)
            if reset is not None:
                try:
                    reset()
                except Exception:  # noqa: BLE001
                    logger.debug("Mask post-processor reset failed", exc_info=True)
        self._started = False

    def _reopen_source(self, attempts: int = 4) -> bool:
        """Reopen just the camera, with backoff. True if it came back.

        CameraSource.open() already closes first, so it is safe to call again.
        While retrying we keep sending the last good frame so the conferencing
        app sees a held picture rather than a frozen-then-dead stream.
        """
        source = self._source
        if source is None or self._stop_event.is_set():
            return False
        delay = self.reconnect_delay
        for attempt in range(1, attempts + 1):
            if self._stop_event.is_set():
                return False
            self._hold_last_frame()
            time.sleep(delay)
            delay = min(delay * 2, 2.0)
            try:
                source.open()
            except Exception as exc:  # noqa: BLE001 - any failure means retry
                logger.debug("Reopen attempt %d failed: %s", attempt, exc)
                continue
            logger.info("Camera recovered after %d attempt(s)", attempt)
            self._post_reset()
            return True
        logger.debug("Camera did not come back after %d attempts", attempts)
        return False

    def _hold_last_frame(self) -> None:
        """Re-send the last good frame so the virtual camera keeps ticking."""
        sink, frame = self._sink, self._last_good_frame
        if sink is None or frame is None:
            return
        try:
            sink.send(frame)
        except Exception:  # noqa: BLE001 - never let holding kill recovery
            logger.debug("Could not hold the last frame", exc_info=True)

    def _post_reset(self) -> None:
        """Drop temporal mask state so a recovered camera does not ghost."""
        post = self._post
        reset = getattr(post, "reset", None) if post is not None else None
        if reset is not None:
            with contextlib.suppress(Exception):
                reset()

    def _record_error(self, exc: BaseException) -> None:
        self.last_error = exc
        self.error_message = str(exc) or type(exc).__name__
