"""OpenCV preview window and interactive controls for ZoomBlur.

The preview is a *convenience*, never a requirement: the pipeline must keep
pushing frames to the virtual camera even when there is no display server, no
Cocoa main thread, or a headless CI runner where every ``cv2`` GUI call throws.

Design contract
---------------
* The window and its trackbar are created **lazily**, on the first call to
  :meth:`PreviewWindow.show`.  Importing this module therefore does nothing
  observable and is safe in tests.
* Every ``cv2`` GUI call is wrapped.  The first failure logs one warning, sets
  ``self.enabled = False`` and from then on :meth:`show` is a cheap ``return
  True`` (i.e. "keep running, just without a preview").
* Drawing never mutates the caller's frame; the HUD is composited into an
  internal, reused buffer so the hot path stays allocation-free.

Controls
--------
============ =====================================================
``q`` / ESC  quit (``show`` returns ``False``)
``b``        toggle the blur on/off
``+`` / ``-``adjust blur strength by 5
``t``        toggle fingertip tracking (dots only ever appear here, never in
             the outgoing frame)
``f``        toggle the face mask (preview only, never in the outgoing frame)
``s``        save the current settings to the user config file
``h``        toggle the HUD overlay
Trackbar     "Blur" 0-100, wired to ``pipeline.update_settings``
============ =====================================================
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .config import Settings, save_settings

if TYPE_CHECKING:  # pragma: no cover - type-checker only
    import pathlib

    from .pipeline import Pipeline, StageTimings

logger = logging.getLogger(__name__)

__all__ = ["PreviewWindow"]

# --- HUD geometry / style -------------------------------------------------
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_HUD_ALPHA = 0.55
_HUD_PAD = 8
_LEGEND = "q quit | b blur | +/- strength | t track | f mask | s save | h hud"
_TRACKBAR_NAME = "Blur"

_WHITE = (255, 255, 255)
_DIM = (190, 190, 190)
_ON = (120, 240, 120)
_OFF = (120, 160, 255)

# Key codes.  ``cv2.waitKey`` returns -1 when nothing was pressed; on some
# platforms it returns 255 after masking, so both are treated as "no key".
_KEY_NONE = frozenset({-1, 255})
_KEY_ESC = 27


class PreviewWindow:
    """A live preview window with a blur trackbar and a HUD overlay.

    Parameters
    ----------
    pipeline:
        The running :class:`~zoomblur.pipeline.Pipeline`.  Only
        ``.settings`` (a :class:`~zoomblur.config.Settings`) and
        ``.update_settings(**kwargs)`` are required, which keeps the class
        trivially testable with a stub object.
    window_name:
        Title of the OpenCV window.
    config_path:
        Where the ``s`` key writes.  ``None`` means the default config file.
        The CLI passes whatever ``--config`` selected, so pressing ``s`` under
        an alternate profile updates that profile instead of clobbering the
        default one.
    """

    def __init__(
        self,
        pipeline: "Pipeline",
        window_name: str = "ZoomBlur Preview",
        *,
        config_path: "pathlib.Path | None" = None,
    ) -> None:
        self.pipeline = pipeline
        self.window_name = window_name
        self.config_path = config_path
        #: ``False`` once the GUI has proven unusable; the preview then no-ops.
        self.enabled: bool = True
        #: ``True`` while the HUD overlay is drawn.
        self.show_hud: bool = True

        self._created = False
        self._closed = False
        self._trackbar_ready = False
        self._trackbar_pos = -1
        self._buf: np.ndarray | None = None
        self._frame_times: deque[float] = deque(maxlen=60)
        self._last_time: float | None = None

    # -- public API ------------------------------------------------------
    def show(self, frame_bgr: np.ndarray, timings: "StageTimings | None" = None) -> bool:
        """Render one frame; return ``False`` when the user asked to quit.

        Any GUI failure disables the preview and returns ``True`` so the
        caller keeps streaming to the virtual camera.
        """
        if not self.enabled:
            return True
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return True

        self._tick()

        if not self._created and not self._create_window():
            return True

        try:
            canvas = self._compose(frame_bgr, timings)
            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error as exc:
            self._disable(exc)
            return True
        except Exception as exc:  # pragma: no cover - exotic backend failures
            self._disable(exc)
            return True

        if self._window_dismissed():
            logger.info("Preview window closed by the user")
            return False
        return self._handle_key(key)

    def close(self) -> None:
        """Destroy the window if one was ever created.  Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._trackbar_ready = False
        if not self._created:
            return
        self._created = False
        try:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)  # let the GUI event loop actually tear it down
        except cv2.error as exc:
            logger.debug("destroyWindow failed: %s", exc)
        except Exception as exc:  # pragma: no cover
            logger.debug("destroyWindow failed: %s", exc)

    def __enter__(self) -> "PreviewWindow":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -- window lifecycle ------------------------------------------------
    def _create_window(self) -> bool:
        """Create the window + trackbar.  Returns ``False`` when headless."""
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            strength = int(self._settings().blur_strength)
            self._trackbar_pos = strength
            # The callback fires once during creation on several backends, so
            # it stays inert until _trackbar_ready flips below.
            cv2.createTrackbar(
                _TRACKBAR_NAME, self.window_name, strength, 100, self._on_trackbar
            )
        except cv2.error as exc:
            self._disable(exc)
            return False
        except Exception as exc:  # pragma: no cover
            self._disable(exc)
            return False

        self._created = True
        self._closed = False
        self._trackbar_ready = True
        logger.debug("Preview window %r created", self.window_name)
        return True

    def _disable(self, exc: BaseException) -> None:
        """Log once and permanently turn the preview off."""
        if self.enabled:
            logger.warning(
                "Preview disabled (no usable OpenCV GUI backend): %s. "
                "ZoomBlur keeps running without a preview window.",
                exc,
            )
        self.enabled = False
        self._created = False
        self._trackbar_ready = False

    def _window_dismissed(self) -> bool:
        """``True`` when the user clicked the window's close button."""
        try:
            visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return False
        except Exception:  # pragma: no cover
            return False
        return visible < 1

    # -- settings plumbing -----------------------------------------------
    def _settings(self) -> Settings:
        settings = getattr(self.pipeline, "settings", None)
        if isinstance(settings, Settings):
            return settings
        return Settings()

    def _update(self, **kwargs: Any) -> None:
        update = getattr(self.pipeline, "update_settings", None)
        if update is None:
            logger.debug("Pipeline has no update_settings(); ignoring %s", kwargs)
            return
        try:
            update(**kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("update_settings(%s) failed: %s", kwargs, exc)

    def _on_trackbar(self, value: int) -> None:
        """Trackbar callback.  Inert until the window is fully constructed."""
        if not self._trackbar_ready:
            return
        try:
            value = int(value)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return
        value = max(0, min(100, value))
        if value == self._trackbar_pos:
            return
        self._trackbar_pos = value
        self._update(blur_strength=value)

    def _sync_trackbar(self, value: int) -> None:
        """Push a programmatic strength change back into the trackbar."""
        if not self._created or value == self._trackbar_pos:
            return
        self._trackbar_pos = value
        try:
            cv2.setTrackbarPos(_TRACKBAR_NAME, self.window_name, value)
        except cv2.error as exc:
            logger.debug("setTrackbarPos failed: %s", exc)
        except Exception as exc:  # pragma: no cover
            logger.debug("setTrackbarPos failed: %s", exc)

    # -- keyboard --------------------------------------------------------
    def _handle_key(self, key: int) -> bool:
        if key in _KEY_NONE:
            return True
        if key in (ord("q"), ord("Q"), _KEY_ESC):
            logger.info("Quit requested from the preview window")
            return False

        settings = self._settings()
        if key in (ord("b"), ord("B")):
            enabled = not bool(settings.blur_enabled)
            self._update(blur_enabled=enabled)
            logger.info("Blur %s", "enabled" if enabled else "disabled")
        elif key in (ord("+"), ord("="), 171):  # 171 == numpad '+' on some builds
            self._nudge_blur(+5)
        elif key in (ord("-"), ord("_"), 173):  # 173 == numpad '-' on some builds
            self._nudge_blur(-5)
        elif key in (ord("s"), ord("S")):
            self._save()
        elif key in (ord("h"), ord("H")):
            self.show_hud = not self.show_hud
            logger.debug("HUD %s", "on" if self.show_hud else "off")
        elif key in (ord("t"), ord("T")):
            enabled = not bool(settings.hand_tracking)
            self._update(hand_tracking=enabled)
            logger.info("Fingertip tracking %s", "enabled" if enabled else "disabled")
        elif key in (ord("f"), ord("F")):
            enabled = not bool(settings.face_mask)
            self._update(face_mask=enabled)
            logger.info("Face mask %s", "enabled" if enabled else "disabled")
        return True

    def _nudge_blur(self, delta: int) -> None:
        value = max(0, min(100, int(self._settings().blur_strength) + delta))
        self._update(blur_strength=value)
        self._sync_trackbar(value)

    def _save(self) -> None:
        try:
            save_settings(self._settings(), self.config_path)
        except OSError as exc:
            logger.warning("Could not save settings: %s", exc)
        else:
            logger.info("Settings saved to %s", self.config_path or "the default config")

    # -- frame composition ------------------------------------------------
    def _tick(self) -> None:
        now = time.perf_counter()
        if self._last_time is not None:
            self._frame_times.append(now - self._last_time)
        self._last_time = now

    def _fps(self, timings: "StageTimings | None") -> float:
        """Prefer the pipeline's own rolling stats, else measure locally."""
        stats = getattr(self.pipeline, "stats", None)
        value = getattr(stats, "fps", None)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        if self._frame_times:
            mean = sum(self._frame_times) / len(self._frame_times)
            if mean > 0:
                return 1.0 / mean
        total = float(getattr(timings, "total", 0.0) or 0.0)
        return 1000.0 / total if total > 0 else 0.0

    def _canvas(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a writable copy of ``frame_bgr``, mirrored if requested.

        The destination buffer is reused between frames to keep the hot path
        free of per-frame allocations.
        """
        buf = self._buf
        if buf is None or buf.shape != frame_bgr.shape or buf.dtype != frame_bgr.dtype:
            buf = np.empty_like(frame_bgr)
            self._buf = buf
        if self._settings().mirror_preview:
            cv2.flip(frame_bgr, 1, dst=buf)
        else:
            np.copyto(buf, frame_bgr)
        return buf

    def _compose(self, frame_bgr: np.ndarray, timings: "StageTimings | None") -> np.ndarray:
        canvas = self._canvas(frame_bgr)
        settings = self._settings()
        # Portal first (scene behind you), then the mask, then the border --
        # each clipped to the same window the fingers frame.
        if settings.portal_scene:
            self._draw_portal(canvas, settings)
        if settings.face_mask:
            self._draw_face_mask(canvas, settings)
        if settings.hand_tracking:
            self._draw_fingertips(canvas, settings)
        if self.show_hud:
            self._draw_hud(canvas, timings)
        return canvas

    def _draw_fingertips(self, canvas: np.ndarray, settings: Settings) -> None:
        """Draw the tracker's latest points; never let a drawing bug kill the loop.

        ``_canvas`` has already mirrored the image when ``mirror_preview`` is on,
        so the flag is passed through and the overlay draws x at ``1 - x``.
        """
        from zoomblur import overlay  # noqa: PLC0415 - keeps ui importable without it

        try:
            overlay.draw_fingertips(
                canvas,
                getattr(self.pipeline, "fingertips", ()),
                mirrored=bool(settings.mirror_preview),
            )
        except Exception:  # noqa: BLE001 - an overlay bug must not stop the preview
            logger.debug("Fingertip overlay failed", exc_info=True)

    def _draw_portal(self, canvas: np.ndarray, settings: Settings) -> None:
        """Put the scene behind you, inside the hand-framed window only.

        Needs both a window and the segmenter's mask; without either there is
        nothing to composite and nothing is drawn.
        """
        from zoomblur import overlay  # noqa: PLC0415 - matches the sibling draws

        try:
            person = getattr(self.pipeline, "person_mask", None)
            if person is None:
                return
            height, width = canvas.shape[:2]
            window = overlay.hand_quad(
                getattr(self.pipeline, "fingertips", ()),
                width,
                height,
                mirrored=bool(settings.mirror_preview),
            )
            if window is None:
                return
            scene = overlay.load_mask_rgba(settings.portal_scene)[:, :, :3]
            overlay.draw_portal(
                canvas, window, scene, person,
                mirrored=bool(settings.mirror_preview),
            )
        except Exception:  # noqa: BLE001 - an overlay bug must not stop the preview
            logger.debug("Portal overlay failed", exc_info=True)

    def _draw_face_mask(self, canvas: np.ndarray, settings: Settings) -> None:
        """Warp the mask onto the tracked face; never let a drawing bug kill the loop.

        Preview-only, like :meth:`_draw_fingertips` -- this draws on the
        window's own copy of the frame, never on the frame that reaches the
        virtual camera.
        """
        from zoomblur import overlay  # noqa: PLC0415 - keeps ui importable without it

        try:
            height, width = canvas.shape[:2]
            # The mask lives only inside the window the hands frame. No
            # window, no augmentation -- hand_quad returns None and
            # draw_face_mask draws nothing.
            window = overlay.hand_quad(
                getattr(self.pipeline, "fingertips", ()),
                width,
                height,
                mirrored=bool(settings.mirror_preview),
            )
            overlay.draw_face_mask(
                canvas,
                getattr(self.pipeline, "face_pose", None),
                overlay.load_mask_rgba(settings.face_mask_path or None),
                quad=window,
                mirrored=bool(settings.mirror_preview),
                scale=float(settings.face_mask_scale),
            )
        except Exception:  # noqa: BLE001 - an overlay bug must not stop the preview
            logger.debug("Face mask overlay failed", exc_info=True)

    def _draw_hud(self, canvas: np.ndarray, timings: "StageTimings | None") -> None:
        height, width = canvas.shape[:2]
        scale = max(0.4, min(0.75, width / 1600.0 + 0.32))
        thickness = 1 if width < 1000 else 2
        line_h = int(round(22 * scale / 0.55))

        settings = self._settings()
        blur_on = bool(settings.blur_enabled)
        strength = int(settings.blur_strength)

        line1 = self._timing_line(timings)
        line2 = (
            f"blur {'ON ' if blur_on else 'OFF'} {strength:3d}/100  |  "
            f"{settings.segmentation_backend}  |  {width}x{height}"
        )
        if settings.hand_tracking:
            hands = len(getattr(self.pipeline, "fingertips", ()) or ())
            line2 += f"  |  hands {hands}"
        if settings.face_mask and getattr(self.pipeline, "face_pose", None) is not None:
            line2 += "  |  face"

        # --- top strip ---------------------------------------------------
        strip_h = min(height, _HUD_PAD * 2 + line_h * 2)
        self._shade(canvas, 0, strip_h)
        y = _HUD_PAD + int(line_h * 0.75)
        self._text(canvas, line1, (_HUD_PAD, y), scale, _WHITE, thickness)
        self._text(
            canvas,
            line2,
            (_HUD_PAD, y + line_h),
            scale,
            _ON if blur_on else _OFF,
            thickness,
        )

        # --- bottom legend ------------------------------------------------
        legend_h = min(height - strip_h, _HUD_PAD * 2 + line_h)
        if legend_h > 0:
            top = height - legend_h
            self._shade(canvas, top, height)
            self._text(
                canvas,
                _LEGEND,
                (_HUD_PAD, top + _HUD_PAD + int(line_h * 0.7)),
                scale * 0.85,
                _DIM,
                1,
            )

    def _timing_line(self, timings: "StageTimings | None") -> str:
        fps = min(999.9, self._fps(timings))
        if timings is None:
            return f"fps {fps:4.1f}"
        return (
            f"fps {fps:4.1f} | "
            f"cap {float(timings.capture):.1f} "
            f"seg {float(timings.segment):.1f} "
            f"trk {float(getattr(timings, 'track', 0.0)):.1f} "
            f"fac {float(getattr(timings, 'face', 0.0)):.1f} "
            f"blur {float(timings.blur):.1f} "
            f"send {float(timings.send):.1f} ms"
        )

    @staticmethod
    def _shade(canvas: np.ndarray, top: int, bottom: int) -> None:
        """Darken rows ``[top, bottom)`` in place with a translucent bar."""
        top = max(0, top)
        bottom = min(canvas.shape[0], bottom)
        if bottom <= top:
            return
        # Blending against an all-black overlay is just a scale, so do the
        # scale: allocating and zero-filling a fresh strip twice per frame is
        # ~12 MB/s of pointless work at 720p30 and breaks this module's
        # allocation-free-hot-path contract.
        roi = canvas[top:bottom]
        cv2.convertScaleAbs(roi, dst=roi, alpha=1.0 - _HUD_ALPHA)

    @staticmethod
    def _text(
        canvas: np.ndarray,
        text: str,
        origin: tuple[int, int],
        scale: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        """Draw ``text`` with a thin dark outline so it stays readable."""
        cv2.putText(canvas, text, origin, _FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, origin, _FONT, scale, color, thickness, cv2.LINE_AA)
