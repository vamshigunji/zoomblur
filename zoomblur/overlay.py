"""Drawing fingertip markers onto a frame.

One pure function, no state, no imports beyond ``cv2``/``numpy``.  It lives in
its own module rather than inside :mod:`zoomblur.ui` because the planned AR work
will want to draw into the *outgoing* frame from :mod:`zoomblur.pipeline`, which
is then one call rather than a refactor.

Design contract
---------------
* :func:`draw_fingertips` mutates the canvas it is handed and returns it.
* Points outside ``[0, 1]`` — and NaN — are skipped, never clamped.  A clamped
  point renders a dot pinned to the frame edge, which reads as a tracked finger
  that is not there.
* ``mirrored`` exists because :class:`~zoomblur.ui.PreviewWindow` flips the
  canvas before the overlay runs.  Without it every dot lands on the wrong side.
"""

from __future__ import annotations

from typing import Final, Sequence

import cv2
import numpy as np

from zoomblur.hands import Fingertips

__all__ = ["draw_fingertips", "TIP_COLORS"]

#: One BGR colour per fingertip, thumb -> pinky.  Distinct hues are what let you
#: check the finger ordering at a glance instead of trusting it.
TIP_COLORS: Final[tuple[tuple[int, int, int], ...]] = (
    (80, 80, 255),    # thumb - red
    (80, 200, 255),   # index - orange
)


def draw_fingertips(
    canvas: np.ndarray,
    hands: Sequence[Fingertips],
    *,
    mirrored: bool = False,
    radius: int = 6,
    thickness: int = 2,
) -> np.ndarray:
    """Draw the fingertip dots, and join the first two hands thumb-to-thumb
    and index-to-index.

    Parameters
    ----------
    canvas:
        An HxWx3 BGR image, mutated in place.
    hands:
        Trackers' output; each :class:`~zoomblur.hands.Fingertips` carries two
        normalized ``(x, y)`` pairs, thumb then index. With two or more hands
        the first two are joined by one line per finger, each in that
        finger's own colour; with one hand only the dots are drawn, because a
        line would assert a relationship to a point that is not there.
    mirrored:
        Pass ``True`` when ``canvas`` has already been horizontally flipped, so
        ``x`` is drawn at ``1 - x``.  Note that handedness inverts under
        mirroring too — a hand the model called "Left" appears on the right —
        and this function deliberately does not relabel it.
    thickness:
        Line width in pixels for the cross-hand spans.
    radius:
        Dot radius in pixels.  Each dot gets a black rim so it stays visible
        against a similarly-coloured background.
    """
    if not isinstance(canvas, np.ndarray) or canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError(
            f"canvas must be an HxWx3 BGR image; got shape "
            f"{getattr(canvas, 'shape', type(canvas).__name__)}"
        )
    if not hands:
        return canvas

    height, width = canvas.shape[:2]
    dot = max(1, int(radius))
    line_px = max(1, int(thickness))

    def _pixel(point: tuple[float, float]) -> tuple[int, int] | None:
        """Normalized point -> pixel, or ``None`` if it is not usable.

        NaN fails both comparisons, so it is rejected here too.
        """
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        return (
            int(round((1.0 - x if mirrored else x) * (width - 1))),
            int(round(y * (height - 1))),
        )

    # Spans first, so the dots land on top of them rather than under.
    # Only the first two hands are joined: --max-hands allows four, and
    # connecting every pair would be six lines for a feature that is about
    # a pair of hands.
    if len(hands) >= 2:
        first, second = hands[0], hands[1]
        pairs = min(len(first.tips), len(second.tips), len(TIP_COLORS))
        for finger in range(pairs):
            start_px = _pixel(first.tips[finger])
            end_px = _pixel(second.tips[finger])
            # Each span is judged on its own endpoints: one unusable tip must
            # not cost you the other span, and must never be clamped into a
            # line running to a point no finger is at.
            if start_px is None or end_px is None:
                continue
            colour = TIP_COLORS[finger % len(TIP_COLORS)]
            cv2.line(canvas, start_px, end_px, (0, 0, 0), line_px + 2, cv2.LINE_AA)
            cv2.line(canvas, start_px, end_px, colour, line_px, cv2.LINE_AA)

    for hand in hands:
        for finger, point in enumerate(getattr(hand, "tips", ())):
            centre = _pixel(point)
            if centre is None:
                continue
            colour = TIP_COLORS[finger % len(TIP_COLORS)]
            cv2.circle(canvas, centre, dot + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, centre, dot, colour, -1, cv2.LINE_AA)
    return canvas
