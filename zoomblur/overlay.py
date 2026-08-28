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
    (80, 80, 255),    # thumb  - red
    (80, 200, 255),   # index  - orange
    (80, 255, 255),   # middle - yellow
    (120, 255, 120),  # ring   - green
    (255, 180, 80),   # pinky  - blue
)


def draw_fingertips(
    canvas: np.ndarray,
    hands: Sequence[Fingertips],
    *,
    mirrored: bool = False,
    radius: int = 6,
) -> np.ndarray:
    """Draw a colour-coded dot at every fingertip in ``hands``.

    Parameters
    ----------
    canvas:
        An HxWx3 BGR image, mutated in place.
    hands:
        Trackers' output; each :class:`~zoomblur.hands.Fingertips` carries five
        normalized ``(x, y)`` pairs.
    mirrored:
        Pass ``True`` when ``canvas`` has already been horizontally flipped, so
        ``x`` is drawn at ``1 - x``.  Note that handedness inverts under
        mirroring too — a hand the model called "Left" appears on the right —
        and this function deliberately does not relabel it.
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
    for hand in hands:
        for index, point in enumerate(getattr(hand, "tips", ())):
            x, y = float(point[0]), float(point[1])
            # NaN fails both comparisons, so this skips it too.
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            px = int(round((1.0 - x if mirrored else x) * (width - 1)))
            py = int(round(y * (height - 1)))
            colour = TIP_COLORS[index % len(TIP_COLORS)]
            cv2.circle(canvas, (px, py), dot + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), dot, colour, -1, cv2.LINE_AA)
    return canvas
