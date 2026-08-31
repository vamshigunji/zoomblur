"""Drawing overlays onto a frame: fingertip markers and the face mask.

It lives in its own module rather than inside :mod:`zoomblur.ui` because the
planned AR work will want to draw into the *outgoing* frame from
:mod:`zoomblur.pipeline`, which is then one call rather than a refactor.
:func:`draw_face_mask` is clipped to the window :func:`hand_quad` finds in the
two hands' fingertips, so the two overlays share this module rather than
living apart. :func:`load_mask_rgba` keeps one piece of module-level state --
a cache of decoded mask images, keyed by path -- so the mask is read from disk
once rather than every frame.

Design contract
---------------
* :func:`draw_fingertips` and :func:`draw_face_mask` mutate the canvas they
  are handed and return it.
* Points outside ``[0, 1]`` — and NaN — are skipped, never clamped.  A clamped
  point renders a dot pinned to the frame edge, which reads as a tracked finger
  that is not there.
* ``mirrored`` exists because :class:`~zoomblur.ui.PreviewWindow` flips the
  canvas before the overlay runs.  Without it every dot -- and the mask --
  lands on the wrong side.
* :func:`draw_face_mask` draws nothing without a ``quad``: the mask exists
  only inside the window the hands frame, never across the whole frame.
"""

from __future__ import annotations

import logging
from typing import Final, Sequence

import cv2
import numpy as np

from zoomblur.hands import Fingertips

__all__ = [
    "draw_fingertips",
    "TIP_COLORS",
    "hand_quad",
    "draw_portal",
    "load_mask_rgba",
    "PLACEHOLDER_MASK_SIZE",
    "draw_face_mask",
    "MASK_WIDTH_RATIO",
    "MASK_FORWARD_OFFSET",
]

logger = logging.getLogger(__name__)

#: One BGR colour per fingertip, thumb -> pinky.  Distinct hues are what let you
#: check the finger ordering at a glance instead of trusting it.
TIP_COLORS: Final[tuple[tuple[int, int, int], ...]] = (
    (80, 80, 255),    # thumb - red
    (80, 200, 255),   # index - orange
)

#: Size of the drawn placeholder mask, in pixels.
PLACEHOLDER_MASK_SIZE: Final[tuple[int, int]] = (400, 160)

#: Mask width as a multiple of the canonical eye-corner span (86.6mm).
#: Larger covers more of the face; too large and it detaches at the edges.
MASK_WIDTH_RATIO: Final[float] = 1.35

#: Millimetres to lift the mask plane toward the viewer from the outer-eye-
#: corner depth (``_MODEL_POINTS``' z = -26), so it sits proud of the eye
#: sockets rather than coplanar with them. Too large and it floats visibly
#: off the face.
MASK_FORWARD_OFFSET: Final[float] = 12.0

_mask_cache: dict[str | None, np.ndarray] = {}


def _placeholder_mask() -> np.ndarray:
    """Draw a generic domino/eye mask.

    Code, not artwork: this repository ships no third-party character art, and
    a drawn default means the feature works and is testable with no file on
    disk.  Point ``--face-mask-image`` at your own PNG to replace it.
    """
    width, height = PLACEHOLDER_MASK_SIZE
    mask = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.ellipse(mask, (width // 2, height // 2), (width // 2 - 4, height // 2 - 4),
                0, 0, 360, (20, 20, 20, 255), -1, cv2.LINE_AA)
    # Eye holes: fully transparent, so the wearer's eyes show through.
    for cx in (int(width * 0.31), int(width * 0.69)):
        cv2.ellipse(mask, (cx, height // 2), (int(width * 0.11), int(height * 0.20)),
                    0, 0, 360, (0, 0, 0, 0), -1, cv2.LINE_AA)
    return mask


def load_mask_rgba(path: "str | None") -> np.ndarray:
    """Return an HxWx4 BGRA mask image, cached by path.

    A missing, unreadable or non-image file logs a warning and falls back to
    the placeholder rather than raising: a cosmetic asset problem must never
    be able to stop the camera.
    """
    key = path or None
    cached = _mask_cache.get(key)
    if cached is not None:
        return cached
    image = None
    if key is not None:
        image = cv2.imread(key, cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning("Could not read mask image %s; using the built-in mask", key)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
        elif image.ndim != 3 or image.shape[2] != 4:
            logger.warning("Mask image %s is not BGR or BGRA; using the built-in mask", key)
            image = None
        elif image.dtype != np.uint8:
            # A 16-bit (or other non-uint8) PNG passes the ndim/channel checks
            # above but turns the alpha divide-by-255 below into noise --
            # e.g. a uint16 alpha of ~40000 composites as warped*157 +
            # roi*(-156) instead of a clean 0..1 blend.
            logger.warning(
                "Mask image %s is %s, not 8-bit; using the built-in mask", key, image.dtype
            )
            image = None
    if image is None:
        image = _placeholder_mask()
    _mask_cache[key] = image
    return image


def _gradient_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    from_colour: tuple[int, int, int],
    to_colour: tuple[int, int, int],
    thickness: int,
    segments: int = 16,
) -> None:
    """Draw a line fading from ``from_colour`` at ``start`` to ``to_colour``.

    OpenCV has no gradient stroke, so this walks the span in short segments
    and shifts the colour per segment.  Sixteen is enough that the banding is
    invisible at preview sizes without making this a per-pixel loop on the
    hot path.  The black rim is drawn once, as a single stroke, so segment
    joins cannot show through it.
    """
    cv2.line(canvas, start, end, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    (x0, y0), (x1, y1) = start, end
    for step in range(segments):
        head = step / segments
        tail = (step + 1) / segments
        midpoint = (head + tail) / 2.0
        colour = tuple(
            int(round(a + (b - a) * midpoint))
            for a, b in zip(from_colour, to_colour)
        )
        cv2.line(
            canvas,
            (int(round(x0 + (x1 - x0) * head)), int(round(y0 + (y1 - y0) * head))),
            (int(round(x0 + (x1 - x0) * tail)), int(round(y0 + (y1 - y0) * tail))),
            colour,
            thickness,
            cv2.LINE_AA,
        )


def hand_quad(
    hands: Sequence[Fingertips],
    width: int,
    height: int,
    *,
    mirrored: bool = False,
) -> "np.ndarray | None":
    """Return the window the first two hands frame, or ``None``.

    Corners come back in perimeter order -- first thumb, second thumb, second
    index, first index -- as an int32 Nx2 array ready for :func:`cv2.fillPoly`.

    ``None`` means there is no window, and the caller must draw nothing: one
    hand cannot enclose an area, and three usable corners out of four would
    describe a confident triangle over the wrong part of the image, which is
    worse than describing nothing.
    """
    if len(hands) < 2 or len(hands[0].tips) < 2 or len(hands[1].tips) < 2:
        return None
    corners = []
    for point in (hands[0].tips[0], hands[1].tips[0], hands[1].tips[1], hands[0].tips[1]):
        x, y = float(point[0]), float(point[1])
        # NaN fails both comparisons, so it is rejected here too.
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        corners.append((
            int(round((1.0 - x if mirrored else x) * (width - 1))),
            int(round(y * (height - 1))),
        ))
    return np.array(corners, dtype=np.int32)


def draw_fingertips(
    canvas: np.ndarray,
    hands: Sequence[Fingertips],
    *,
    mirrored: bool = False,
    radius: int = 6,
    thickness: int = 2,
) -> np.ndarray:
    """Draw the spans joining the fingertips, and the dots.

    Each hand gets its own thumb -> index span, fading from the thumb's colour
    to the index's. When two or more hands are present, the first two are also
    joined thumb-to-thumb and index-to-index, closing the quadrilateral that
    :func:`hand_quad` turns into the window the face mask is clipped to.

    Parameters
    ----------
    canvas:
        An HxWx3 BGR image, mutated in place.
    hands:
        Trackers' output; each :class:`~zoomblur.hands.Fingertips` carries two
        normalized ``(x, y)`` pairs, thumb then index. Every hand gets its own
        thumb -> index span; with two or more hands the first two are also
        joined per finger, each in that finger's own colour.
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

    # Each hand's own thumb -> index span. Unlike the cross-hand spans this
    # needs only one hand, because both endpoints are on that same hand.
    for hand in hands:
        tips = getattr(hand, "tips", ())
        if len(tips) >= 2:
            thumb_px = _pixel(tips[0])
            index_px = _pixel(tips[1])
            if thumb_px is not None and index_px is not None:
                _gradient_line(
                    canvas, thumb_px, index_px,
                    TIP_COLORS[0], TIP_COLORS[1], line_px,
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


def draw_portal(
    canvas: np.ndarray,
    quad: "np.ndarray | None",
    scene_bgr: np.ndarray,
    person_mask: np.ndarray,
    *,
    mirrored: bool = False,
) -> np.ndarray:
    """Show ``scene_bgr`` behind the person, inside ``quad`` only.

    ``person_mask`` is the segmenter's alpha, 1 where the person is.  Inside
    the window the scene replaces the background and the person stays; outside
    it nothing changes at all -- no window, no scene, which is the whole rule.

    Work happens inside the window's bounding box, so the cost tracks the
    window's size rather than the frame's.
    """
    if quad is None:
        return canvas
    height, width = canvas.shape[:2]
    x0 = max(0, int(quad[:, 0].min()))
    x1 = min(width, int(quad[:, 0].max()) + 1)
    y0 = max(0, int(quad[:, 1].min()))
    y1 = min(height, int(quad[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return canvas

    roi = canvas[y0:y1, x0:x1]
    roi_h, roi_w = roi.shape[:2]

    scene = cv2.resize(scene_bgr, (roi_w, roi_h), interpolation=cv2.INTER_AREA)
    if mirrored:
        scene = scene[:, ::-1]

    person = person_mask[y0:y1, x0:x1]
    if person.ndim == 2:
        person = person[:, :, None]

    window = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(window, [quad - np.array([x0, y0], dtype=np.int32)], 255)
    inside = (window > 0)[:, :, None].astype(np.float32)

    # scene behind, person in front, and the whole thing only inside the window
    portal = scene * (1.0 - person) + roi * person
    roi[:] = (portal * inside + roi * (1.0 - inside)).astype(np.uint8)
    return canvas


def draw_face_mask(
    canvas: np.ndarray,
    pose: "FacePose | None",
    mask_rgba: np.ndarray,
    *,
    quad: "np.ndarray | None" = None,
    mirrored: bool = False,
    scale: float = MASK_WIDTH_RATIO,
) -> np.ndarray:
    """Warp ``mask_rgba`` onto the face described by ``pose``.

    The mask's four corners are treated as a plane in canonical face space,
    projected through the pose, and the image is perspective-warped onto the
    resulting quadrilateral -- so turning the head foreshortens the far edge
    rather than sliding a flat sticker sideways.

    Parameters
    ----------
    canvas:
        An HxWx3 BGR image, mutated in place.
    pose:
        The tracked face, or ``None`` when there is no face to draw on --
        drawing nothing is the correct answer, not an error.
    mask_rgba:
        An HxWx4 BGRA image, e.g. from :func:`load_mask_rgba`. Its alpha
        channel is honoured, so transparent regions (eye holes) leave the
        canvas showing through.
    mirrored:
        Pass ``True`` when ``canvas`` has already been horizontally flipped,
        matching :func:`draw_fingertips`'s convention. Flipping the
        projected quad's x also reverses its winding order, which mirrors
        the mask's own artwork left-to-right -- the correct result for a
        mirrored preview, where a mirrored face should wear a mirrored mask.
    """
    if pose is None:
        return canvas
    # No window, no augmentation: the mask exists only inside the frame the
    # hands make. This is the feature, not an optimisation -- checked first
    # so the common "hands not up" case skips the projection work below
    # entirely rather than computing it and throwing it away.
    if quad is None:
        return canvas
    # Deferred to match this module's existing convention for sibling imports
    # (see load_mask_rgba / faces.find_face_model), not to break an import
    # cycle -- faces.py does not import overlay.py.
    from zoomblur.faces import _MODEL_POINTS, _camera_matrix  # noqa: PLC0415

    height, width = canvas.shape[:2]
    eye_span = float(_MODEL_POINTS[3][0] - _MODEL_POINTS[2][0])  # outer eye corners, 33 -> 263
    half_w = eye_span * float(scale) / 2.0
    mask_h, mask_w = mask_rgba.shape[:2]
    half_h = half_w * (mask_h / mask_w)
    cy = float(_MODEL_POINTS[2][1])  # eye height
    cz = float(_MODEL_POINTS[2][2]) + MASK_FORWARD_OFFSET

    # Corners in face-plane order matching ``src`` below: TL, TR, BR, BL.
    corners_3d = np.array(
        [
            (-half_w, cy + half_h, cz),
            (half_w, cy + half_h, cz),
            (half_w, cy - half_h, cz),
            (-half_w, cy - half_h, cz),
        ],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        corners_3d,
        np.array(pose.rotation, dtype=np.float64),
        np.array(pose.translation, dtype=np.float64),
        _camera_matrix(width, height),
        np.zeros((4, 1), dtype=np.float64),
    )
    face_quad = projected.reshape(-1, 2).astype(np.float32)
    if mirrored:
        face_quad[:, 0] = (width - 1) - face_quad[:, 0]
    if not np.isfinite(face_quad).all():
        # A degenerate pose (e.g. behind the camera) projects to inf/nan --
        # draw nothing rather than handing OpenCV garbage coordinates.
        return canvas

    src = np.array(
        [[0, 0], [mask_w - 1, 0], [mask_w - 1, mask_h - 1], [0, mask_h - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(src, face_quad)

    x0 = max(0, int(quad[:, 0].min()))
    x1 = min(width, int(quad[:, 0].max()) + 1)
    y0 = max(0, int(quad[:, 1].min()))
    y1 = min(height, int(quad[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return canvas

    roi_w, roi_h = x1 - x0, y1 - y0
    # Shift the destination into ROI coordinates so warpPerspective renders
    # only the window, never the whole frame.
    offset = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
    warped = cv2.warpPerspective(
        mask_rgba, offset @ transform, (roi_w, roi_h),
        flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0),
    )

    window = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(window, [quad - np.array([x0, y0], dtype=np.int32)], 255)

    alpha = (warped[:, :, 3].astype(np.float32) / 255.0) * (window > 0)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (warped[:, :, :3] * alpha[:, :, None]
              + roi * (1.0 - alpha[:, :, None])).astype(np.uint8)
    return canvas
