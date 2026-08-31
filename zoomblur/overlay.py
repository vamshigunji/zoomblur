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
* :func:`draw_face_mask` draws nothing without a ``quad``.  The caller decides
  what that window is: the quadrilateral the fingers frame while hands are
  tracked, or the whole frame when they are not (see
  :meth:`~zoomblur.ui.PreviewWindow._window`).
"""

from __future__ import annotations

import json
import logging
import pathlib
from functools import lru_cache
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
    "mask_fit",
    "load_mask_fit",
    "HEAD_WIDTH_RATIO",
    "draw_face_anchors",
    "augment",
    "window_quad",
    "draw_face_mask",
    "draw_face_mask_3d",
    "front_facing",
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

#: Millimetres to lift the mask plane toward the viewer from the outer-eye-
#: corner depth (``_MODEL_POINTS``' z, -41.9 on the canonical mesh), so it sits
#: proud of the eye sockets rather than coplanar with them.  Too large and it
#: floats visibly off the face.
MASK_FORWARD_OFFSET: Final[float] = 12.0

#: Millimetres in front of the camera a mask plane must sit to be drawn at all.
#: Nearer than this the perspective divide explodes and the artwork smears
#: across the frame; a face that close fills the view anyway.
_MIN_CAMERA_DEPTH: Final[float] = 1.0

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


#: Alpha range remapped to a hard 0/1 edge before compositing the portal.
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

    if mirrored:
        # ``person_mask`` comes from the segmenter in camera coordinates, but
        # ``quad`` and the ROI are in the *mirrored* canvas's coordinates.
        # Without this flip the cut-out lands reflected about the frame centre:
        # the real room is kept in a person-shaped blob on the wrong side while
        # the actual person is replaced by scene.
        person_mask = person_mask[:, ::-1]
    # Harden the edge: a soft mask hides segmentation error behind a *blurred*
    # background, but replacing the background instead ghosts the real room
    # through every half-transparent pixel.
    person = np.clip((person_mask[y0:y1, x0:x1] - 0.35) / 0.30, 0.0, 1.0)
    if person.ndim == 2:
        person = person[:, :, None]

    inside = (_window_mask(quad, x0, y0, roi_w, roi_h) > 0)[:, :, None].astype(np.float32)

    # scene behind, person in front, and the whole thing only inside the window
    portal = scene * (1.0 - person) + roi * person
    roi[:] = (portal * inside + roi * (1.0 - inside)).astype(np.uint8)
    return canvas


#: Fallback fit for artwork with no eye holes to measure: eyes at 42% down,
#: centred, artwork as wide as the head.  A guess, but only where there is
#: nothing to measure.
_DEFAULT_FIT: Final[tuple[float, float, float]] = (0.5, 0.42, 1.0)

#: Artwork width as a multiple of the canonical outer-eye-corner span (86.6mm).
#: Head breadth is ~150mm, and a cowl is worn *over* a head rather than painted
#: on one -- roughly 10mm of material each side -- so the artwork spans ~170mm.
#: 170 / 86.6 ~= 2.0.  At 1.7 the mask measured 0.98x the face's own width and
#: sat inside the hairline instead of covering the skull.
HEAD_WIDTH_RATIO: Final[float] = 2.0


def load_mask_fit(path: "str | None", mask_rgba: np.ndarray) -> tuple[float, float, float]:
    """The artwork's fit, from a sidecar if it has one, else measured.

    :func:`mask_fit` reads the eye positions off the alpha channel, which only
    works for a cut-out mask -- one with holes where the wearer's eyes go.  A
    *solid* mask has its own eyes painted on and no holes at all, and nothing
    in the pixels reliably says which dark ovals are eyes (on the shipped Jerry
    mask the two largest bright blobs are its ears).

    So an asset may declare them.  Next to ``jerry.png`` put ``jerry.json``::

        {"eye_left": [253.6, 341.9], "eye_right": [483.4, 341.7]}

    in pixel coordinates of that image, left and right as *you* look at it.
    Everything else is still measured: how wide the artwork is at that eye row
    is what sizes the mask, and the alpha channel already says that.

    This is the small version of what Snap's Lens Studio and Meta's Spark do --
    ship the alignment with the asset rather than hope it can be inferred.
    """
    if path:
        sidecar = pathlib.Path(path).with_suffix(".json")
        try:
            if sidecar.is_file():
                declared = json.loads(sidecar.read_text())
                left = declared["eye_left"]
                right = declared["eye_right"]
                mask_h, mask_w = mask_rgba.shape[:2]
                centre = (float(left[0]) + float(right[0])) / 2.0 / mask_w
                eye_row = (float(left[1]) + float(right[1])) / 2.0 / mask_h
                head = _opaque_width_at(mask_rgba, eye_row * mask_h)
                if head is not None and 0.0 < centre < 1.0 and 0.0 < eye_row < 1.0:
                    return (centre, eye_row, head)
                logger.warning("%s: implausible eye positions, ignoring", sidecar)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            # A broken sidecar must not stop the camera; the alpha channel is
            # still there to measure.
            logger.warning("%s: unreadable (%s), measuring the artwork instead",
                           sidecar, exc)
    return mask_fit(mask_rgba)


def _opaque_width_at(mask_rgba: np.ndarray, row: float) -> "float | None":
    """Fraction of the image width that is opaque on ``row``."""
    mask_h, mask_w = mask_rgba.shape[:2]
    if mask_rgba.shape[2] < 4:
        return 1.0
    index = int(round(min(max(row, 0.0), mask_h - 1.0)))
    opaque = np.nonzero(mask_rgba[index, :, 3] > 128)[0]
    if opaque.size < 2:
        return None
    width = float(opaque.max() - opaque.min()) / mask_w
    return width if width >= 0.05 else None


def mask_fit(mask_rgba: np.ndarray) -> tuple[float, float, float]:
    """Measure the artwork: ``(centre_x, eye_row, head_width)`` as 0-1 fractions.

    Two different things are read off the alpha channel, because they answer
    two different questions:

    * **Where** the mask goes is set by the eye holes -- a cut-out states where
      its eyes are by having holes there.
    * **How big** it is comes from how wide the artwork is *at* that eye row.
      It cannot come from the eye holes: a cowl's eye openings are far wider
      than eyes and their centres sit correspondingly wider than real pupils,
      so sizing by them inflates the whole mask.  Artwork width against head
      breadth is the correspondence that actually holds.
    """
    mask_h, mask_w = mask_rgba.shape[:2]
    if mask_rgba.shape[2] < 4:
        return _DEFAULT_FIT
    alpha = mask_rgba[:, :, 3]
    holes = (alpha < 128).astype(np.uint8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(holes, 8)

    # Eye holes are *interior*: everything transparent that reaches the border
    # is background around the artwork, not a hole through it.
    interior = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w >= mask_w or y + h >= mask_h:
            continue
        if area < 0.0005 * mask_w * mask_h:  # speckle from keying the artwork
            continue
        interior.append((area, float(centroids[i][0]), float(centroids[i][1])))

    if len(interior) < 2:
        return _DEFAULT_FIT
    interior.sort(reverse=True)  # by area: the eyes dominate a face cut-out
    (_a1, cx1, cy1), (_a2, cx2, cy2) = interior[:2]
    if abs(cy1 - cy2) > 0.1 * mask_h:  # not a left/right pair at one height
        return _DEFAULT_FIT

    eye_row = (cy1 + cy2) / 2.0
    head_width = _opaque_width_at(mask_rgba, eye_row)
    if head_width is None:  # nothing across the eye row, or degenerate
        return _DEFAULT_FIT
    return ((cx1 + cx2) / 2.0 / mask_w, eye_row / mask_h, head_width)


#: Fraction past the artwork's edge the outermost skirt ring sits, so
#: interpolation at the boundary has something to sample and the last row of
#: pixels is not clipped.
_SKIRT_MARGIN: Final[float] = 1.02

#: Rings bridging the face silhouette to the artwork's edge.  One ring is
#: enough to *cover* the artwork but not to carry it: the triangles spanning
#: face-to-edge become long and thin, and on a turned head they shear, tearing
#: visible streaks down the sides of the mask.  Intermediate rings keep each
#: triangle compact so the deformation is spread instead of concentrated.
_SKIRT_RINGS: Final[int] = 3


def _window_mask(quad: np.ndarray, x0: int, y0: int, roi_w: int, roi_h: int) -> np.ndarray:
    """A 0/255 mask of ``quad`` in ROI-local coordinates."""
    window = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(window, [quad - np.array([x0, y0], dtype=np.int32)], 255)
    return window


def _blend_rgba(canvas, warped, quad, x0, y0, y1, x1) -> None:
    """Alpha-composite an RGBA ROI onto ``canvas``, clipped to ``quad``.

    Both mask paths end this way: warp the artwork into an ROI, then let it
    through only inside the window.  One copy, so the flat and warped draws
    cannot drift apart in how they land on the frame.
    """
    roi = canvas[y0:y1, x0:x1]
    roi_h, roi_w = roi.shape[:2]
    window = _window_mask(quad, x0, y0, roi_w, roi_h)
    alpha = ((warped[:, :, 3].astype(np.float32) / 255.0) * (window > 0))[:, :, None]
    roi[:] = (warped[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)


def _mask_plane(mask_rgba: np.ndarray, scale: float,
                fit: "tuple[float, float, float] | None" = None) -> tuple[float, float, float, float]:
    """Where the artwork sits in model space: ``(x_left, y_top, width, height)``.

    Size comes from head breadth, position from the artwork's own eye holes
    (see :func:`mask_fit`).  Both draw paths use this, so a flat mask and a
    warped one cannot disagree about the fit.
    """
    from zoomblur.faces import _MODEL_POINTS  # noqa: PLC0415

    mask_h, mask_w = mask_rgba.shape[:2]
    fu_centre, fv_eyes, fu_head = fit if fit is not None else mask_fit(mask_rgba)
    eye_span = float(_MODEL_POINTS[3][0] - _MODEL_POINTS[2][0])
    plane_w = eye_span * HEAD_WIDTH_RATIO * float(scale) / fu_head
    plane_h = plane_w * (mask_h / mask_w)  # never distort the artwork
    return (-fu_centre * plane_w, float(_MODEL_POINTS[2][1]) + fv_eyes * plane_h,
            plane_w, plane_h)


@lru_cache(maxsize=1)
def _warp_triangles() -> tuple[np.ndarray, int, int, int]:
    """``(triangles, face_count, ring_size, mesh_triangles)`` for face + skirt.

    ``mesh_triangles`` is how many leading rows of ``triangles`` belong to the
    face mesh; the rest are the skirt, which lies flat on the mask plane and so
    is never back-facing.

    The canonical mesh covers the face and stops, so artwork reaching past it
    (a cowl's crown, ears, jaw) has no mesh to ride on.  Rings of vertices
    carry that outer artwork rigidly; the triangle list bridging the mesh's
    silhouette outward never changes, so it is built once here while the
    rings' *positions* are computed per draw from the artwork's own extent.
    """
    from zoomblur.faces import canonical_face_mesh  # noqa: PLC0415

    _verts, tris, loop = canonical_face_mesh()
    face_count, ring_size = len(_verts), len(loop)
    strips = []
    previous = loop.tolist()
    for ring in range(_SKIRT_RINGS):
        base = face_count + ring * ring_size
        current = [base + i for i in range(ring_size)]
        for i in range(ring_size):
            j = (i + 1) % ring_size
            # Two triangles bridging the previous loop's edge i->j to this ring.
            strips.append((previous[i], previous[j], current[i]))
            strips.append((previous[j], current[j], current[i]))
        previous = current
    return (
        np.vstack([tris, np.array(strips, dtype=np.int32)]),
        face_count,
        ring_size,
        len(tris),
    )


def _skirt_ring(x_left: float, y_top: float, plane_w: float, plane_h: float) -> np.ndarray:
    """Skirt vertices between the face silhouette and the artwork's boundary.

    Each silhouette vertex is pushed straight out from the face centre until it
    reaches the edge of the artwork rectangle, so the skirt encloses exactly
    what the artwork covers -- at any ``--face-mask-scale``.  A fixed ladder of
    expansion factors cannot do that: too small and it clips the artwork, too
    large and it hands ``warpAffine`` huge empty triangles to fill.
    """
    from zoomblur.faces import _MODEL_POINTS, canonical_face_mesh  # noqa: PLC0415

    verts, _tris, loop = canonical_face_mesh()
    plane_z = float(_MODEL_POINTS[2][2]) + MASK_FORWARD_OFFSET
    centre = verts[loop].mean(axis=0)

    direction = verts[loop][:, :2] - centre[:2]
    # Slab test: how far along each ray until it leaves the artwork rectangle.
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(
            direction[:, 0] >= 0,
            (x_left + plane_w - centre[0]) / direction[:, 0],
            (x_left - centre[0]) / direction[:, 0],
        )
        ty = np.where(
            direction[:, 1] >= 0,
            (y_top - centre[1]) / direction[:, 1],
            (y_top - plane_h - centre[1]) / direction[:, 1],
        )
    reach = np.nanmin(np.where(np.isfinite([tx, ty]), [tx, ty], np.inf), axis=0)
    reach = np.maximum(reach, 1.0) * _SKIRT_MARGIN

    # Step out to the artwork's edge in even stages rather than one jump, so
    # no triangle has to absorb the whole face-to-edge deformation.
    rings = np.empty((_SKIRT_RINGS * len(loop), 3), dtype=np.float64)
    for k in range(_SKIRT_RINGS):
        fraction = (k + 1) / _SKIRT_RINGS
        stepped = 1.0 + (reach - 1.0) * fraction
        block = rings[k * len(loop) : (k + 1) * len(loop)]
        block[:, :2] = centre[:2] + direction * stepped[:, None]
        block[:, 2] = plane_z
    return rings


def front_facing(points: np.ndarray, triangles: np.ndarray, *,
                 mirrored: bool = False) -> np.ndarray:
    """The subset of ``triangles`` facing the camera, in image coordinates.

    Turn your head and the far side of the mesh wraps into view; its triangles
    project onto the near side and, drawn in index order, paint over it -- a
    solid slab with a seam down the middle.  A triangle facing away has its
    projected winding reversed, which is the whole test.

    Front-facing is **negative** signed area.  The canonical mesh's triangles
    wind so their normals point out of the face, and image coordinates run +y
    *down*, which reverses the apparent winding of an outward-facing triangle.
    Mirroring the canvas reverses it once more, so the expected sign flips
    with it.
    """
    corners = points[triangles]
    winding = (
        (corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
        - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1])
    )
    return triangles[winding > 0 if mirrored else winding < 0]


def draw_face_mask_3d(
    canvas: np.ndarray,
    pose: "FacePose | None",
    mask_rgba: np.ndarray,
    *,
    quad: "np.ndarray | None" = None,
    mirrored: bool = False,
    scale: float = 1.0,
    fit: "tuple[float, float, float] | None" = None,
) -> np.ndarray:
    """Warp ``mask_rgba`` onto the tracked face *mesh* rather than a flat plane.

    Same contract as :func:`draw_face_mask` -- same arguments, same clipping,
    mutates ``canvas`` in place -- but the artwork is cut into triangles that
    follow the face's actual geometry, so it bends over the nose and cheeks and
    foreshortens when the head turns instead of sliding like a sticker.

    Falls back to the flat placement whenever there is no mesh to warp onto,
    which keeps this a drop-in replacement rather than a second code path the
    caller has to reason about.
    """
    mesh = None if pose is None else getattr(pose, "mesh", None)
    if mesh is None:
        return draw_face_mask(
            canvas, pose, mask_rgba, quad=quad, mirrored=mirrored, scale=scale,
            fit=fit,
        )
    if quad is None:
        return canvas

    from zoomblur.faces import _camera_matrix, canonical_face_mesh  # noqa: PLC0415

    height, width = canvas.shape[:2]
    tris, face_count, _ring_size, mesh_triangles = _warp_triangles()
    if len(mesh) < face_count:
        return draw_face_mask(
            canvas, pose, mask_rgba, quad=quad, mirrored=mirrored, scale=scale,
            fit=fit,
        )

    # The same plane the flat placement uses, so a mask that is correctly sized
    # and centred flat stays so here.
    mask_h, mask_w = mask_rgba.shape[:2]
    x_left, y_top, plane_w, plane_h = _mask_plane(mask_rgba, scale, fit)
    verts = np.vstack(
        [canonical_face_mesh()[0], _skirt_ring(x_left, y_top, plane_w, plane_h)]
    )
    source = np.empty((len(verts), 2), dtype=np.float32)
    source[:, 0] = (verts[:, 0] - x_left) / plane_w * mask_w
    source[:, 1] = (y_top - verts[:, 1]) / plane_h * mask_h

    # The skirt is rigid: it rides the solved pose, exactly as the flat mask does.
    rotation = np.array(pose.rotation, dtype=np.float64)
    skirt = verts[face_count:]
    camera_z = (cv2.Rodrigues(rotation)[0] @ skirt.T)[2] + float(pose.translation[2])
    if not np.all(camera_z > _MIN_CAMERA_DEPTH):
        return canvas
    projected, _ = cv2.projectPoints(
        skirt, rotation, np.array(pose.translation, dtype=np.float64),
        _camera_matrix(width, height), np.zeros((4, 1), dtype=np.float64),
    )
    target = np.vstack([mesh[:face_count], projected.reshape(-1, 2)]).astype(np.float32)
    if mirrored:
        target[:, 0] = (width - 1) - target[:, 0]
    if not np.isfinite(target).all():
        return canvas

    # One ROI for the whole warp: the mask's bounding box, clipped to the
    # window and the frame, so cost tracks the mask's size not the frame's.
    x0 = max(0, int(target[:, 0].min()), int(quad[:, 0].min()))
    x1 = min(width, int(target[:, 0].max()) + 1, int(quad[:, 0].max()) + 1)
    y0 = max(0, int(target[:, 1].min()), int(quad[:, 1].min()))
    y1 = min(height, int(target[:, 1].max()) + 1, int(quad[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return canvas
    roi_w, roi_h = x1 - x0, y1 - y0
    target -= (x0, y0)

    # Back-face culling.  Turn your head and the far side of the mesh wraps
    # around into view; its triangles project onto the near side and, drawn in
    # index order, paint over it -- a solid slab with a seam down the middle
    # and the eye holes filled in.  A triangle facing away has its projected
    # winding reversed, which is the whole test.  Mirroring flips every
    # winding, so the expected sign flips with it.
    # Only the face mesh is culled: the skirt lies flat on the mask plane, so
    # culling it by winding would throw away the whole outside of the artwork.
    tris = np.vstack([
        front_facing(target, tris[:mesh_triangles], mirrored=mirrored),
        tris[mesh_triangles:],
    ])

    warped = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)
    patch_mask = np.empty((roi_h, roi_w), dtype=np.uint8)
    for tri in tris:
        dst_tri = target[tri]
        bx, by, bw, bh = cv2.boundingRect(dst_tri)
        # Clip to the ROI *before* warping.  A triangle reaching outside it
        # would otherwise have pixels rendered only to be thrown away, and at
        # large --face-mask-scale its bounding box can exceed the ROI outright,
        # which silently truncated the scratch buffer into a shape mismatch.
        x_from, y_from = max(bx, 0), max(by, 0)
        x_to, y_to = min(bx + bw, roi_w), min(by + bh, roi_h)
        if x_to <= x_from or y_to <= y_from:
            continue
        # float32 on both sides: getAffineTransform rejects float64, and
        # subtracting an int tuple from a float32 array promotes to float64.
        local = dst_tri - np.array((x_from, y_from), dtype=np.float32)
        transform = cv2.getAffineTransform(source[tri], local)
        patch = cv2.warpAffine(
            mask_rgba, transform, (x_to - x_from, y_to - y_from),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        cover = patch_mask[: y_to - y_from, : x_to - x_from]
        cover.fill(0)
        cv2.fillConvexPoly(cover, local.astype(np.int32), 255)
        inside = cover > 0
        warped[y_from:y_to, x_from:x_to][inside] = patch[inside]

    _blend_rgba(canvas, warped, quad, x0, y0, y1, x1)
    return canvas


def draw_face_anchors(
    canvas: np.ndarray, pose: "FacePose | None", *, mirrored: bool = False
) -> np.ndarray:
    """Mark the six landmarks the pose was solved from -- an alignment ruler.

    The mask is placed so its eye holes land on the two eye anchors, so
    "is it aligned?" becomes a thing you can look at: if the eye crosses sit
    in the eye holes, the fit is right, and if they do not, the drift is
    visible and measurable instead of a matter of taste.
    """
    if pose is None or not pose.anchors:
        return canvas
    width = canvas.shape[1]
    eyes = (2, 3)  # outer eye corners: the pair the mask is anchored to
    for i, (x, y) in enumerate(pose.anchors):
        px = int(round(width - 1 - x if mirrored else x))
        py = int(round(y))
        colour = (80, 240, 80) if i in eyes else (200, 200, 200)
        size = 9 if i in eyes else 5
        cv2.line(canvas, (px - size, py), (px + size, py), colour, 1, cv2.LINE_AA)
        cv2.line(canvas, (px, py - size), (px, py + size), colour, 1, cv2.LINE_AA)
    return canvas


def draw_face_mask(
    canvas: np.ndarray,
    pose: "FacePose | None",
    mask_rgba: np.ndarray,
    *,
    quad: "np.ndarray | None" = None,
    mirrored: bool = False,
    scale: float = 1.0,
    fit: "tuple[float, float, float] | None" = None,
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
    mask_h, mask_w = mask_rgba.shape[:2]
    cz = float(_MODEL_POINTS[2][2]) + MASK_FORWARD_OFFSET
    x_left, y_top, plane_w, plane_h = _mask_plane(mask_rgba, scale, fit)

    # Corners in face-plane order matching ``src`` below: TL, TR, BR, BL.
    corners_3d = np.array(
        [
            (x_left, y_top, cz),
            (x_left + plane_w, y_top, cz),
            (x_left + plane_w, y_top - plane_h, cz),
            (x_left, y_top - plane_h, cz),
        ],
        dtype=np.float64,
    )
    rotation = np.array(pose.rotation, dtype=np.float64)
    # Reject a plane at or behind the camera *before* projecting.  Checking
    # the projected points for inf/nan is not enough: a Z of a few ulps above
    # zero divides out to huge-but-finite coordinates that pass isfinite and
    # then smear the artwork across the whole frame.
    camera_z = (
        cv2.Rodrigues(rotation)[0] @ corners_3d.T
    )[2] + float(pose.translation[2])
    if not np.all(camera_z > _MIN_CAMERA_DEPTH):
        return canvas

    projected, _ = cv2.projectPoints(
        corners_3d,
        rotation,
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

    _blend_rgba(canvas, warped, quad, x0, y0, y1, x1)
    return canvas


def window_quad(fingertips, width: int, height: int, *, hand_tracking: bool,
                mirrored: bool = False) -> "np.ndarray | None":
    """The region the augmentations may touch.

    With hands tracked this is the quadrilateral the fingers frame, and "no
    window, no augmentation" holds.  With hand tracking off there is no window
    concept at all, so the whole frame is the window.
    """
    if not hand_tracking:
        return np.array(
            [(0, 0), (width, 0), (width, height), (0, height)], dtype=np.int32
        )
    return hand_quad(fingertips, width, height, mirrored=mirrored)


def augment(
    canvas: np.ndarray,
    settings,
    *,
    fingertips=(),
    face_pose=None,
    person_mask=None,
    mirrored: bool = False,
) -> np.ndarray:
    """Draw the portal, the mask and the fingertips onto ``canvas`` in place.

    One composition shared by the preview window and the outgoing virtual-camera
    frame, so what a meeting sees and what you see cannot drift apart.  The two
    differ only in ``mirrored``: the preview flips the image, the outgoing frame
    does not.

    Every draw is individually guarded.  A broken overlay must cost you an
    effect, never the video feed -- for the sink especially, an exception here
    would stall a live meeting.
    """
    height, width = canvas.shape[:2]
    window = window_quad(
        fingertips, width, height,
        hand_tracking=bool(settings.hand_tracking), mirrored=mirrored,
    )

    if settings.portal_scene and person_mask is not None and window is not None:
        try:
            draw_portal(
                canvas, window,
                load_mask_rgba(settings.portal_scene)[:, :, :3],
                person_mask, mirrored=mirrored,
            )
        except Exception:  # noqa: BLE001
            logger.debug("Portal overlay failed", exc_info=True)

    if settings.face_mask:
        try:
            if settings.face_mask_debug:
                draw_face_anchors(canvas, face_pose, mirrored=mirrored)
            draw = draw_face_mask_3d if settings.face_mask_3d else draw_face_mask
            art = load_mask_rgba(settings.face_mask_path or None)
            draw(
                canvas, face_pose, art,
                quad=window, mirrored=mirrored,
                scale=float(settings.face_mask_scale),
                # The path is only known here, and a solid mask needs its
                # sidecar to say where its eyes are.
                fit=load_mask_fit(settings.face_mask_path or None, art),
            )
        except Exception:  # noqa: BLE001
            logger.debug("Face mask overlay failed", exc_info=True)

    if settings.hand_tracking:
        try:
            draw_fingertips(canvas, fingertips, mirrored=mirrored)
        except Exception:  # noqa: BLE001
            logger.debug("Fingertip overlay failed", exc_info=True)

    return canvas
