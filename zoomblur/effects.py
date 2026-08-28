"""Background blur and alpha compositing — the pixel-pushing half of ZoomBlur.

Frame budget rationale
----------------------
At the default 1280x720 @ 30 fps the pipeline owns a **33.3 ms** wall-clock
budget per frame.  Measured on an M-series laptop the other stages spend
roughly:

===================  ==========
stage                 typical ms
===================  ==========
camera read              4 - 7
segmentation             6 - 12
virtual-camera send      1 - 3
===================  ==========

which leaves about **8 - 10 ms** for everything in this module.  A naive
full-resolution ``cv2.GaussianBlur`` with the kernel a convincing "Zoom look"
needs (roughly 8 % of the frame width, i.e. ~101 px at 720p) costs ~20-25 ms on
that same machine: it blows the whole budget on its own.

The documented trick, implemented by :func:`blur_background`, is to blur at a
reduced resolution:

1. downscale by ``downscale`` (default 0.5) with ``INTER_AREA`` — itself a box
   filter, so it *pre-blurs* rather than aliasing;
2. Gaussian-blur the small image with a proportionally reduced kernel **and a
   proportionally reduced sigma**, so the blur is measured in units of the
   original frame;
3. upscale back with ``INTER_LINEAR``, whose reconstruction blur further hides
   the missing high frequencies.

Gaussian blur is separable, so the cost is ``O(width * height * k)``.  Halving
the linear resolution quarters the pixel count *and* halves the kernel: ~8x
cheaper, landing the blur at ~3 ms.  Because the output is a low-pass image by
construction, the discarded detail is exactly the detail the blur was going to
destroy — at moderate-to-high strength the result is visually indistinguishable
from a full-resolution blur.  At very low strength the kernel would degenerate,
so :func:`blur_background` transparently falls back to a full-resolution blur.

Contract
--------
Every function here is pure: inputs are never mutated, no global state is read
or written, and the same arguments always produce the same output.  Shapes,
dtypes and ranges are validated up front and rejected with a precise
:class:`ValueError` — a wrong-shaped mask is a programming error in a caller,
not something to silently paper over at 30 fps.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "blur_radius_for",
    "blur_background",
    "composite",
    "process_frame",
    "MAX_BLUR_FRACTION",
]

#: Kernel size at ``strength == 100``, as a fraction of the frame width.
#: 8 % is ~101 px at 720p, which reads as a fully dissolved background while
#: still being cheap enough to compute at the reduced resolution.
MAX_BLUR_FRACTION: float = 0.08

#: Below this many pixels the reduced-resolution path stops paying off (the
#: kernel would collapse to 3 px and the resize overhead dominates), so
#: :func:`blur_background` blurs at full resolution instead.
_MIN_SMALL_KERNEL: int = 3

#: Tolerance for the mask range check.  Segmenters that upsample or feather a
#: mask can overshoot [0, 1] by an ulp or two; anything beyond this is a bug.
_MASK_RANGE_EPS: float = 1e-3

#: ``cv2.blendLinear`` does the whole uint8 alpha blend in one multithreaded
#: SIMD pass and is ~16x faster than the equivalent numpy expression at 720p
#: (0.26 ms vs 4.3 ms measured).  It lives in ``imgproc`` and is present in
#: every mainstream OpenCV build, but it is not worth crashing over: if a build
#: lacks it we fall back to the numpy path in :func:`composite`.
_HAS_BLEND_LINEAR: bool = hasattr(cv2, "blendLinear")
if not _HAS_BLEND_LINEAR:  # pragma: no cover - depends on the OpenCV build
    logger.debug("cv2.blendLinear unavailable; using the numpy composite path")


def _as_odd(value: int) -> int:
    """Round ``value`` up to the nearest odd integer (cv2 kernels must be odd)."""
    return value if value % 2 == 1 else value + 1


def _sigma_for_kernel(ksize: int) -> float:
    """Return OpenCV's implied Gaussian sigma for a kernel of ``ksize`` px.

    Mirrors the formula ``cv2.getGaussianKernel`` uses when ``sigma <= 0``.
    We need it explicitly so the reduced-resolution blur can scale sigma by the
    same factor as the kernel and stay metrically identical to the full-res one.
    """
    return 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8


def _validate_bgr(frame: np.ndarray, name: str) -> None:
    """Raise :class:`ValueError` unless ``frame`` is an HxWx3 uint8 BGR image."""
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"{name} must have shape (H, W, 3); got {frame.shape!r}"
        )
    if frame.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8; got {frame.dtype!r}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty; got shape {frame.shape!r}")


def blur_radius_for(strength: int, frame_width: int) -> int:
    """Map a 0-100 user slider to an odd Gaussian kernel size in pixels.

    The mapping is linear in the frame width so the perceived amount of blur is
    resolution independent: ``strength == 100`` yields a kernel of about
    :data:`MAX_BLUR_FRACTION` of ``frame_width``.

    Parameters
    ----------
    strength:
        User-facing blur strength, clamped into ``0..100``.
    frame_width:
        Width of the frame the kernel will be applied to, in pixels.

    Returns
    -------
    int
        ``0`` when no blur should be applied at all (``strength <= 0``),
        otherwise an odd integer ``>= 3``.
    """
    if frame_width < 1:
        raise ValueError(f"frame_width must be >= 1; got {frame_width}")
    strength = int(max(0, min(100, int(strength))))
    if strength == 0:
        return 0
    radius = int(round(frame_width * MAX_BLUR_FRACTION * (strength / 100.0)))
    return _as_odd(max(3, radius))


def blur_background(
    frame_bgr: np.ndarray,
    strength: int,
    *,
    downscale: float = 0.5,
) -> np.ndarray:
    """Return a fully blurred copy of ``frame_bgr``.

    The whole frame is blurred; :func:`composite` is what puts the sharp person
    back on top.  Blurring everything is both simpler and faster than trying to
    blur only the masked region, because a masked blur would still have to read
    the neighbourhood of every boundary pixel.

    Parameters
    ----------
    frame_bgr:
        HxWx3 uint8 BGR frame.  Never mutated.
    strength:
        0-100 slider value; see :func:`blur_radius_for`.
    downscale:
        Linear scale factor in ``(0, 1]`` for the reduced-resolution blur.
        ``1.0`` disables the optimisation and blurs at full resolution.

    Returns
    -------
    numpy.ndarray
        A new HxWx3 uint8 array.  At ``strength == 0`` this is a plain copy of
        the input, so the caller always owns the result.
    """
    _validate_bgr(frame_bgr, "frame_bgr")
    if not (0.0 < float(downscale) <= 1.0):
        raise ValueError(f"downscale must be in (0, 1]; got {downscale!r}")

    height, width = frame_bgr.shape[:2]
    ksize = blur_radius_for(strength, width)
    if ksize == 0:
        return frame_bgr.copy()

    sigma = _sigma_for_kernel(ksize)
    scale = float(downscale)

    small_w = max(1, int(round(width * scale)))
    small_h = max(1, int(round(height * scale)))
    # The effective scale after integer rounding; use it for the kernel so the
    # blur stays metrically correct on tiny or odd-sized frames.
    eff_scale = min(small_w / width, small_h / height)
    small_k = _as_odd(int(round(ksize * eff_scale)))

    if scale >= 1.0 or small_k < _MIN_SMALL_KERNEL or small_w < 8 or small_h < 8:
        # Full-resolution path: either the caller asked for it, or the frame is
        # so small / the kernel so gentle that downscaling would cost more than
        # it saves and would visibly quantise the result.
        return cv2.GaussianBlur(frame_bgr, (ksize, ksize), sigma, dst=None)

    # Keep the kernel inside the reduced image; OpenCV tolerates larger kernels
    # but pays for them with border handling we do not need.
    small_k = min(small_k, _as_odd(min(small_w, small_h) - 1) - 2)
    small_k = max(_MIN_SMALL_KERNEL, small_k)
    small_sigma = sigma * eff_scale

    small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    cv2.GaussianBlur(small, (small_k, small_k), small_sigma, dst=small)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _validate_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Validate ``mask`` against an HxW frame and return it as float32 HxW.

    Accepts ``(H, W)`` or ``(H, W, 1)``, float32 or float64.  Returns a
    float32 view/array that is safe to broadcast against a 3-channel frame; the
    input is never modified.
    """
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"mask must be a numpy.ndarray, got {type(mask).__name__}")
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        raise ValueError(
            f"mask must have shape (H, W) or (H, W, 1); got {mask.shape!r}"
        )
    if mask.shape != (height, width):
        raise ValueError(
            "mask shape does not match the frame: mask is "
            f"{mask.shape[1]}x{mask.shape[0]} (WxH) but the frame is "
            f"{width}x{height} (WxH); resize the mask to the frame before "
            "compositing"
        )
    if mask.dtype == np.float32:
        out = mask
    elif mask.dtype == np.float64:
        out = mask.astype(np.float32, copy=False)
    else:
        raise ValueError(
            f"mask must have dtype float32 (float64 accepted); got {mask.dtype!r}. "
            "Integer masks must be scaled into [0, 1] first."
        )

    if out.size:
        lo = float(out.min())
        hi = float(out.max())
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("mask contains NaN or infinite values")
        if lo < -_MASK_RANGE_EPS or hi > 1.0 + _MASK_RANGE_EPS:
            raise ValueError(
                f"mask values must lie in [0, 1]; got range [{lo:.4f}, {hi:.4f}]"
            )
    return out


def composite(
    frame_bgr: np.ndarray,
    blurred_bgr: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Alpha-blend ``frame_bgr`` over ``blurred_bgr`` using ``mask``.

    Computes ``out = frame * mask + blurred * (1 - mask)`` where ``mask == 1``
    means "person" (keep sharp) and ``mask == 0`` means "background" (keep
    blurred).

    The fast path is ``cv2.blendLinear``, which evaluates
    ``(frame * w1 + blurred * w2) / (w1 + w2)`` directly on the uint8 images in
    one multithreaded SIMD pass — no float32 copy of either frame is ever
    materialised.  The weights sum to 1 by construction, so the normalising
    division is a no-op and the result is the plain alpha blend, rounded rather
    than truncated.  It costs ~0.26 ms at 720p against ~4.3 ms for the numpy
    formulation, which matters: composite runs once per frame inside an
    ~8 ms budget.

    The fallback path (only if the OpenCV build lacks ``blendLinear``) uses the
    algebraically equivalent ``out = blurred + (frame - blurred) * mask``, which
    needs a single float32 temporary instead of the three a literal
    transcription would allocate.  The mask is broadcast as an ``(H, W, 1)``
    *view*, so the 3-channel expansion costs nothing, and ``convertScaleAbs``
    does the rounding and saturating cast back to uint8 in one pass — the blend
    of two non-negative images is non-negative, so the absolute value is inert.

    Parameters
    ----------
    frame_bgr, blurred_bgr:
        HxWx3 uint8 BGR images of identical shape.  Neither is mutated.
    mask:
        float32 HxW (or HxWx1) alpha in ``[0, 1]``, matching the frame's HxW.

    Returns
    -------
    numpy.ndarray
        A new HxWx3 uint8 array.
    """
    _validate_bgr(frame_bgr, "frame_bgr")
    _validate_bgr(blurred_bgr, "blurred_bgr")
    if frame_bgr.shape != blurred_bgr.shape:
        raise ValueError(
            "frame_bgr and blurred_bgr must have the same shape; got "
            f"{frame_bgr.shape!r} and {blurred_bgr.shape!r}"
        )

    height, width = frame_bgr.shape[:2]
    alpha = _validate_mask(mask, height, width)

    if _HAS_BLEND_LINEAR:
        # np.subtract with an `out` we own keeps this to one temporary.
        inverse = np.subtract(np.float32(1.0), alpha, dtype=np.float32)
        return cv2.blendLinear(frame_bgr, blurred_bgr, alpha, inverse)

    # Fallback: one float32 temporary for the whole blend.
    diff = np.subtract(frame_bgr, blurred_bgr, dtype=np.float32)
    diff *= alpha[:, :, np.newaxis]  # broadcast view, no 3-channel copy
    diff += blurred_bgr
    return cv2.convertScaleAbs(diff)


def process_frame(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    strength: int,
    *,
    downscale: float = 0.5,
) -> np.ndarray:
    """Blur the background of ``frame_bgr`` and composite the person back on top.

    Convenience wrapper around :func:`blur_background` + :func:`composite` — the
    exact call the pipeline makes once per frame.

    When ``strength`` resolves to no blur at all the function short-circuits and
    returns a copy of the input: compositing a frame against itself is a
    guaranteed no-op, and skipping it saves the entire blur + blend cost.

    Parameters
    ----------
    frame_bgr:
        HxWx3 uint8 BGR frame.  Never mutated.
    mask:
        float32 HxW alpha in ``[0, 1]``; ``1`` = person.
    strength:
        0-100 slider value.
    downscale:
        Reduced-resolution blur factor in ``(0, 1]``.

    Returns
    -------
    numpy.ndarray
        A new HxWx3 uint8 array owned by the caller.
    """
    _validate_bgr(frame_bgr, "frame_bgr")
    height, width = frame_bgr.shape[:2]
    # Validate the mask even on the short-circuit path so a broken segmenter is
    # reported at strength 0 too, instead of only once the user drags the slider.
    _validate_mask(mask, height, width)

    if blur_radius_for(strength, width) == 0:
        return frame_bgr.copy()

    blurred = blur_background(frame_bgr, strength, downscale=downscale)
    return composite(frame_bgr, blurred, mask)
