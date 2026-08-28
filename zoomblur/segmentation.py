"""Person/background segmentation backends and mask post-processing.

This module answers exactly one question per frame: *for every pixel, how much
of it is person?*  The answer is a ``float32`` HxW array in ``[0, 1]`` at the
**frame's** resolution, where ``1`` means "keep sharp" and ``0`` means "blur".

Three backends implement the :class:`Segmenter` protocol:

============  =====================================================  ==========
backend id    implementation                                          needs
============  =====================================================  ==========
``mediapipe``  :class:`MediaPipeSegmenter` — modern ``mediapipe``     mediapipe
               ``tasks.vision.ImageSegmenter`` if a ``.tflite`` model  + a model
               is already cached locally, otherwise the legacy
               ``solutions.selfie_segmentation`` graph, which bundled
               its own model up to mediapipe 0.10 and is gone in 1.x.
               So on a current wheel this backend needs a cached
               ``.tflite``, and :func:`available_backends` only lists
               it once one exists.
``onnx``       :class:`OnnxSegmenter` — any single-input selfie/      onnxruntime
               portrait matting network, layout sniffed from the       + a model
               session signature.
``none``       :class:`NullSegmenter` — a *fake*: a soft centred      nothing
               ellipse.  It performs no segmentation whatsoever and
               exists so the rest of the pipeline is runnable and
               testable on a machine with no model installed.
============  =====================================================  ==========

Cost model
----------
Segmentation owns roughly 6-12 ms of the 33 ms frame budget at 30 fps, and the
networks are convolutional: cost scales with pixel count.  Running inference at
the full 1280x720 would be ~26x the work of the default 256x144 inference size
for a mask whose useful detail is a handful of pixels of edge accuracy.  So
every segmenter here follows the same three-step shape:

1. ``cv2.resize`` the BGR frame down to the configured inference size with
   ``INTER_AREA`` (into a preallocated buffer),
2. run the network on the small image,
3. hand the small raw mask to :class:`MaskPostProcessor`, which feathers it,
   blends it with the previous frame's mask (temporal EMA, killing the
   shimmer that per-frame inference produces on a static subject) and
   upscales it to the frame size with ``INTER_LINEAR``.

Step 3 is deliberately a separate, reusable object so the user can retune
feather/smoothing live without rebuilding the network.  It must run **exactly
once per frame**: feathering a mask that has already been feathered and
upscaled costs ~6x more (a kernel at 1280x720 instead of 256x144) while barely
moving the edge, which makes ``mask_feather`` look inert.  Hence the split:

* :meth:`Segmenter.mask_raw` returns the network's mask at *inference* scale,
  untouched.  :class:`Pipeline` calls this and runs its own
  :class:`MaskPostProcessor` — the only one built from
  :class:`~zoomblur.config.Settings` — on the small mask.
* :meth:`Segmenter.mask` is the standalone convenience path: it applies the
  segmenter's own post-processor and returns a frame-sized mask, so a caller
  outside the pipeline still gets a usable alpha map from one call.

Import discipline
-----------------
Only ``numpy`` and ``cv2`` are imported at module scope.  ``mediapipe`` and
``onnxruntime`` are imported *inside* the constructors that need them, so this
module imports cleanly on a machine that has neither, and :func:`create_segmenter`
never raises: it logs a warning and steps down the chain to the next backend.
Nothing here ever touches the network — a model file is used only if it is
already present on disk.
"""

from __future__ import annotations

import glob
import logging
import os
import pathlib
from typing import Any, Final, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "BACKENDS",
    "MaskPostProcessor",
    "MediaPipeSegmenter",
    "NullSegmenter",
    "OnnxSegmenter",
    "Segmenter",
    "available_backends",
    "cache_dir",
    "create_segmenter",
    "find_mediapipe_model",
    "find_onnx_model",
]

#: Backend identifiers accepted by :func:`create_segmenter`, in ``auto`` order.
BACKENDS: Final[tuple[str, ...]] = ("mediapipe", "onnx", "none")

#: Environment overrides for the two model lookups.
ENV_ONNX_MODEL: Final[str] = "ZOOMBLUR_ONNX_MODEL"
ENV_MEDIAPIPE_MODEL: Final[str] = "ZOOMBLUR_MEDIAPIPE_MODEL"

_DEFAULT_INFERENCE_SIZE: Final[tuple[int, int]] = (256, 144)
_MIN_INFERENCE_DIM: Final[int] = 32
_MAX_INFERENCE_DIM: Final[int] = 1024
_MAX_FEATHER: Final[int] = 31
_MAX_SMOOTHING: Final[float] = 0.95


# --------------------------------------------------------------------------- #
# small shared helpers
# --------------------------------------------------------------------------- #
def cache_dir() -> pathlib.Path:
    """Return the directory ZoomBlur looks in for locally cached models.

    ``$ZOOMBLUR_CACHE_DIR`` wins, then ``$XDG_CACHE_HOME/zoomblur``, then the
    conventional ``~/.cache/zoomblur``.  The directory is **not** created: this
    function is a pure lookup and is safe to call at import time.
    """
    override = os.environ.get("ZOOMBLUR_CACHE_DIR", "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = pathlib.Path(xdg).expanduser() if xdg else pathlib.Path.home() / ".cache"
    return base / "zoomblur"


def _find_model(env_var: str, suffix: str, prefer: tuple[str, ...]) -> pathlib.Path | None:
    """Locate an already-present model file, or return ``None``.

    Looks at ``$env_var`` first (an explicit path always wins, and a broken one
    is reported loudly because the user clearly meant it), then globs
    ``cache_dir()`` for ``*suffix``.  Candidates whose name contains one of
    ``prefer`` sort first so a hand-dropped ``selfie_segmenter.tflite`` beats an
    unrelated model that happens to share the directory.  Never downloads.
    """
    override = os.environ.get(env_var, "").strip()
    if override:
        path = pathlib.Path(override).expanduser()
        if path.is_file():
            return path
        logger.warning("%s points at %s, which is not a file; ignoring it", env_var, path)

    directory = cache_dir()
    try:
        if not directory.is_dir():
            return None
        matches = sorted(
            pathlib.Path(p)
            for p in glob.glob(str(directory / f"*{suffix}"))
            if pathlib.Path(p).is_file()
        )
    except OSError:  # unreadable cache dir, exotic filesystem, ...
        logger.debug("Could not scan %s for %s models", directory, suffix, exc_info=True)
        return None
    if not matches:
        return None
    matches.sort(key=lambda p: (not any(token in p.name.lower() for token in prefer), p.name))
    return matches[0]


def find_mediapipe_model() -> pathlib.Path | None:
    """Return a cached MediaPipe ``.tflite`` segmentation model, if one exists."""
    return _find_model(ENV_MEDIAPIPE_MODEL, ".tflite", ("selfie", "segment"))


def find_onnx_model() -> pathlib.Path | None:
    """Return a cached ``.onnx`` segmentation model, if one exists."""
    return _find_model(ENV_ONNX_MODEL, ".onnx", ("selfie", "segment", "matting", "human"))


def _normalize_inference_size(size: tuple[int, int]) -> tuple[int, int]:
    """Validate and clamp a ``(width, height)`` inference size."""
    try:
        width, height = (int(size[0]), int(size[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"inference_size must be a (width, height) pair; got {size!r}") from exc
    width = max(_MIN_INFERENCE_DIM, min(_MAX_INFERENCE_DIM, width))
    height = max(_MIN_INFERENCE_DIM, min(_MAX_INFERENCE_DIM, height))
    return width, height


def _odd_kernel(value: int, limit: int = _MAX_FEATHER) -> int:
    """Coerce ``value`` to an odd kernel size in ``[0, limit]`` (0 disables)."""
    try:
        k = int(value)
    except (TypeError, ValueError):
        return 0
    if k <= 1:
        return 0
    k = min(k, limit)
    if k % 2 == 0:
        k -= 1
    return k if k >= 3 else 0


def _validate_bgr(frame_bgr: np.ndarray) -> tuple[int, int]:
    """Check a BGR frame and return its ``(width, height)``."""
    if not isinstance(frame_bgr, np.ndarray):
        raise ValueError(f"frame_bgr must be a numpy array; got {type(frame_bgr).__name__}")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr must be HxWx3 BGR; got shape {frame_bgr.shape!r}")
    height, width = frame_bgr.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError(f"frame_bgr must be non-empty; got shape {frame_bgr.shape!r}")
    return width, height


def _as_float_mask(raw: np.ndarray) -> np.ndarray:
    """Coerce an arbitrary segmenter output to a 2-D ``float32`` array.

    Accepts HxW, HxWx1 and 1xHxW; scales integer masks by ``1/255``.  The result
    may alias ``raw`` — callers must copy before mutating.
    """
    if not isinstance(raw, np.ndarray):
        raise ValueError(f"mask must be a numpy array; got {type(raw).__name__}")
    mask = raw
    if mask.ndim == 3:
        if mask.shape[2] == 1:
            mask = mask[:, :, 0]
        elif mask.shape[0] == 1:
            mask = mask[0]
        else:
            raise ValueError(f"mask must be single-channel; got shape {raw.shape!r}")
    if mask.ndim != 2:
        raise ValueError(f"mask must be a 2-D HxW array; got shape {raw.shape!r}")
    if mask.size == 0:
        raise ValueError("mask must be non-empty")
    if mask.dtype == np.float32:
        return mask
    if np.issubdtype(mask.dtype, np.integer) or mask.dtype == np.bool_:
        scale = 1.0 / 255.0 if mask.dtype != np.bool_ else 1.0
        return mask.astype(np.float32) * np.float32(scale)
    return mask.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
# mask post-processing
# --------------------------------------------------------------------------- #
class MaskPostProcessor:
    """Feather + temporal-EMA + upscale helper for downscaled inference.

    Order of operations is chosen for cost, not taste: feathering and blending
    happen at the *raw* (small) resolution, where a 9x9 Gaussian over 256x144
    costs ~0.05 ms instead of ~1.4 ms at 720p, and only the final upscale runs
    at frame size.  ``INTER_LINEAR`` on the way up is itself a mild low-pass, so
    the edge stays soft rather than blocky.

    Parameters
    ----------
    feather:
        Odd Gaussian kernel in *inference-scale* pixels.  ``0``/``1`` disables
        feathering; values are clamped to 31 and rounded down to odd.  The
        kernel is additionally clamped to the mask's own dimensions so a large
        feather on a tiny mask cannot raise inside OpenCV.
    smoothing:
        EMA weight of the *previous* mask, in ``[0, 0.95]``.  ``0`` disables
        temporal smoothing entirely; ``0.6`` (the default) means each new mask
        contributes 40 % — enough to kill per-frame shimmer, short enough that
        a real movement settles within ~4 frames.

    Notes
    -----
    :meth:`process` returns a buffer **owned by this object**, valid until the
    next :meth:`process` call.  The pipeline consumes the mask immediately
    (blur + composite) and never holds it across frames; anything that does
    must copy.
    """

    __slots__ = ("_ema_scratch", "_feather", "_norm", "_out", "_prev", "_smoothing")

    def __init__(self, feather: int = 9, smoothing: float = 0.6) -> None:
        self._feather: int = _odd_kernel(feather)
        try:
            smooth = float(smoothing)
        except (TypeError, ValueError):
            smooth = 0.0
        if not np.isfinite(smooth):
            smooth = 0.0
        self._smoothing: float = float(min(_MAX_SMOOTHING, max(0.0, smooth)))
        self._prev: np.ndarray | None = None
        self._ema_scratch: np.ndarray | None = None
        self._norm: np.ndarray | None = None
        self._out: np.ndarray | None = None

    # -- introspection ----------------------------------------------------- #
    @property
    def feather(self) -> int:
        """Effective odd feather kernel (0 when disabled)."""
        return self._feather

    @property
    def smoothing(self) -> float:
        """Effective EMA weight of the previous mask."""
        return self._smoothing

    def reset(self) -> None:
        """Drop the temporal history (call on resolution/backend changes)."""
        self._prev = None
        self._ema_scratch = None

    # -- hot path ---------------------------------------------------------- #
    def process(self, raw_mask: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
        """Feather, temporally smooth and resize ``raw_mask`` to ``out_size``.

        Parameters
        ----------
        raw_mask:
            HxW (or HxWx1 / 1xHxW) mask, any numeric dtype.  Integer masks are
            interpreted as ``0-255``.  Never mutated.
        out_size:
            Target ``(width, height)`` — OpenCV order, i.e. the *frame* size.

        Returns
        -------
        numpy.ndarray
            ``float32`` HxW in ``[0, 1]`` with ``shape == (height, width)``.
        """
        mask = _as_float_mask(raw_mask)
        try:
            out_w, out_h = (int(out_size[0]), int(out_size[1]))
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"out_size must be a (width, height) pair; got {out_size!r}") from exc
        if out_w <= 0 or out_h <= 0:
            raise ValueError(f"out_size must be positive; got {out_size!r}")

        # 1. Normalise into a private buffer: clips to [0, 1] and de-aliases the
        #    caller's array in the same pass, so every later step can work in
        #    place without surprising whoever produced the raw mask.
        work = self._buffer("_norm", mask.shape)
        np.clip(mask, 0.0, 1.0, out=work)

        # 2. Feather at inference scale (in-place; OpenCV allows src is dst).
        k = self._feather
        if k >= 3:
            limit = min(work.shape[0], work.shape[1])
            if limit % 2 == 0:
                limit -= 1
            k = min(k, max(limit, 0))
            if k % 2 == 0:
                k -= 1
            if k >= 3:
                cv2.GaussianBlur(work, (k, k), 0, dst=work, borderType=cv2.BORDER_REPLICATE)

        # 3. Temporal EMA against the previous mask, ping-ponging two buffers so
        #    a steady-state frame allocates nothing.
        s = self._smoothing
        if s > 0.0:
            prev = self._prev
            if prev is not None and prev.shape == work.shape:
                dst = self._ema_scratch
                if dst is None or dst.shape != work.shape or dst is prev:
                    dst = np.empty_like(work)
                cv2.addWeighted(work, 1.0 - s, prev, s, 0.0, dst=dst)
                self._ema_scratch = prev
                self._prev = dst
                work = dst
            else:
                # First frame after a reset or a resolution change: seed the
                # history instead of blending across incompatible shapes.
                self._prev = work.copy()
                self._ema_scratch = None
                work = self._prev

        # 4. Upscale to frame size.  Same-size is the common case for a mask
        #    that a backend already returned at frame resolution: skip the copy.
        if work.shape[0] == out_h and work.shape[1] == out_w:
            return work
        out = self._buffer("_out", (out_h, out_w))
        interpolation = (
            cv2.INTER_LINEAR if (out_w >= work.shape[1] and out_h >= work.shape[0]) else cv2.INTER_AREA
        )
        cv2.resize(work, (out_w, out_h), dst=out, interpolation=interpolation)
        return out

    # -- internals --------------------------------------------------------- #
    def _buffer(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable float32 buffer of ``shape`` for the given slot."""
        buf: np.ndarray | None = getattr(self, slot)
        if buf is None or buf.shape != shape:
            buf = np.empty(shape, dtype=np.float32)
            setattr(self, slot, buf)
        return buf

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MaskPostProcessor(feather={self._feather}, smoothing={self._smoothing:.2f})"


# --------------------------------------------------------------------------- #
# protocol + shared base
# --------------------------------------------------------------------------- #
class Segmenter(Protocol):
    """Anything that can turn a BGR frame into a person-probability mask."""

    name: str

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a ``float32`` mask in ``[0, 1]`` shaped like ``frame_bgr``'s HxW."""
        ...

    def mask_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the network's mask at *inference* scale, unfeathered.

        This is what :class:`~zoomblur.pipeline.Pipeline` consumes so that the
        feather/EMA configured in :class:`~zoomblur.config.Settings` is applied
        once, on the small mask, before a single upscale to frame size.
        Implementations may return a buffer they reuse between calls.
        """
        ...

    def close(self) -> None:
        """Release native resources.  Must be idempotent."""
        ...


class _BaseSegmenter:
    """Shared plumbing: downscale, delegate to ``_infer``, post-process, upscale.

    Subclasses implement :meth:`_infer`, which receives the *small* BGR image
    and returns a raw single-channel mask at whatever resolution the network
    produced.  Everything else — buffer reuse, feather, EMA, upscale, shape
    validation and close-idempotency — lives here.
    """

    name: str = "base"

    def __init__(
        self,
        *,
        inference_size: tuple[int, int] = _DEFAULT_INFERENCE_SIZE,
        feather: int = 9,
        smoothing: float = 0.0,
    ) -> None:
        self.inference_size: tuple[int, int] = _normalize_inference_size(inference_size)
        # Temporal smoothing defaults to *off* here: the Pipeline owns a second
        # MaskPostProcessor configured from Settings and applies the EMA there.
        # Smoothing twice would double the perceived latency of the mask.
        self._post = MaskPostProcessor(feather=feather, smoothing=smoothing)
        self._small: np.ndarray | None = None
        self._closed: bool = False

    # -- public API -------------------------------------------------------- #
    def mask_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Segment ``frame_bgr`` and return the raw mask at *inference* scale.

        No feather, no EMA, no upscale — whatever the network produced.  The
        pipeline uses this so its single :class:`MaskPostProcessor` can work on
        the small mask (see the module docstring); callers that just want an
        alpha map should use :meth:`mask` instead.  The returned array may be a
        buffer owned by the backend and overwritten by the next call.
        """
        _validate_bgr(frame_bgr)
        small = self._downscaled(frame_bgr)
        return self._infer(small)

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Segment ``frame_bgr``; returns float32 HxW in ``[0, 1]``, 1 = person."""
        width, height = _validate_bgr(frame_bgr)
        small = self._downscaled(frame_bgr)
        raw = self._infer(small)
        return self._post.process(raw, (width, height))

    def close(self) -> None:
        """Release the backend.  Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        try:
            self._release()
        except Exception:  # noqa: BLE001 - teardown must never propagate
            logger.debug("%s: error while closing backend", self.name, exc_info=True)
        self._post.reset()

    def reset(self) -> None:
        """Forget temporal state (used by tests and on resolution changes)."""
        self._post.reset()

    def __enter__(self) -> "_BaseSegmenter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        w, h = self.inference_size
        return f"{type(self).__name__}(name={self.name!r}, inference={w}x{h})"

    # -- subclass hooks ---------------------------------------------------- #
    def _infer(self, small_bgr: np.ndarray) -> np.ndarray:
        """Run the network on the downscaled BGR image."""
        raise NotImplementedError

    def _release(self) -> None:
        """Free native handles.  Default: nothing to do."""

    # -- internals --------------------------------------------------------- #
    def _downscaled(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize into a preallocated buffer (INTER_AREA: cheap and anti-aliasing)."""
        target_w, target_h = self.inference_size
        if frame_bgr.shape[1] == target_w and frame_bgr.shape[0] == target_h:
            return frame_bgr
        buf = self._small
        if buf is None or buf.shape != (target_h, target_w, 3) or buf.dtype != frame_bgr.dtype:
            buf = np.empty((target_h, target_w, 3), dtype=frame_bgr.dtype)
            self._small = buf
        interpolation = (
            cv2.INTER_AREA
            if (target_w <= frame_bgr.shape[1] and target_h <= frame_bgr.shape[0])
            else cv2.INTER_LINEAR
        )
        cv2.resize(frame_bgr, (target_w, target_h), dst=buf, interpolation=interpolation)
        return buf


# --------------------------------------------------------------------------- #
# null backend (always available)
# --------------------------------------------------------------------------- #
class NullSegmenter(_BaseSegmenter):
    """A placeholder that does **no segmentation at all**.

    It returns a soft centred ellipse — a crude stand-in for "a person sits in
    the middle of the frame" — so the capture -> blur -> virtual-camera path is
    fully exercisable on a machine with no model installed.  It is deterministic
    (identical frames in, identical mask out; in fact the frame content is
    ignored entirely) which makes it the right fixture for tests, and its name
    says so out loud because a user who ends up here by accident must not
    mistake this for working background removal.

    The falloff is a smoothstep on the normalised ellipse radius, so the edge is
    already soft before any feathering: no hard staircase survives the upscale.
    """

    name = "null-ellipse (no model: placeholder mask)"

    #: Ellipse geometry as fractions of the frame, and the width of the soft rim.
    _CENTER: Final[tuple[float, float]] = (0.5, 0.58)
    _AXES: Final[tuple[float, float]] = (0.30, 0.52)
    _RIM: Final[float] = 0.22

    def __init__(
        self,
        *,
        inference_size: tuple[int, int] = _DEFAULT_INFERENCE_SIZE,
        feather: int = 9,
        smoothing: float = 0.0,
    ) -> None:
        super().__init__(inference_size=inference_size, feather=feather, smoothing=smoothing)
        self._template: np.ndarray | None = None
        logger.warning(
            "Using the null segmenter: the background will be blurred around a "
            "fixed centred ellipse, not around you. Install mediapipe (or drop "
            "an .onnx model in %s) for real segmentation.",
            cache_dir(),
        )

    def _infer(self, small_bgr: np.ndarray) -> np.ndarray:
        height, width = small_bgr.shape[:2]
        template = self._template
        if template is None or template.shape != (height, width):
            template = self._build(width, height)
            self._template = template
        return template

    @classmethod
    def _build(cls, width: int, height: int) -> np.ndarray:
        """Build the ellipse once per resolution — pure numpy, no per-pixel loop."""
        cx, cy = cls._CENTER
        ax, ay = cls._AXES
        # Pixel centres in normalised [0, 1] coordinates.
        xs = ((np.arange(width, dtype=np.float32) + 0.5) / float(width) - cx) / ax
        ys = ((np.arange(height, dtype=np.float32) + 0.5) / float(height) - cy) / ay
        # Broadcast to HxW: radius == 1 is the ellipse boundary.
        radius = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2, dtype=np.float32)
        edge = np.clip((1.0 + cls._RIM - radius) / (2.0 * cls._RIM), 0.0, 1.0)
        # Smoothstep for a perceptually even rim.
        mask = edge * edge * (3.0 - 2.0 * edge)
        return np.ascontiguousarray(mask, dtype=np.float32)


# --------------------------------------------------------------------------- #
# mediapipe backend
# --------------------------------------------------------------------------- #
class MediaPipeSegmenter(_BaseSegmenter):
    """MediaPipe selfie segmentation, modern API first, legacy graph second.

    Construction order:

    1. ``mediapipe.tasks.python.vision.ImageSegmenter`` — the supported API, but
       it needs an explicit ``.tflite`` model file.  We use one **only if it is
       already on disk** (``$ZOOMBLUR_MEDIAPIPE_MODEL`` or ``~/.cache/zoomblur``).
       Nothing is ever downloaded, at import time or later.
    2. ``mediapipe.solutions.selfie_segmentation`` — the legacy graph, whose
       model is bundled inside the wheel, so it works with zero setup.
       ``model_selection`` picks the network: ``0`` is the 256x256 "general"
       model (more accurate, more expensive) and ``1`` the 256x144 "landscape"
       model, which matches our default inference size exactly.  We take
       landscape unless ``high_quality`` is set.

    Raises
    ------
    ImportError
        If ``mediapipe`` is not installed, or neither API can be constructed.
        :func:`create_segmenter` treats this as "step down the chain".
    """

    name = "mediapipe"

    def __init__(
        self,
        *,
        inference_size: tuple[int, int] = _DEFAULT_INFERENCE_SIZE,
        high_quality: bool = False,
        model_path: str | os.PathLike[str] | None = None,
        feather: int = 9,
        smoothing: float = 0.0,
    ) -> None:
        super().__init__(inference_size=inference_size, feather=feather, smoothing=smoothing)
        self.high_quality = bool(high_quality)
        self._tasks_segmenter: Any = None
        self._legacy_segmenter: Any = None
        self._mp: Any = None
        self._rgb: np.ndarray | None = None

        try:
            import mediapipe as mp  # noqa: PLC0415 - deliberately lazy
        except Exception as exc:  # noqa: BLE001 - mediapipe can fail loudly on import
            raise ImportError(f"mediapipe is not usable: {exc}") from exc
        self._mp = mp

        path = pathlib.Path(model_path).expanduser() if model_path is not None else find_mediapipe_model()
        errors: list[str] = []
        if path is not None and path.is_file():
            try:
                self._tasks_segmenter = self._build_tasks(mp, path)
                self.name = "mediapipe-tasks"
                logger.info("MediaPipe ImageSegmenter ready (model=%s)", path)
                return
            except Exception as exc:  # noqa: BLE001 - fall through to the legacy graph
                errors.append(f"tasks API: {exc}")
                logger.debug("MediaPipe tasks API unavailable", exc_info=True)
        else:
            errors.append(
                f"tasks API: no .tflite model found (set {ENV_MEDIAPIPE_MODEL} or put one in {cache_dir()})"
            )

        try:
            self._legacy_segmenter = self._build_legacy(mp)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"solutions API: {exc}")
            logger.debug("MediaPipe solutions API unavailable", exc_info=True)
            raise ImportError("; ".join(errors)) from exc
        variant = "general" if self.high_quality else "landscape"
        self.name = f"mediapipe-selfie ({variant})"
        logger.info("MediaPipe selfie_segmentation ready (model_selection=%s)", variant)

    # -- construction helpers ---------------------------------------------- #
    def _build_tasks(self, mp: Any, model: pathlib.Path) -> Any:
        """Instantiate the modern ``vision.ImageSegmenter`` in IMAGE mode."""
        from mediapipe.tasks import python as mp_python  # noqa: PLC0415
        from mediapipe.tasks.python import vision  # noqa: PLC0415

        base_options = mp_python.BaseOptions(model_asset_path=str(model))
        options = vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        return vision.ImageSegmenter.create_from_options(options)

    def _build_legacy(self, mp: Any) -> Any:
        """Instantiate the legacy ``solutions.selfie_segmentation`` graph."""
        solutions = getattr(mp, "solutions", None)
        selfie = getattr(solutions, "selfie_segmentation", None) if solutions is not None else None
        if selfie is None:  # mediapipe built without the legacy solutions
            raise ImportError("mediapipe.solutions.selfie_segmentation is not available")
        model_selection = 0 if self.high_quality else 1
        return selfie.SelfieSegmentation(model_selection=model_selection)

    # -- hot path ---------------------------------------------------------- #
    def _infer(self, small_bgr: np.ndarray) -> np.ndarray:
        rgb = self._to_rgb(small_bgr)
        if self._tasks_segmenter is not None:
            return self._infer_tasks(rgb)
        return self._infer_legacy(rgb)

    def _to_rgb(self, small_bgr: np.ndarray) -> np.ndarray:
        """BGR -> contiguous uint8 RGB in a reusable buffer (mediapipe wants RGB)."""
        height, width = small_bgr.shape[:2]
        buf = self._rgb
        if buf is None or buf.shape != (height, width, 3):
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._rgb = buf
        cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB, dst=buf)
        return buf

    @staticmethod
    def _view(mask: Any) -> np.ndarray:
        """Read a mediapipe ``Image``/``MaskT`` as a numpy array (zero-copy view)."""
        view = mask.numpy_view() if hasattr(mask, "numpy_view") else mask
        return np.asarray(view, dtype=np.float32)

    def _infer_tasks(self, rgb: np.ndarray) -> np.ndarray:
        mp = self._mp
        # mp.Image does not copy, and the task may keep the view alive for the
        # duration of the call, so the buffer must stay untouched until we are
        # done reading the result — which we are, because numpy_view() is copied
        # out by the post-processor's clip() before the next frame overwrites it.
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._tasks_segmenter.segment(image)
        masks = getattr(result, "confidence_masks", None) or []
        if not masks:
            category = getattr(result, "category_mask", None)
            if category is None:
                raise RuntimeError("mediapipe ImageSegmenter returned no mask")
            # Category mask: 0 is background for every selfie/multiclass model.
            data = self._view(category)
            return (data != 0).astype(np.float32)
        if len(masks) == 1:
            return self._view(masks[0])
        # Two or more confidence masks: index 0 is background for the selfie and
        # multiclass selfie models alike, so "person" is its complement. This is
        # correct for the 6-class model too, where 1..5 are all body parts.
        background = self._view(masks[0])
        return np.subtract(1.0, background, dtype=np.float32)

    def _infer_legacy(self, rgb: np.ndarray) -> np.ndarray:
        result = self._legacy_segmenter.process(rgb)
        mask = getattr(result, "segmentation_mask", None)
        if mask is None:
            raise RuntimeError("mediapipe selfie_segmentation returned no mask")
        return np.asarray(mask, dtype=np.float32)

    def _release(self) -> None:
        # Clear the fields first and guard each close separately: _BaseSegmenter
        # swallows whatever escapes here, so an exception from the first
        # handle's close() would otherwise silently strand the second one's
        # native graph with nothing but a debug log to show for it.
        handles = (self._tasks_segmenter, self._legacy_segmenter)
        self._tasks_segmenter = None
        self._legacy_segmenter = None
        for handle in handles:
            if handle is None or not hasattr(handle, "close"):
                continue
            try:
                handle.close()
            except Exception:  # noqa: BLE001 - one bad handle must not strand the other
                logger.debug("%s: closing %r failed", self.name, type(handle).__name__,
                             exc_info=True)


# --------------------------------------------------------------------------- #
# onnx backend
# --------------------------------------------------------------------------- #
class OnnxSegmenter(_BaseSegmenter):
    """ONNX Runtime backend for any single-input selfie/portrait matting model.

    The point of this backend is that it makes no assumptions it can avoid: the
    input layout (NCHW vs NHWC) and the network's native resolution are read
    off the session signature, and the output is interpreted from its own shape
    and value range:

    * 1 channel, values inside ``[0, 1]`` -> already a probability, use as is;
    * 1 channel, values outside ``[0, 1]`` -> raw logits, apply a sigmoid;
    * 2+ channels -> class scores, softmax and take ``1 - P(background)``,
      treating channel 0 as background (the near-universal convention).

    Inputs are normalised to ``[0, 1]`` RGB, which is what the common selfie
    models (MODNet, RVM, U2Net-portrait, the MediaPipe ONNX exports) expect.

    Raises
    ------
    ImportError
        If ``onnxruntime`` is missing or no ``.onnx`` model is present.
    """

    name = "onnx"

    def __init__(
        self,
        *,
        inference_size: tuple[int, int] = _DEFAULT_INFERENCE_SIZE,
        high_quality: bool = False,
        model_path: str | os.PathLike[str] | None = None,
        feather: int = 9,
        smoothing: float = 0.0,
    ) -> None:
        super().__init__(inference_size=inference_size, feather=feather, smoothing=smoothing)
        self.high_quality = bool(high_quality)
        self._session: Any = None
        self._rgb: np.ndarray | None = None
        self._tensor: np.ndarray | None = None

        path = pathlib.Path(model_path).expanduser() if model_path is not None else find_onnx_model()
        if path is None or not path.is_file():
            raise ImportError(
                f"no .onnx segmentation model found (set {ENV_ONNX_MODEL} or put one in {cache_dir()})"
            )
        try:
            import onnxruntime as ort  # noqa: PLC0415 - deliberately lazy
        except Exception as exc:  # noqa: BLE001
            raise ImportError(f"onnxruntime is not usable: {exc}") from exc

        available = list(ort.get_available_providers())
        preferred = [
            p
            for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
            if p in available
        ] or available
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = ort.InferenceSession(str(path), sess_options=options, providers=preferred)
        except Exception as exc:  # noqa: BLE001 - a bad/corrupt model must fall back
            raise ImportError(f"could not load ONNX model {path}: {exc}") from exc

        spec = self._session.get_inputs()[0]
        self._input_name: str = spec.name
        self._output_names: list[str] = [o.name for o in self._session.get_outputs()]
        self._layout, net_size = self._read_layout(list(spec.shape))
        if net_size is not None:
            # The model has fixed spatial dims: inference *must* run at them, so
            # override the requested inference size rather than fail at run time.
            if net_size != self.inference_size:
                logger.info(
                    "ONNX model has fixed input %dx%d; overriding inference size %dx%d",
                    net_size[0],
                    net_size[1],
                    self.inference_size[0],
                    self.inference_size[1],
                )
            self.inference_size = net_size
        self.model_path = path
        self.name = f"onnx ({path.name})"
        logger.info(
            "ONNX segmenter ready (model=%s, layout=%s, input=%dx%d, provider=%s)",
            path.name,
            self._layout,
            self.inference_size[0],
            self.inference_size[1],
            (self._session.get_providers() or ["?"])[0],
        )

    # -- signature sniffing ------------------------------------------------- #
    @staticmethod
    def _read_layout(shape: list[Any]) -> tuple[str, tuple[int, int] | None]:
        """Infer ``"NCHW"``/``"NHWC"`` and any fixed ``(width, height)``.

        Symbolic dimensions come back as strings or ``None``; only integers are
        trusted.  A 3-element channel dim disambiguates the layout; when both
        candidates are ambiguous we assume NCHW, the ONNX default.
        """

        def dim(index: int) -> int | None:
            if index >= len(shape):
                return None
            value = shape[index]
            return int(value) if isinstance(value, int) and value > 0 else None

        if len(shape) != 4:
            return "NCHW", None
        c_first, c_last = dim(1), dim(3)
        if c_first in (1, 3, 4) and c_last not in (1, 3, 4):
            layout = "NCHW"
        elif c_last in (1, 3, 4) and c_first not in (1, 3, 4):
            layout = "NHWC"
        elif c_first in (1, 3, 4):
            layout = "NCHW"
        else:
            layout = "NHWC" if c_last in (1, 3, 4) else "NCHW"
        h, w = (dim(2), dim(3)) if layout == "NCHW" else (dim(1), dim(2))
        size = (w, h) if (w is not None and h is not None) else None
        return layout, size

    # -- hot path ----------------------------------------------------------- #
    def _infer(self, small_bgr: np.ndarray) -> np.ndarray:
        tensor = self._preprocess(small_bgr)
        outputs = self._session.run(self._output_names, {self._input_name: tensor})
        if not outputs:
            raise RuntimeError("ONNX session returned no outputs")
        return self._postprocess(np.asarray(outputs[0]))

    def _preprocess(self, small_bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 -> normalised float32 tensor in the model's layout."""
        height, width = small_bgr.shape[:2]
        rgb = self._rgb
        if rgb is None or rgb.shape != (height, width, 3):
            rgb = np.empty((height, width, 3), dtype=np.uint8)
            self._rgb = rgb
        cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB, dst=rgb)

        shape = (1, 3, height, width) if self._layout == "NCHW" else (1, height, width, 3)
        tensor = self._tensor
        if tensor is None or tensor.shape != shape:
            tensor = np.empty(shape, dtype=np.float32)
            self._tensor = tensor
        if self._layout == "NCHW":
            # (H, W, C) -> (C, H, W) without a temporary: the transposed view is
            # written straight into the preallocated NCHW buffer.
            np.multiply(rgb.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=tensor[0])
        else:
            np.multiply(rgb, np.float32(1.0 / 255.0), out=tensor[0])
        return tensor

    @staticmethod
    def _postprocess(raw: np.ndarray) -> np.ndarray:
        """Squeeze / soft-max / sigmoid an arbitrary output down to one HxW mask."""
        out = np.asarray(raw, dtype=np.float32)
        while out.ndim > 3 and out.shape[0] == 1:
            out = out[0]
        if out.ndim == 4:  # still batched with N > 1: take the first item
            out = out[0]
        if out.ndim == 3:
            if out.shape[0] <= 4 and out.shape[0] < out.shape[2]:
                channels = out  # CHW
            elif out.shape[2] <= 4:
                channels = out.transpose(2, 0, 1)  # HWC -> CHW
            else:
                channels = out
            if channels.shape[0] == 1:
                out = channels[0]
            else:
                # Class scores: softmax over channels, person = 1 - P(background).
                shifted = channels - channels.max(axis=0, keepdims=True)
                np.exp(shifted, out=shifted)
                total = shifted.sum(axis=0)
                np.maximum(total, np.float32(1e-9), out=total)
                out = np.subtract(1.0, shifted[0] / total, dtype=np.float32)
                return out
        if out.ndim != 2:
            raise RuntimeError(f"unsupported ONNX mask output shape {raw.shape!r}")
        lo = float(out.min())
        hi = float(out.max())
        if lo < -0.001 or hi > 1.001:
            # Logits (or a 0-255 mask): a sigmoid handles the former, and for the
            # latter it saturates to a sane binary mask rather than garbage.
            if hi > 1.001 and lo >= -0.001 and hi <= 255.001 and hi > 2.0:
                return out * np.float32(1.0 / 255.0)
            out = np.negative(out)
            np.exp(out, out=out)
            np.add(out, 1.0, out=out)
            np.reciprocal(out, out=out)
        return out

    def _release(self) -> None:
        self._session = None


# --------------------------------------------------------------------------- #
# discovery + factory
# --------------------------------------------------------------------------- #
def _mediapipe_bundles_legacy_solutions() -> bool:
    """Is the legacy ``solutions.selfie_segmentation`` graph present on disk?

    Answered by looking at the installed package's files rather than importing
    :mod:`mediapipe`, so :func:`available_backends` stays a cheap probe.  The
    legacy graph ships its own ``.tflite`` inside the wheel, so when it is there
    the backend needs no user-supplied model.  MediaPipe 1.0 removed it, which
    is why this cannot be assumed.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    try:
        spec = importlib.util.find_spec("mediapipe")
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False
    locations = getattr(spec, "submodule_search_locations", None) if spec else None
    if not locations:
        return False
    for location in locations:
        root = pathlib.Path(location)
        if (root / "python" / "solutions" / "selfie_segmentation.py").is_file():
            return True
        if (root / "solutions" / "selfie_segmentation.py").is_file():
            return True
    return False


def _mediapipe_has_a_model() -> bool:
    """Can :class:`MediaPipeSegmenter` reach a model without downloading one?

    Either a ``.tflite`` is already on disk for the tasks API, or the wheel
    still bundles the legacy selfie graph.  Without one of the two the backend
    raises :class:`ImportError` on construction, so listing it in ``--check``
    would be a lie.
    """
    return find_mediapipe_model() is not None or _mediapipe_bundles_legacy_solutions()


def available_backends() -> list[str]:
    """Return the backend ids that look usable *right now*, in ``auto`` order.

    This is a cheap probe for ``--check``: it asks :mod:`importlib` whether the
    module exists and looks on disk for a model, without importing
    ``mediapipe`` or ``onnxruntime`` (both of which cost hundreds of
    milliseconds and load native libraries).  A backend is listed only when it
    has some model to run -- a ``.tflite``/``.onnx`` in ``cache_dir()`` or, for
    mediapipe, the legacy selfie graph bundled inside older wheels -- because a
    ``--check`` that advertises a backend the pipeline then falls back out of is
    worse than no ``--check`` at all.  It stays advisory in the other direction:
    a listed backend can still fail to construct.  ``"none"`` is always present
    because :class:`NullSegmenter` has no dependencies at all.
    """
    import importlib.util  # noqa: PLC0415 - stdlib, but only needed here

    found: list[str] = []

    def has_module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):  # broken/namespace package
            return False

    if has_module("mediapipe") and _mediapipe_has_a_model():
        found.append("mediapipe")
    if has_module("onnxruntime") and find_onnx_model() is not None:
        found.append("onnx")
    found.append("none")
    return found


def create_segmenter(
    name: str = "auto",
    *,
    inference_size: tuple[int, int] = _DEFAULT_INFERENCE_SIZE,
    high_quality: bool = False,
) -> Segmenter:
    """Build a segmenter, never raising.

    ``"auto"`` walks ``mediapipe -> onnx -> none``.  An explicit backend is
    tried first and, if it cannot be built (missing module, missing model,
    unloadable model), the same chain continues from there with a warning —
    a user who asked for ``--backend onnx`` on a machine without a model gets a
    working blur plus a clear log line, not a stack trace.  The last link,
    :class:`NullSegmenter`, has no dependencies and cannot fail.

    Parameters
    ----------
    name:
        ``auto`` | ``mediapipe`` | ``onnx`` | ``none``.  Unknown values are
        treated as ``auto`` with a warning.
    inference_size:
        ``(width, height)`` the network runs at; clamped to a sane range and
        possibly overridden by a model with fixed input dimensions.
    high_quality:
        Prefer accuracy over speed where a backend offers the choice.
    """
    requested = str(name or "auto").strip().lower()
    if requested not in {"auto", *BACKENDS}:
        logger.warning("Unknown segmentation backend %r; falling back to 'auto'", name)
        requested = "auto"

    try:
        size = _normalize_inference_size(inference_size)
    except ValueError:
        logger.warning("Invalid inference_size %r; using %r", inference_size, _DEFAULT_INFERENCE_SIZE)
        size = _DEFAULT_INFERENCE_SIZE

    if requested == "auto":
        chain = list(BACKENDS)
    else:
        # Try the request, then everything after it in the standard order, so a
        # failed 'mediapipe' still gets a shot at 'onnx' before giving up.
        start = BACKENDS.index(requested)
        chain = list(BACKENDS[start:])

    builders = {
        "mediapipe": lambda: MediaPipeSegmenter(inference_size=size, high_quality=high_quality),
        "onnx": lambda: OnnxSegmenter(inference_size=size, high_quality=high_quality),
        "none": lambda: NullSegmenter(inference_size=size),
    }

    for backend in chain:
        try:
            segmenter = builders[backend]()
        except ImportError as exc:
            logger.warning("Segmentation backend %r unavailable (%s); trying the next one", backend, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - a backend must never kill the app
            logger.warning(
                "Segmentation backend %r failed to initialise (%s); trying the next one",
                backend,
                exc,
            )
            logger.debug("Backend %r traceback", backend, exc_info=True)
            continue
        logger.info("Segmentation backend: %s (requested %r)", segmenter.name, requested)
        return segmenter

    # Unreachable in practice: NullSegmenter's constructor cannot fail. Kept so
    # the function honours its "never raises" contract even if that changes.
    logger.error("All segmentation backends failed; using the null segmenter")
    return NullSegmenter(inference_size=size)
