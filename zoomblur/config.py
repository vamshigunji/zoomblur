"""Persistent user settings for ZoomBlur.

Defines the :class:`Settings` dataclass that every other module consumes, plus
JSON load/save helpers.  The module deliberately depends on nothing beyond the
standard library so that it can be imported in the most hostile environment
(no camera, no OpenCV, no model) without side effects.

Design contract
---------------
* :func:`load_settings` never raises.  A missing, unreadable, truncated or
  otherwise corrupt config file yields defaults.  Unknown keys are ignored and
  every value is clamped into a legal range.
* :func:`save_settings` writes atomically (temp file in the destination
  directory followed by :func:`os.replace`) so an interrupted write can never
  leave a half-written config behind.
* ``Settings`` round-trips losslessly through JSON.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import pathlib
import tempfile
from dataclasses import dataclass, fields
from typing import Any, Final

logger = logging.getLogger(__name__)

__all__ = [
    "Settings",
    "config_path",
    "load_settings",
    "save_settings",
    "SEGMENTATION_BACKENDS",
]

#: Legal values for :attr:`Settings.segmentation_backend`.
SEGMENTATION_BACKENDS: Final[tuple[str, ...]] = ("auto", "mediapipe", "onnx", "none")

_MIN_DIMENSION: Final[int] = 160
_MAX_DIMENSION: Final[int] = 3840
_MIN_FPS: Final[int] = 1
_MAX_FPS: Final[int] = 60
_MIN_INFERENCE: Final[int] = 64
_MAX_INFERENCE: Final[int] = 640
_MIN_FEATHER: Final[int] = 1
_MAX_FEATHER: Final[int] = 31
_MAX_SMOOTHING: Final[float] = 0.95
_MIN_HANDS: Final[int] = 1
_MAX_HANDS: Final[int] = 4

_APP_DIR_NAME: Final[str] = "zoomblur"
_CONFIG_FILE_NAME: Final[str] = "config.json"


def _clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    """Coerce ``value`` to an int inside ``[lo, hi]``, falling back to ``default``."""
    try:
        # bool is an int subclass; treat it as a number anyway (True -> 1).
        number = int(value)
    except (TypeError, ValueError):
        return default
    return lo if number < lo else hi if number > hi else number


def _clamp_float(value: Any, lo: float, hi: float, default: float) -> float:
    """Coerce ``value`` to a float inside ``[lo, hi]``, falling back to ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return lo if number < lo else hi if number > hi else number


def _to_bool(value: Any, default: bool) -> bool:
    """Coerce loosely-typed JSON values into a bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _even(value: int, lo: int, hi: int) -> int:
    """Round ``value`` down to the nearest even number, staying inside the range."""
    even = value - (value % 2)
    if even < lo:
        even = lo + (lo % 2)
    if even > hi:
        even = hi - (hi % 2)
    return even


def _odd(value: int, lo: int, hi: int) -> int:
    """Round ``value`` up to the nearest odd number, staying inside the range."""
    odd = value if value % 2 == 1 else value + 1
    if odd > hi:
        odd = hi if hi % 2 == 1 else hi - 1
    if odd < lo:
        odd = lo if lo % 2 == 1 else lo + 1
    return odd


@dataclass
class Settings:
    """Everything the user can tune, in one serialisable bag of values."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    blur_strength: int = 50
    blur_enabled: bool = True
    segmentation_backend: str = "auto"
    inference_width: int = 256
    inference_height: int = 144
    mask_feather: int = 9
    mask_smoothing: float = 0.6
    high_quality: bool = False
    show_preview: bool = True
    mirror_preview: bool = True

    # -- fingertip tracking (preview-only; see docs/superpowers/specs) ------
    hand_tracking: bool = False
    max_hands: int = 2
    hand_confidence: float = 0.5

    # -- face mask overlay (see docs/superpowers/sdd) --------------------
    face_mask: bool = False
    face_mask_path: str = ""
    face_mask_scale: float = 1.0
    portal_scene: str = ""
    #: Draw the landmarks the pose was solved from, so mask alignment can be
    #: checked by eye against the same anchors the placement uses.
    face_mask_debug: bool = False
    #: Warp the mask onto the tracked face mesh instead of a flat plane.  Much
    #: better fit, several times the cost -- see ``draw_face_mask_3d``.
    face_mask_3d: bool = False
    #: Send the portal/mask/fingertips to the virtual camera too, not just the
    #: preview.  Off by default: what a meeting sees is not a thing to change
    #: by accident.
    augment_output: bool = False

    # -- validation -----------------------------------------------------
    def clamped(self) -> "Settings":
        """Return a copy with every field coerced into a legal range."""
        defaults = _defaults()
        backend = self.segmentation_backend
        if not isinstance(backend, str) or backend.strip().lower() not in SEGMENTATION_BACKENDS:
            backend = defaults["segmentation_backend"]
        else:
            backend = backend.strip().lower()

        width = _even(
            _clamp_int(self.width, _MIN_DIMENSION, _MAX_DIMENSION, defaults["width"]),
            _MIN_DIMENSION,
            _MAX_DIMENSION,
        )
        height = _even(
            _clamp_int(self.height, _MIN_DIMENSION, _MAX_DIMENSION, defaults["height"]),
            _MIN_DIMENSION,
            _MAX_DIMENSION,
        )
        feather = _odd(
            _clamp_int(self.mask_feather, _MIN_FEATHER, _MAX_FEATHER, defaults["mask_feather"]),
            _MIN_FEATHER,
            _MAX_FEATHER,
        )
        return Settings(
            camera_index=_clamp_int(self.camera_index, 0, 1_000_000, defaults["camera_index"]),
            width=width,
            height=height,
            fps=_clamp_int(self.fps, _MIN_FPS, _MAX_FPS, defaults["fps"]),
            blur_strength=_clamp_int(self.blur_strength, 0, 100, defaults["blur_strength"]),
            blur_enabled=_to_bool(self.blur_enabled, defaults["blur_enabled"]),
            segmentation_backend=backend,
            inference_width=_clamp_int(
                self.inference_width, _MIN_INFERENCE, _MAX_INFERENCE, defaults["inference_width"]
            ),
            inference_height=_clamp_int(
                self.inference_height, _MIN_INFERENCE, _MAX_INFERENCE, defaults["inference_height"]
            ),
            mask_feather=feather,
            mask_smoothing=_clamp_float(
                self.mask_smoothing, 0.0, _MAX_SMOOTHING, defaults["mask_smoothing"]
            ),
            high_quality=_to_bool(self.high_quality, defaults["high_quality"]),
            show_preview=_to_bool(self.show_preview, defaults["show_preview"]),
            mirror_preview=_to_bool(self.mirror_preview, defaults["mirror_preview"]),
            hand_tracking=_to_bool(self.hand_tracking, defaults["hand_tracking"]),
            max_hands=_clamp_int(self.max_hands, _MIN_HANDS, _MAX_HANDS, defaults["max_hands"]),
            hand_confidence=_clamp_float(
                self.hand_confidence, 0.0, 1.0, defaults["hand_confidence"]
            ),
            face_mask=_to_bool(self.face_mask, defaults["face_mask"]),
            face_mask_path=str(self.face_mask_path),
            portal_scene=str(self.portal_scene),
            face_mask_debug=_to_bool(self.face_mask_debug, defaults["face_mask_debug"]),
            face_mask_3d=_to_bool(self.face_mask_3d, defaults["face_mask_3d"]),
            augment_output=_to_bool(self.augment_output, defaults["augment_output"]),
            face_mask_scale=_clamp_float(
                self.face_mask_scale, 0.2, 6.0, defaults["face_mask_scale"]
            ),
        )

    # -- serialisation --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-compatible mapping of this settings object."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "Settings":
        """Build clamped settings from an arbitrary mapping, ignoring junk keys."""
        if not isinstance(data, dict):
            logger.debug("Settings.from_dict got %s, using defaults", type(data).__name__)
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            logger.debug("Ignoring unknown config keys: %s", ", ".join(sorted(unknown)))
        kwargs = {key: value for key, value in data.items() if key in known}
        try:
            raw = cls(**kwargs)
        except TypeError:  # pragma: no cover - defensive, keys are filtered above
            return cls()
        return raw.clamped()

    # -- convenience ----------------------------------------------------
    @property
    def frame_size(self) -> tuple[int, int]:
        """Requested capture size as ``(width, height)``."""
        return (self.width, self.height)

    @property
    def inference_size(self) -> tuple[int, int]:
        """Segmentation input size as ``(width, height)``."""
        return (self.inference_width, self.inference_height)

    def replace(self, **kwargs: Any) -> "Settings":
        """Return a clamped copy with ``kwargs`` applied."""
        known = {f.name for f in fields(Settings)}
        bad = set(kwargs) - known
        if bad:
            raise TypeError(f"unknown setting(s): {', '.join(sorted(bad))}")
        return dataclasses.replace(self, **kwargs).clamped()


def _defaults() -> dict[str, Any]:
    """Field-name -> default-value mapping taken from the dataclass itself."""
    return {f.name: f.default for f in fields(Settings)}


def config_path() -> pathlib.Path:
    """Return the path of the user's config file.

    Honours ``XDG_CONFIG_HOME`` when it is set to an absolute path, otherwise
    falls back to ``~/.config``.
    """
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = pathlib.Path(xdg) if xdg else pathlib.Path.home() / ".config"
    return base.expanduser() / _APP_DIR_NAME / _CONFIG_FILE_NAME


def load_settings(path: pathlib.Path | None = None) -> Settings:
    """Load settings from ``path`` (default: :func:`config_path`).

    Never raises: any failure to read or parse the file results in defaults.
    """
    target = pathlib.Path(path) if path is not None else config_path()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.debug("No config at %s; using defaults", target)
        return Settings()
    except OSError as exc:
        logger.warning("Could not read config %s (%s); using defaults", target, exc)
        return Settings()

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Config %s is not valid JSON (%s); using defaults", target, exc)
        return Settings()

    return Settings.from_dict(data)


def save_settings(s: Settings, path: pathlib.Path | None = None) -> None:
    """Atomically persist ``s`` to ``path`` (default: :func:`config_path`).

    Parent directories are created as needed.  The write goes to a temporary
    file in the same directory and is then :func:`os.replace`-d into position,
    so readers only ever observe a complete file.
    """
    target = pathlib.Path(path) if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(s.clamped().to_dict(), indent=2, sort_keys=True) + "\n"

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(target.parent),
        prefix=target.name + ".",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = pathlib.Path(handle.name)
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.debug("Saved settings to %s", target)
