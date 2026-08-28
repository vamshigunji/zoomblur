"""ZoomBlur: a virtual camera that blurs your webcam's background.

This package intentionally keeps its top-level import extremely cheap: nothing
heavier than the standard library is imported when you ``import zoomblur``.
The public names listed in :data:`__all__` are resolved lazily through the
PEP 562 module ``__getattr__`` hook, so ``cv2``, ``numpy``, ``mediapipe``,
``onnxruntime`` and ``pyvirtualcam`` are only pulled in when a symbol that
actually needs them is first touched.

Example
-------
>>> import zoomblur                      # no cv2 import happens here
>>> zoomblur.__version__
'0.1.0'
>>> settings = zoomblur.load_settings()  # imports zoomblur.config on demand
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Settings",
    "load_settings",
    "save_settings",
    "CameraSource",
    "list_cameras",
    "create_segmenter",
    "process_frame",
    "VirtualCameraSink",
    "Pipeline",
]

# Public name -> submodule that defines it. Kept as plain data so that the
# lazy loader below never has to import anything to decide where to look.
_EXPORTS: dict[str, str] = {
    "Settings": "zoomblur.config",
    "load_settings": "zoomblur.config",
    "save_settings": "zoomblur.config",
    "CameraSource": "zoomblur.capture",
    "list_cameras": "zoomblur.capture",
    "create_segmenter": "zoomblur.segmentation",
    "process_frame": "zoomblur.effects",
    "VirtualCameraSink": "zoomblur.vcam",
    "Pipeline": "zoomblur.pipeline",
}

if TYPE_CHECKING:  # pragma: no cover - type-checker only, never executed
    from zoomblur.capture import CameraSource, list_cameras
    from zoomblur.config import Settings, load_settings, save_settings
    from zoomblur.effects import process_frame
    from zoomblur.pipeline import Pipeline
    from zoomblur.segmentation import create_segmenter
    from zoomblur.vcam import VirtualCameraSink


def __getattr__(name: str) -> Any:
    """Resolve a public export on first access (PEP 562)."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache so subsequent lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    """Expose the lazy exports to ``dir()`` and tab completion."""
    return sorted(set(globals()) | set(__all__))
