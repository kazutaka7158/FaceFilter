"""Package exports are loaded lazily so the real-time filter (main.py) does
not pull in training-only dependencies such as tensorboard and pandas."""
import importlib

_EXPORTS = {
    "Trainer": ".trainer",
    "Visualizer": ".visualizer",
    "detect_faces": ".detection",
    "get_device": ".device",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
