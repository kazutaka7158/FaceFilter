from .landmark import (build_landmark_model, load_checkpoint,
                       load_landmark_checkpoint)
from .resnet import resnet18, resnet34, resnet50


def __getattr__(name):
    # Imported lazily: ultralytics is slow to import and only the live filter
    # needs it.
    if name in ("load_yolo", "yolov8_medium"):
        from . import yolo
        return getattr(yolo, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "build_landmark_model",
    "load_checkpoint",
    "load_landmark_checkpoint",
    "load_yolo",
    "resnet18",
    "resnet34",
    "resnet50",
    "yolov8_medium",
]
