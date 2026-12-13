from typing import Literal

from ultralytics import YOLO

from utils.device import get_device


def load_yolo(weights_path: str, device: Literal["cpu", "cuda"] = "cuda"):
    model = YOLO(weights_path)
    model.to(get_device(device))
    return model


def yolov8_medium(device: Literal["cpu", "cuda"] = "cuda",
                  weights_path: str = "utils/models/yolov8m_200e.pt"):
    return load_yolo(weights_path, device)
