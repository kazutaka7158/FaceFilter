"""Data pipeline for the iBUG 300-W landmark dataset (dlib XML format).

Landmark labels are expressed relative to the face box and centred on zero:

    label = (point - box_origin) / box_size - 0.5

so a value in [-0.5, 0.5] lies inside the box. ``Filter._get_landmarks_`` and
``Visualizer`` apply the inverse: ``(label + 0.5) * box_size + box_origin``.
"""
import os
import zipfile
import xml.etree.ElementTree as ET

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

NUM_LANDMARKS = 68


class GetData():
    """Extract the downloaded dataset archive."""

    def __init__(self, raw_data_path: str, extract_path: str):
        self.raw_data_path = raw_data_path
        self.extract_path = extract_path

    def extract_zip_data(self):
        if not os.path.isfile(self.raw_data_path):
            raise FileNotFoundError(
                f"Dataset archive not found: {self.raw_data_path}. "
                "Download it (see README) and place it there.")
        with zipfile.ZipFile(self.raw_data_path) as archive:
            archive.extractall(self.extract_path)


class LoadData():
    """Parse a dlib-style 300-W XML file into a DataFrame.

    One row per face box, with columns ``image`` (path relative to the
    dataset folder), ``box_top``, ``box_left``, ``box_width``,
    ``box_height``, ``pointX`` and ``pointY`` (lists of 68 floats each).
    """

    def __init__(self, xml_path: str):
        self.xml_path = xml_path

    def load(self) -> pd.DataFrame:
        root = ET.parse(self.xml_path).getroot()
        rows = []
        for image in root.iter("image"):
            for box in image.iter("box"):
                parts = sorted(box.iter("part"),
                               key=lambda p: int(p.get("name")))
                if len(parts) != NUM_LANDMARKS:
                    continue
                rows.append({
                    "image": image.get("file"),
                    "box_top": int(box.get("top")),
                    "box_left": int(box.get("left")),
                    "box_width": int(box.get("width")),
                    "box_height": int(box.get("height")),
                    "pointX": [float(p.get("x")) for p in parts],
                    "pointY": [float(p.get("y")) for p in parts],
                })
        return pd.DataFrame(rows)


def normalize_landmarks(points: np.ndarray, left: float, top: float,
                        width: float, height: float) -> np.ndarray:
    """Map absolute (N, 2) image coordinates to box-relative labels."""
    points = np.asarray(points, dtype=np.float32)
    origin = np.array([left, top], dtype=np.float32)
    size = np.array([width, height], dtype=np.float32)
    return (points - origin) / size - 0.5


class LandmarkDataset(Dataset):
    """Face crops, box-relative landmark labels and box sizes.

    Each item is ``(image, label, box_size)``: a (3, S, S) tensor, a (68, 2)
    label and the box's (width, height) in pixels. ``box_size`` turns label
    errors back into pixels (see ``facefilter.metrics``).

    Images are RGB. When ``train`` is True, photometric augmentation is
    applied; it does not move pixels, so the labels stay valid.
    """

    def __init__(self, data: pd.DataFrame, data_path: str, input_size: int,
                 train: bool = True):
        self.data = data.reset_index(drop=True)
        self.data_path = data_path
        augment = [
            A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15),
            A.RandomBrightnessContrast(),
            A.Blur(),
        ] if train else []
        self.transform = A.Compose([
            *augment,
            A.Resize(input_size, input_size),
            A.Normalize(),
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.loc[idx]
        left, top = row["box_left"], row["box_top"]
        width, height = row["box_width"], row["box_height"]

        with Image.open(os.path.join(self.data_path, row["image"])) as img:
            # PIL pads out-of-bounds regions with black, so boxes that
            # extend past the image edge keep their size.
            crop = img.convert("RGB").crop(
                (left, top, left + width, top + height))
            crop = np.array(crop)

        image = self.transform(image=crop)["image"]
        points = np.stack([row["pointX"], row["pointY"]], axis=1)
        label = normalize_landmarks(points, left, top, width, height)
        box_size = torch.tensor([width, height], dtype=torch.float32)
        return image, torch.from_numpy(label), box_size
