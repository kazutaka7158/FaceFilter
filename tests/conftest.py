from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def repo_cwd(monkeypatch):
    # Filter assets are referenced by repo-relative paths.
    monkeypatch.chdir(ROOT)


class FakeDetector:
    """Mimics ultralytics YOLO.predict for a fixed list of xyxy boxes."""

    def __init__(self, boxes, scores):
        self.boxes = torch.tensor(boxes, dtype=torch.float32)
        self.scores = torch.tensor(scores, dtype=torch.float32)

    def predict(self, imgs, conf=0.0, stream=False, verbose=False):
        results = []
        for img in imgs:
            w, h = img.size
            boxes = SimpleNamespace(
                xyxy=self.boxes,
                xyxyn=self.boxes / torch.tensor([w, h, w, h]),
                conf=self.scores,
                cls=torch.zeros(len(self.scores)))
            results.append(SimpleNamespace(boxes=boxes))
        return results


class FixedLandmarkModel(torch.nn.Module):
    """Returns the same box-relative landmarks for every input."""

    def __init__(self, landmarks):
        super().__init__()
        self.register_buffer("landmarks",
                             torch.tensor(landmarks, dtype=torch.float32))
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.landmarks.reshape(1, -1).repeat(x.shape[0], 1)


def write_300w_xml(path, entries):
    """entries: list of (file, (left, top, w, h), points[68, 2])."""
    lines = ["<dataset><images>"]
    for file, (left, top, w, h), points in entries:
        lines.append(f"<image file='{file}'>")
        lines.append(f"<box top='{top}' left='{left}' width='{w}' "
                     f"height='{h}'>")
        for i, (x, y) in enumerate(points):
            lines.append(f"<part name='{i:02d}' x='{x}' y='{y}'/>")
        lines.append("</box></image>")
    lines.append("</images></dataset>")
    Path(path).write_text("\n".join(lines))


def anime_face_landmarks():
    """68 template landmarks from a filter annotation, normalized to their
    bounding box: a plausible face shape for the fake landmark model."""
    from utils.filters.Filter import Filter
    pts = Filter._load_landmarks_(None,
                                  "utils/filters/annotations/"
                                  "anime_annotations.csv")
    pts = np.array([pts[str(i)] for i in range(68)], np.float32)
    lo, hi = pts.min(0), pts.max(0)
    return (pts - lo) / (hi - lo) * 0.8 - 0.4  # inside the box
