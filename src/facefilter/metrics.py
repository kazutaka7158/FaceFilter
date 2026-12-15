"""Landmark accuracy metrics for the iBUG 68-point layout (300-W).

Functions take landmarks shaped (B, 68, 2), or anything that reshapes to it,
such as (B, 136) model outputs or a single (68, 2) face. Training labels are
box-relative (see ``facefilter.data``), so x is in box widths and y in box
heights. Pass ``box_size`` (B, 2) = (width, height) in pixels to measure
distances in image pixels instead, where x and y share one unit.

The NME (normalized mean error) of one face is its mean point-to-point error
divided by a reference length on the same face:

- inter-ocular: distance between the outer eye corners (points 36 and 45),
  the usual 300-W convention;
- inter-pupil: distance between the eye centres (means of points 36-41 and
  42-47). It is shorter, so the same error gives a larger NME.

Failure rate @t is the fraction of faces with NME > t. AUC @t is the area
under the cumulative error distribution (CED) curve from 0 to t, divided by
t: 1.0 means every face is perfect, 0.0 means every face failed.
"""
from collections.abc import Iterable, Sequence

import numpy as np
import torch

NUM_LANDMARKS = 68
REGIONS = {
    "jaw": tuple(range(17)),
    "eyebrows": tuple(range(17, 27)),
    "nose": tuple(range(27, 36)),
    "eyes": tuple(range(36, 48)),
    "mouth": tuple(range(48, 68)),
}
OUTER_EYE_CORNERS = (36, 45)
EYES = (tuple(range(36, 42)), tuple(range(42, 48)))
NORMALIZATIONS = ("inter_ocular", "inter_pupil")
DEFAULT_THRESHOLDS = (0.08, 0.10)
_EPS = 1e-8


def as_points(points) -> torch.Tensor:
    """Return a float CPU tensor shaped (B, N, 2), detached from autograd."""
    points = torch.as_tensor(points).detach().float().cpu()
    if points.ndim == 2 and points.shape[-1] == 2:
        points = points.unsqueeze(0)  # a single (N, 2) face
    elif points.ndim == 2:
        points = points.reshape(points.shape[0], -1, 2)  # (B, 2N) outputs
    if points.ndim != 3 or points.shape[-1] != 2:
        raise ValueError(f"Expected landmarks shaped (B, N, 2), "
                         f"got {tuple(points.shape)}")
    return points


def to_pixels(points, box_size=None) -> torch.Tensor:
    """Scale box-relative coordinates (or offsets) by each box's size.

    Only lengths are needed here, so the box origin can be ignored.
    """
    points = as_points(points)
    if box_size is None:
        return points
    box_size = torch.as_tensor(box_size).detach().float().cpu()
    box_size = box_size.reshape(points.shape[0], 1, 2)
    return points * box_size


def point_errors(pred, gt, box_size=None) -> torch.Tensor:
    """Euclidean error of every landmark, shaped (B, N)."""
    pred, gt = as_points(pred), as_points(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {tuple(pred.shape)}, "
                         f"ground truth {tuple(gt.shape)}")
    return torch.linalg.vector_norm(to_pixels(pred - gt, box_size), dim=-1)


def reference_distance(gt, norm: str = "inter_ocular",
                       box_size=None) -> torch.Tensor:
    """Per-face normalization length, shaped (B,)."""
    gt = to_pixels(gt, box_size)
    if gt.shape[1] != NUM_LANDMARKS:
        raise ValueError(f"{norm} needs the {NUM_LANDMARKS}-point layout, "
                         f"got {gt.shape[1]} points")
    if norm == "inter_ocular":
        a, b = gt[:, OUTER_EYE_CORNERS[0]], gt[:, OUTER_EYE_CORNERS[1]]
    elif norm == "inter_pupil":
        a = gt[:, list(EYES[0])].mean(dim=1)
        b = gt[:, list(EYES[1])].mean(dim=1)
    else:
        raise ValueError(f"norm must be one of {NORMALIZATIONS}, "
                         f"got {norm!r}")
    return torch.linalg.vector_norm(a - b, dim=-1).clamp_min(_EPS)


def nme(pred, gt, box_size=None, norm: str = "inter_ocular",
        indices: Sequence[int] | None = None) -> torch.Tensor:
    """Per-face NME, shaped (B,). ``indices`` limits it to some landmarks
    (e.g. ``REGIONS["jaw"]``); the face's reference length is unchanged."""
    errors = point_errors(pred, gt, box_size)
    if indices is not None:
        errors = errors[:, list(indices)]
    return errors.mean(dim=1) / reference_distance(gt, norm, box_size)


def failure_rate(nmes, threshold: float) -> float:
    """Fraction of faces whose NME is above ``threshold``."""
    nmes = torch.as_tensor(nmes, dtype=torch.float32)
    return (nmes > threshold).float().mean().item()


def auc(nmes, threshold: float) -> float:
    """Area under the CED curve on [0, threshold], divided by threshold.

    Exact: the integral of P(NME <= t) for t in [0, T] equals the mean of
    max(T - NME, 0), so no sampling of the curve is needed.
    """
    nmes = torch.as_tensor(nmes, dtype=torch.float32)
    return ((threshold - nmes).clamp_min(0).mean() / threshold).item()


def ced_curve(nmes, max_threshold: float = 0.10,
              num: int = 201) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative error distribution: for each threshold t in
    [0, max_threshold], the fraction of faces with NME <= t."""
    nmes = np.sort(np.asarray(nmes, dtype=np.float64).ravel())
    thresholds = np.linspace(0.0, max_threshold, num)
    fractions = np.searchsorted(nmes, thresholds, side="right") / len(nmes)
    return thresholds, fractions


class LandmarkMetrics:
    """Collect per-face errors over batches, then summarize them.

    ``compute()`` returns:

    - ``nme_io``, ``nme_ip``: mean NME, inter-ocular and inter-pupil;
    - ``fr@<t>``, ``auc@<t>``: failure rate and CED AUC of the inter-ocular
      NME for each threshold t (e.g. ``fr@0.08``, ``auc@0.1``);
    - ``nme_<region>``: inter-ocular NME of each face region in ``REGIONS``;
    - ``point_error_px``: mean landmark error in pixels, only when every
      batch came with ``box_size``.
    """

    def __init__(self, thresholds: Iterable[float] = DEFAULT_THRESHOLDS):
        self.thresholds = tuple(thresholds)
        self.reset()

    def reset(self):
        self._parts = {key: [] for key in self.keys_per_face()}
        self._in_pixels = True

    @staticmethod
    def keys_per_face() -> list[str]:
        return (["nme_io", "nme_ip", "point_error"]
                + [f"nme_{region}" for region in REGIONS])

    def update(self, pred, gt, box_size=None):
        pred, gt = as_points(pred), as_points(gt)
        errors = point_errors(pred, gt, box_size)  # (B, 68)
        inter_ocular = reference_distance(gt, "inter_ocular", box_size)
        inter_pupil = reference_distance(gt, "inter_pupil", box_size)
        mean_error = errors.mean(dim=1)
        self._parts["nme_io"].append(mean_error / inter_ocular)
        self._parts["nme_ip"].append(mean_error / inter_pupil)
        self._parts["point_error"].append(mean_error)
        for region, indices in REGIONS.items():
            self._parts[f"nme_{region}"].append(
                errors[:, list(indices)].mean(dim=1) / inter_ocular)
        self._in_pixels = self._in_pixels and box_size is not None

    def __len__(self) -> int:
        return sum(len(part) for part in self._parts["nme_io"])

    def per_face(self, key: str = "nme_io") -> torch.Tensor:
        """Every face's value of ``key`` (see ``keys_per_face``), shaped (F,)."""
        if not self._parts[key]:
            return torch.empty(0)
        return torch.cat(self._parts[key])

    def compute(self) -> dict[str, float]:
        if len(self) == 0:
            raise ValueError("No landmarks were added")
        nme_io = self.per_face("nme_io")
        result = {"nme_io": nme_io.mean().item(),
                  "nme_ip": self.per_face("nme_ip").mean().item()}
        for t in self.thresholds:
            result[f"fr@{t:g}"] = failure_rate(nme_io, t)
            result[f"auc@{t:g}"] = auc(nme_io, t)
        for region in REGIONS:
            result[f"nme_{region}"] = self.per_face(
                f"nme_{region}").mean().item()
        if self._in_pixels:
            result["point_error_px"] = self.per_face(
                "point_error").mean().item()
        return result
