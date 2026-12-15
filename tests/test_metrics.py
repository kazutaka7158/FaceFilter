import numpy as np
import pytest
import torch

from facefilter import metrics as M


def make_face(eye_distance: float = 100.0, batch: int = 1,
              seed: int = 0) -> torch.Tensor:
    """Random 68-point faces whose outer eye corners are ``eye_distance``
    apart horizontally."""
    rng = np.random.default_rng(seed)
    face = rng.uniform(0, eye_distance, (batch, 68, 2))
    face[:, 36] = (0.0, 50.0)
    face[:, 45] = (eye_distance, 50.0)
    return torch.tensor(face, dtype=torch.float32)


def test_perfect_prediction():
    gt = make_face(batch=4)
    nmes = M.nme(gt, gt)
    assert torch.all(nmes == 0)
    assert M.failure_rate(nmes, 0.08) == 0
    assert M.auc(nmes, 0.08) == pytest.approx(1.0)


def test_nme_of_uniform_shift():
    gt = make_face(eye_distance=100.0)
    pred = gt + torch.tensor([3.0, 4.0])  # every point is 5 px off
    assert M.nme(pred, gt).item() == pytest.approx(0.05)
    assert M.point_errors(pred, gt).mean().item() == pytest.approx(5.0)


def test_inter_pupil_uses_eye_centres():
    gt = make_face()
    left = gt[0, 36:42].mean(dim=0)
    right = gt[0, 42:48].mean(dim=0)
    expected = torch.linalg.vector_norm(left - right).item()
    assert M.reference_distance(gt, "inter_pupil").item() == pytest.approx(
        expected)


def test_region_nme_only_counts_region_points():
    gt = make_face()
    pred = gt.clone()
    pred[:, list(M.REGIONS["jaw"]), 0] += 10.0
    assert M.nme(pred, gt, indices=M.REGIONS["jaw"]).item() == \
        pytest.approx(0.1)
    assert M.nme(pred, gt, indices=M.REGIONS["mouth"]).item() == 0
    assert M.nme(pred, gt).item() == pytest.approx(0.1 * 17 / 68)


def test_box_size_scales_axes_separately():
    # In box units the eyes are 0.5 apart on x; the box is 200x100 px.
    gt = torch.zeros(1, 68, 2)
    gt[:, 45, 0] = 0.5
    pred = gt + torch.tensor([0.0, 0.1])  # 0.1 box heights = 10 px
    box = torch.tensor([[200.0, 100.0]])
    assert M.point_errors(pred, gt, box)[0, 0].item() == pytest.approx(10.0)
    assert M.reference_distance(gt, "inter_ocular", box).item() == \
        pytest.approx(100.0)
    assert M.nme(pred, gt, box).item() == pytest.approx(0.1)


def test_auc_matches_numerical_integral():
    nmes = torch.tensor([0.01, 0.03, 0.05, 0.07, 0.09, 0.2])
    thresholds, fractions = M.ced_curve(nmes, 0.08, num=80001)
    numeric = np.trapezoid(fractions, thresholds) / 0.08
    assert M.auc(nmes, 0.08) == pytest.approx(numeric, abs=1e-4)
    assert M.failure_rate(nmes, 0.08) == pytest.approx(2 / 6)


def test_accepts_flat_outputs_and_single_faces():
    gt = make_face(batch=2)
    assert M.nme(gt.reshape(2, 136), gt).shape == (2,)
    assert M.nme(gt[0], gt[0]).shape == (1,)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        M.nme(torch.zeros(1, 68, 2), torch.zeros(1, 67, 2))
    with pytest.raises(ValueError):
        M.reference_distance(torch.zeros(1, 5, 2))
    with pytest.raises(ValueError):
        M.reference_distance(make_face(), "bogus")


def test_accumulator_matches_one_shot():
    gt = make_face(batch=6, seed=1)
    pred = gt + torch.randn(6, 68, 2, generator=torch.Generator()
                            .manual_seed(0))
    box = torch.full((6, 2), 50.0)
    metrics = M.LandmarkMetrics()
    metrics.update(pred[:4], gt[:4], box[:4])
    metrics.update(pred[4:], gt[4:], box[4:])
    result = metrics.compute()

    nmes = M.nme(pred, gt, box)
    assert len(metrics) == 6
    assert result["nme_io"] == pytest.approx(nmes.mean().item())
    assert result["fr@0.08"] == pytest.approx(M.failure_rate(nmes, 0.08))
    assert result["auc@0.1"] == pytest.approx(M.auc(nmes, 0.1))
    assert result["nme_eyes"] == pytest.approx(
        M.nme(pred, gt, box, indices=M.REGIONS["eyes"]).mean().item())
    assert result["point_error_px"] == pytest.approx(
        M.point_errors(pred, gt, box).mean().item())
    torch.testing.assert_close(metrics.per_face(), nmes)


def test_pixel_error_needs_box_size_on_every_batch():
    gt = make_face(batch=2)
    metrics = M.LandmarkMetrics()
    metrics.update(gt, gt, torch.ones(2, 2))
    metrics.update(gt, gt)
    assert "point_error_px" not in metrics.compute()


def test_empty_accumulator():
    with pytest.raises(ValueError):
        M.LandmarkMetrics().compute()
