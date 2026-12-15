import numpy as np
import pytest
from PIL import Image

from tests.conftest import write_300w_xml
from facefilter.data import LandmarkDataset, LoadData


@pytest.fixture
def dataset_dir(tmp_path):
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(
        tmp_path / "a.jpg")
    box = (30, 20, 80, 90)
    points = rng.uniform([30, 20], [110, 110], (68, 2)).round(1)
    write_300w_xml(tmp_path / "labels.xml", [("a.jpg", box, points)])
    return tmp_path, box, points


def test_load_data(dataset_dir):
    path, box, points = dataset_dir
    df = LoadData(str(path / "labels.xml")).load()
    assert len(df) == 1
    row = df.loc[0]
    assert (row.box_left, row.box_top, row.box_width,
            row.box_height) == box
    np.testing.assert_allclose(row.pointX, points[:, 0])


@pytest.mark.parametrize("train", [True, False])
def test_labels_round_trip_with_inference_formula(dataset_dir, train):
    path, (left, top, w, h), points = dataset_dir
    df = LoadData(str(path / "labels.xml")).load()
    image, label, box_size = LandmarkDataset(df, str(path), 64,
                                             train=train)[0]
    assert image.shape == (3, 64, 64)
    assert label.shape == (68, 2)
    assert box_size.tolist() == [w, h]
    # Same inverse as Filter._get_landmarks_ / Visualizer
    recovered = label.numpy().copy()
    recovered[:, 0] = (recovered[:, 0] + 0.5) * w + left
    recovered[:, 1] = (recovered[:, 1] + 0.5) * h + top
    np.testing.assert_allclose(recovered, points, atol=1e-3)
