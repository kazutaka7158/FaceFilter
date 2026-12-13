import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from tests.conftest import FixedLandmarkModel, write_300w_xml
from facefilter.data import LoadData
from facefilter.visualizer import Visualizer


@pytest.fixture
def visualizer(tmp_path, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    Image.new("RGB", (160, 120), "white").save(tmp_path / "a.jpg")
    points = np.random.default_rng(0).uniform([30, 20], [110, 110], (68, 2))
    write_300w_xml(tmp_path / "l.xml",
                   [("a.jpg", (30, 20, 80, 90), points)])
    df = LoadData(str(tmp_path / "l.xml")).load()
    model = FixedLandmarkModel(np.zeros((68, 2)))
    return Visualizer(df, str(tmp_path), 64, model=model)


@pytest.mark.parametrize("method", [
    "visual_raw_data", "visual_random_raw_data", "visual_preprocessed_data",
    "visual_predicted_image", "visual_random_predicted_image",
    "visual_augmented_image"])
def test_methods_run(visualizer, method):
    getattr(visualizer, method)()


def test_normalized_tensor_is_denormalized(visualizer):
    image = visualizer._process_image_(0).squeeze(0)
    shown = visualizer._displayable(image)
    np.testing.assert_allclose(shown, 1.0, atol=0.01)  # white image
