"""The notebooks folder: helper module and notebook files."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
import nb_utils


def code_cells(path):
    nb = json.loads(path.read_text())
    return nb, ["".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code"]


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")),
                         ids=lambda p: p.name)
def test_notebook_is_valid(path):
    nb, cells = code_cells(path)
    assert nb["nbformat"] == 4
    ids = [c["id"] for c in nb["cells"]]
    assert len(set(ids)) == len(ids)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    for source in cells:
        ast.parse(source)


def test_notebooks_share_the_setup_cell():
    setups = {code_cells(p)[1][0] for p in NOTEBOOKS.glob("*.ipynb")}
    assert len(setups) == 1
    assert "nb_utils.setup(ROOT" in setups.pop()


def test_detect_platform(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    assert nb_utils.detect_platform() == "local"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert nb_utils.detect_platform() == "kaggle"


def test_find_input_on_kaggle(tmp_path, monkeypatch):
    dataset = tmp_path / "some-user" / "ibug" / "data"
    dataset.mkdir(parents=True)
    (dataset / nb_utils.TRAIN_XML).write_text("<xml/>")
    monkeypatch.setattr(nb_utils, "KAGGLE_INPUT", tmp_path)
    assert nb_utils.find_input(nb_utils.TRAIN_XML) == \
        dataset / nb_utils.TRAIN_XML
    assert nb_utils.find_input(nb_utils.TRAIN_XML, max_depth=1) is None
    assert nb_utils.find_input("missing.pt") is None


def test_download_skips_existing_file():
    path = Path("weights/resnet_landmark.pth")
    path.parent.mkdir()
    path.write_bytes(b"x")
    assert nb_utils.download(str(path)) == path.resolve()


def test_prepare_dataset_uses_existing_folder():
    folder = nb_utils.DATASET_DIR
    folder.mkdir(parents=True)
    (folder / nb_utils.TRAIN_XML).write_text("<xml/>")
    assert nb_utils.prepare_dataset() == folder.resolve()


def test_run_helpers(tmp_path):
    run = tmp_path / "logs" / "26-01-01" / "10-00-00"
    run.mkdir(parents=True)
    record = {"loss": 0.1, "l1": 0.2, "nme_io": 0.05, "fr@0.08": 0.1,
              "auc@0.08": 0.4, "nme_jaw": 0.07}
    (run / "metrics.json").write_text(json.dumps({
        "history": [{"epoch": 0, "lr": 1e-3, "time": 2.0,
                     "train": record, "test": record}]}))
    assert nb_utils.latest_run(tmp_path / "logs") == run
    table = nb_utils.history_table(run)
    assert table.loc[1, "test_nme_io"] == 0.05
    fig = nb_utils.plot_history(run)
    assert len(fig.axes) == 4
    archive = nb_utils.archive_run(run, tmp_path / "out")
    assert archive.name == "run-26-01-01-10-00-00.zip" and archive.is_file()


def test_demo_video_round_trip(tmp_path):
    import cv2

    image = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), image)
    video = nb_utils.make_demo_video(tmp_path / "a.png", tmp_path / "v.mp4",
                                     seconds=1, fps=10)
    frames = nb_utils._sample_frames(video, 3)
    assert len(frames) == 3 and frames[0].shape == (60, 80, 3)
