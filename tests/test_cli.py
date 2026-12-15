"""The train/evaluate functions behind the CLI, driven by load_config."""
import io

import numpy as np
import pytest
from PIL import Image
from rich.console import Console

from facefilter.cli.evaluate import evaluate
from facefilter.cli.train import train
from facefilter.conf import load_config
from tests.conftest import write_300w_xml


@pytest.fixture
def tiny_dataset(tmp_path):
    rng = np.random.default_rng(0)
    faces = []
    for i in range(4):
        name = f"{i}.jpg"
        Image.fromarray(rng.integers(0, 255, (80, 80, 3), np.uint8)).save(
            tmp_path / name)
        faces.append((name, (10, 10, 60, 60),
                      rng.uniform(10, 70, (68, 2)).round(1)))
    write_300w_xml(tmp_path / "labels.xml", faces)
    return tmp_path


def overrides(path, *extra):
    xml = path / "labels.xml"
    return [f"dataset.path={path}", f"trainset.path={xml}",
            f"testset.path={xml}", "input_size=32", "batch_size=2",
            "num_workers=0", "model.num_layers=18", "device=cpu", *extra]


def test_load_config_applies_overrides():
    cfg = load_config(["num_epochs=3", "optimizer=sgd"])
    assert cfg.num_epochs == 3
    assert cfg.optimizer._target_ == "torch.optim.SGD"
    assert cfg.trainset.path.startswith(cfg.dataset.path)


def test_train_then_evaluate(tiny_dataset):
    console = Console(file=io.StringIO(), width=120)
    trainer = train(load_config(overrides(tiny_dataset, "num_epochs=1")),
                    console=console)
    assert len(trainer.history) == 1
    checkpoint = f"{trainer.log_dir}/model.pth"

    stats, faces = evaluate(load_config(overrides(
        tiny_dataset, f"checkpoint={checkpoint}")), console=console)
    assert stats["nme_io"] > 0
    assert len(faces) == 4
    assert faces.per_face().mean().item() == stats["nme_io"]
    assert "Evaluation" in console.file.getvalue()


def test_train_refuses_unlisted_targets(tiny_dataset):
    cfg = load_config(overrides(tiny_dataset, "num_epochs=1",
                                "criterion._target_=os.system"))
    with pytest.raises(Exception, match="os.system"):
        train(cfg, console=Console(file=io.StringIO()))
