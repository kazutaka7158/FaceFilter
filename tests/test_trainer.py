import io
import json
import os

import torch
from rich.console import Console
from torch.utils.data import DataLoader, TensorDataset

from facefilter.trainer import Trainer


def quiet_console():
    return Console(file=io.StringIO(), width=120)


def make_trainer(tmp_path, num_points=3, box_size=False, **kwargs):
    torch.manual_seed(0)
    x = torch.randn(10, 4)
    y = torch.rand(10, num_points, 2) - 0.5
    tensors = [x, y]
    if box_size:
        tensors.append(torch.full((10, 2), 200.0))
    loader = DataLoader(TensorDataset(*tensors), batch_size=4)
    model = torch.nn.Linear(4, num_points * 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    kwargs.setdefault("console", quiet_console())
    return Trainer(num_epochs=kwargs.pop("num_epochs", 3), model=model,
                   criterion=torch.nn.MSELoss(),
                   optimizer=kwargs.pop("optimizer", optimizer),
                   trainloader=loader,
                   testloader=kwargs.pop("testloader", loader),
                   lr_scheduler=[scheduler], lr_threshold=1e-5,
                   device=torch.device("cpu"), num_points=num_points,
                   log_root=str(tmp_path), **kwargs)


def test_train_without_early_stopping(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.train()
    assert os.path.isfile(os.path.join(trainer.log_dir, "model.pth"))
    assert os.path.isfile(os.path.join(trainer.log_dir, "loss.png"))
    stats = trainer.evaluate()
    assert stats["loss"] > 0 and stats["l1"] > 0
    # NME needs the 68-point layout; with 3 points only loss/L1 are logged.
    assert "nme_io" not in stats
    assert not os.path.isfile(os.path.join(trainer.log_dir, "ced.png"))


def test_early_stopping_stops(tmp_path):
    # lr=0 after the first scheduler step would still improve once; use a
    # huge min_delta so no epoch counts as an improvement after the first.
    trainer = make_trainer(tmp_path, num_epochs=10, early_stopping=True,
                           patience=2, min_delta=1e9)
    trainer.train()
    assert trainer.lr_scheduler[0].last_epoch == 3


def test_resume(tmp_path):
    first = make_trainer(tmp_path / "a")
    first.train()
    ckpt = os.path.join(first.log_dir, "model.pth")
    saved_epoch = torch.load(ckpt, weights_only=True)["epoch"]
    second = make_trainer(tmp_path / "b", pretrained_model=True,
                          model_path=ckpt)
    assert second.start_epoch == saved_epoch + 1
    assert second.lr_scheduler[0].last_epoch > 0


def test_landmark_metrics_logged(tmp_path):
    console = quiet_console()
    trainer = make_trainer(tmp_path, num_points=68, box_size=True,
                           console=console)
    trainer.train()

    for name in ("model.pth", "loss.png", "ced.png", "metrics.json"):
        assert os.path.isfile(os.path.join(trainer.log_dir, name)), name
    with open(os.path.join(trainer.log_dir, "metrics.json")) as f:
        saved = json.load(f)
    assert saved["stop_reason"] == "completed"
    assert len(saved["history"]) == 3
    best = saved["best"]
    assert best["epoch"] == saved["best_epoch"]
    for split in ("train", "test"):
        for key in ("nme_io", "nme_ip", "fr@0.08", "auc@0.1", "nme_jaw",
                    "point_error_px"):
            assert key in best[split], (split, key)
    assert 0 <= best["test"]["auc@0.08"] <= 1

    output = console.file.getvalue()
    assert "Training finished" in output
    assert "Best checkpoint" in output
    assert "NME by face region" in output
    assert "Test NME" in output  # per-epoch row header

    stats = trainer.evaluate()
    assert stats["nme_io"] > 0
    assert "Evaluation" in console.file.getvalue()


def test_metrics_on_train_set_without_testloader(tmp_path):
    trainer = make_trainer(tmp_path, num_points=68, testloader=None)
    trainer.train()
    with open(os.path.join(trainer.log_dir, "metrics.json")) as f:
        best = json.load(f)["best"]
    assert best["test"] is None
    assert "nme_io" in best["train"]
    # Loader without box sizes: no pixel error.
    assert "point_error_px" not in best["train"]
    assert os.path.isfile(os.path.join(trainer.log_dir, "ced.png"))


def test_interrupt_still_writes_summary(tmp_path):
    trainer = make_trainer(tmp_path, num_epochs=5)
    criterion = trainer.criterion
    calls = {"n": 0}

    def interrupt_in_third_epoch(*args):
        # 3 train + 3 test batches per epoch
        calls["n"] += 1
        if calls["n"] > 12:
            raise KeyboardInterrupt
        return criterion(*args)

    trainer.criterion = interrupt_in_third_epoch
    trainer.train()
    with open(os.path.join(trainer.log_dir, "metrics.json")) as f:
        saved = json.load(f)
    assert saved["stop_reason"].startswith("interrupted")
    assert len(saved["history"]) == 2
    assert "Training interrupted" in trainer.ui.console.file.getvalue()


def test_evaluate_only_writes_nothing(tmp_path):
    trainer = make_trainer(tmp_path, num_points=68, optimizer=None)
    stats = trainer.evaluate()
    assert "nme_io" in stats
    assert not os.path.exists(trainer.log_dir)
