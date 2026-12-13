import os

import torch
from torch.utils.data import DataLoader, TensorDataset

from facefilter.trainer import Trainer


def make_trainer(tmp_path, **kwargs):
    torch.manual_seed(0)
    x = torch.randn(10, 4)
    y = torch.randn(10, 3, 2)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    model = torch.nn.Linear(4, 6)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    return Trainer(num_epochs=kwargs.pop("num_epochs", 3), model=model,
                   criterion=torch.nn.MSELoss(), optimizer=optimizer,
                   trainloader=loader, testloader=loader,
                   lr_scheduler=[scheduler], lr_threshold=1e-5,
                   device=torch.device("cpu"), num_points=3,
                   log_root=str(tmp_path), **kwargs)


def test_train_without_early_stopping(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.train()
    assert os.path.isfile(os.path.join(trainer.log_dir, "model.pth"))
    assert os.path.isfile(os.path.join(trainer.log_dir, "loss.png"))
    loss, l1 = trainer.evaluate()
    assert loss > 0 and l1 > 0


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
