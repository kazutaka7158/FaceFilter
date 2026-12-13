import os
from datetime import datetime

import torch
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm, trange


class Trainer():
    """Train a landmark regressor whose output reshapes to (B, N, 2).

    The checkpoint with the best test loss (train loss if there is no
    testloader) is written to ``<log_dir>/model.pth``.
    """

    def __init__(self,
                 num_epochs: int,
                 model: torch.nn.Module,
                 criterion: torch.nn.Module,
                 optimizer: torch.optim.Optimizer,
                 trainloader: torch.utils.data.DataLoader = None,
                 testloader: torch.utils.data.DataLoader = None,
                 lr_scheduler: list = None,
                 lr_threshold: float = None,
                 pretrained_model: bool = False,
                 device: torch.device = None,
                 model_path: str = None,
                 start_epoch: int = 0,
                 early_stopping: bool = False,
                 patience: int = 5,
                 min_delta: float = 0.0,
                 start_epoch_early_stopping: int = 0,
                 num_points: int = 68,
                 log_root: str = "logs"):
        self.start_epoch = start_epoch
        self.num_epochs = num_epochs
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.trainloader = trainloader
        self.testloader = testloader
        self.lr_scheduler = list(lr_scheduler or [])
        self.lr_threshold = lr_threshold
        self.model_path = model_path
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.start_epoch_early_stopping = start_epoch_early_stopping
        self.num_points = num_points
        self.L1_score = torch.nn.L1Loss()

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if pretrained_model:
            self._load_model()

        # No ':' in the path, so log folders also work on Windows.
        self.log_dir = os.path.join(
            log_root, datetime.today().strftime("%y-%m-%d/%H-%M-%S"))
        os.makedirs(self.log_dir, exist_ok=True)

    def train(self):
        if self.trainloader is None:
            raise ValueError("Trainloader is None")
        train_history, test_history = [], []
        best_loss = float("inf")
        patience_counter = 0

        self._writer = SummaryWriter(log_dir=self.log_dir)
        try:
            for epoch in trange(self.num_epochs):
                curr_epoch = self.start_epoch + epoch
                train_loss, train_l1 = self._run_epoch(self.trainloader,
                                                       train=True)
                self._step_schedulers()
                print(f"Train loss: {train_loss:.6f}  L1: {train_l1:.6f}")

                if self.testloader is not None:
                    test_loss, test_l1 = self._run_epoch(self.testloader,
                                                         train=False)
                    print(f"Test loss: {test_loss:.6f}  L1: {test_l1:.6f}")
                    monitored = test_loss
                else:
                    test_loss = test_l1 = None
                    monitored = train_loss

                train_history.append(train_loss)
                test_history.append(test_loss)
                self._tracking_model(curr_epoch, train_loss, train_l1,
                                     test_loss, test_l1)

                if monitored < best_loss - self.min_delta:
                    best_loss = monitored
                    patience_counter = 0
                    self._save_model(epoch=curr_epoch, loss=monitored)
                elif (self.early_stopping
                      and curr_epoch >= self.start_epoch_early_stopping):
                    patience_counter += 1
                    print("Patience counter:", patience_counter)
                    if patience_counter >= self.patience:
                        print(f"Early stopping at epoch {curr_epoch}")
                        break
        finally:
            self._writer.close()
        self._plot_loss(train_history, test_history)
        return best_loss

    def evaluate(self):
        if self.testloader is None:
            raise ValueError("Testloader is None")
        loss, l1 = self._run_epoch(self.testloader, train=False)
        print(f"Test loss: {loss:.6f}  L1: {l1:.6f}")
        return loss, l1

    def _run_epoch(self, loader, train: bool):
        """Return the sample-weighted mean loss and L1 error over a loader."""
        self.model.train(train)
        total_loss = total_l1 = 0.0
        total_samples = 0

        with torch.set_grad_enabled(train):
            for image, label in tqdm(loader, leave=False):
                image = image.to(self.device)
                label = label.to(self.device)
                prediction = self.model(image).reshape(image.shape[0],
                                                       self.num_points, 2)
                loss = self.criterion(prediction, label)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                batch_size = image.shape[0]
                total_loss += loss.item() * batch_size
                total_l1 += self.L1_score(prediction,
                                          label).item() * batch_size
                total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Loader is empty")
        return total_loss / total_samples, total_l1 / total_samples

    def _step_schedulers(self):
        for scheduler in self.lr_scheduler:
            lr = scheduler.get_last_lr()[0]
            print("Learning rate:", lr)
            if self.lr_threshold is None or lr > self.lr_threshold:
                scheduler.step()

    def _save_model(self, epoch: int, loss: float):
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_state_dict": [s.state_dict() for s in self.lr_scheduler],
            "loss": loss,
        }, os.path.join(self.log_dir, "model.pth"))
        print("Model saved")

    def _tracking_model(self, epoch, train_loss, train_l1, test_loss,
                        test_l1):
        losses = {"train_loss": train_loss}
        l1s = {"train_l1": train_l1}
        if test_loss is not None:
            losses["test_loss"] = test_loss
            l1s["test_l1"] = test_l1
        self._writer.add_scalars("Loss", losses, global_step=epoch)
        self._writer.add_scalars("L1", l1s, global_step=epoch)

    def _plot_loss(self, train_history, test_history):
        fig, ax = plt.subplots()
        ax.plot(train_history, label="train_loss")
        if any(v is not None for v in test_history):
            ax.plot(test_history, label="test_loss")
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.savefig(os.path.join(self.log_dir, "loss.png"))
        plt.close(fig)

    def _load_model(self):
        if self.model_path is None:
            raise ValueError("Model path is None")
        checkpoint = torch.load(self.model_path, weights_only=True,
                                map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for scheduler, state in zip(self.lr_scheduler,
                                    checkpoint.get("lr_state_dict", [])):
            scheduler.load_state_dict(state)
        self.start_epoch = checkpoint["epoch"] + 1
        print("Model loaded")
