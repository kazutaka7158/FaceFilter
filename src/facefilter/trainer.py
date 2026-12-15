import json
import os
import time
from collections.abc import Sequence
from datetime import datetime

import torch
from matplotlib import pyplot as plt
from rich.console import Console
from torch.utils.tensorboard import SummaryWriter

from .metrics import (
    DEFAULT_THRESHOLDS,
    NUM_LANDMARKS,
    REGIONS,
    LandmarkMetrics,
    ced_curve,
)
from .models.landmark import load_checkpoint
from .ui import TrainingUI, format_count


class Trainer:
    """Train a landmark regressor whose output reshapes to (B, N, 2).

    Loader batches are ``(image, label)`` or ``(image, label, box_size)``;
    with ``box_size`` (see ``LandmarkDataset``) the mean error is also
    reported in pixels. For the 68-point layout, NME, failure rate, AUC and
    per-region NME are computed every epoch (see ``facefilter.metrics``).

    Each run writes to ``<log_root>/<date>/<time>/``: the checkpoint with the
    best test loss (train loss if there is no testloader) as ``model.pth``,
    TensorBoard logs, ``loss.png``, ``ced.png`` and ``metrics.json``.

    To only evaluate, pass ``optimizer=None`` and a ``testloader``, then call
    ``evaluate()``; nothing is written to disk.
    """

    def __init__(self,
                 num_epochs: int,
                 model: torch.nn.Module,
                 criterion: torch.nn.Module,
                 optimizer: torch.optim.Optimizer | None,
                 trainloader: torch.utils.data.DataLoader | None = None,
                 testloader: torch.utils.data.DataLoader | None = None,
                 lr_scheduler: list | None = None,
                 lr_threshold: float | None = None,
                 pretrained_model: bool = False,
                 device: torch.device | None = None,
                 model_path: str | None = None,
                 start_epoch: int = 0,
                 early_stopping: bool = False,
                 patience: int = 5,
                 min_delta: float = 0.0,
                 start_epoch_early_stopping: int = 0,
                 num_points: int = 68,
                 log_root: str = "logs",
                 metric_thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
                 console: Console | None = None):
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
        self.metric_thresholds = tuple(metric_thresholds)
        # NME needs the eye landmarks of the iBUG 68-point layout.
        self.compute_metrics = num_points == NUM_LANDMARKS
        self.L1_score = torch.nn.L1Loss()
        self.ui = TrainingUI(console, self.metric_thresholds)
        self.history = []
        # Per-face errors of the last evaluate() call (68-point models only)
        self.eval_metrics: LandmarkMetrics | None = None

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if pretrained_model:
            self._load_model()

        # No ':' in the path, so log folders also work on Windows. Created
        # by train(), so evaluating leaves no empty folders behind.
        self.log_dir = os.path.join(
            log_root, datetime.today().strftime("%y-%m-%d/%H-%M-%S"))

    def train(self):
        """Train for ``num_epochs``; return the best monitored loss.

        Ctrl+C stops after the current batch and still writes the plots,
        ``metrics.json`` and the summary.
        """
        if self.trainloader is None:
            raise ValueError("Trainloader is None")
        if self.optimizer is None:
            raise ValueError("Optimizer is None")
        os.makedirs(self.log_dir, exist_ok=True)
        self.history = []
        best, best_faces = None, None
        best_loss = float("inf")
        patience_counter = 0
        stop_reason = "completed"
        last_epoch = self.start_epoch + self.num_epochs
        has_test = self.testloader is not None

        self.ui.header("Training", self._run_info())
        started = time.perf_counter()
        self._writer = SummaryWriter(log_dir=self.log_dir)
        try:
            with self.ui.live(num_epochs=self.num_epochs):
                self.ui.epoch_header(has_test, self.compute_metrics)
                for epoch in range(self.num_epochs):
                    curr_epoch = self.start_epoch + epoch
                    epoch_started = time.perf_counter()
                    lr = self.optimizer.param_groups[0]["lr"]

                    train_stats, metrics = self._run_epoch(
                        self.trainloader, train=True, phase="train")
                    self._step_schedulers()
                    test_stats = None
                    if has_test:
                        test_stats, metrics = self._run_epoch(
                            self.testloader, train=False, phase="test")
                    monitored = (test_stats or train_stats)["loss"]

                    record = {"epoch": curr_epoch, "lr": lr,
                              "time": time.perf_counter() - epoch_started,
                              "train": train_stats, "test": test_stats}
                    self.history.append(record)
                    faces = metrics.per_face() if metrics else None
                    self._tracking_model(record, faces)

                    saved = monitored < best_loss - self.min_delta
                    if saved:
                        best_loss = monitored
                        patience_counter = 0
                        best, best_faces = record, faces
                        self._save_model(epoch=curr_epoch, loss=monitored)
                    elif (self.early_stopping
                          and curr_epoch >= self.start_epoch_early_stopping):
                        patience_counter += 1
                    self.ui.epoch_row(
                        record, last_epoch, saved,
                        (patience_counter, self.patience)
                        if self.early_stopping and not saved else None)
                    if (self.early_stopping
                            and patience_counter >= self.patience):
                        stop_reason = (f"early stopping (no improvement "
                                       f"for {self.patience} epochs)")
                        break
        except KeyboardInterrupt:
            stop_reason = "interrupted (Ctrl+C)"
        finally:
            self._writer.close()

        total_time = time.perf_counter() - started
        files = ["model.pth"] if best is not None else []
        files.append(self._plot_loss())
        if best_faces is not None and len(best_faces):
            files.append(self._plot_ced(best_faces, best))
        files.append(self._write_metrics(best, stop_reason, total_time))
        files.append("TensorBoard events")
        self.ui.summary(best=best, epochs_run=len(self.history),
                        last_epoch=last_epoch, stop_reason=stop_reason,
                        total_time=total_time,
                        loss_name=type(self.criterion).__name__,
                        log_dir=self.log_dir, files=files)
        return best_loss

    def evaluate(self) -> dict[str, float]:
        """Run the test set once; print and return loss, L1 and metrics.

        Every face's errors stay in ``self.eval_metrics``, in loader order.
        """
        if self.testloader is None:
            raise ValueError("Testloader is None")
        with self.ui.live():
            stats, self.eval_metrics = self._run_epoch(
                self.testloader, train=False, phase="test")
        self.ui.evaluation_summary(stats, type(self.criterion).__name__)
        return stats

    def _run_epoch(self, loader, train: bool, phase: str):
        """One pass over ``loader``.

        Returns the sample-weighted mean loss and L1 error, plus the
        landmark metrics when enabled, and the ``LandmarkMetrics`` holding
        every face's errors (None when metrics are disabled).
        """
        self.model.train(train)
        metrics = (LandmarkMetrics(self.metric_thresholds)
                   if self.compute_metrics else None)
        total_loss = total_l1 = 0.0
        total_samples = 0
        try:
            num_batches = len(loader)
        except TypeError:
            num_batches = None
        self.ui.begin_phase(phase, num_batches)

        with torch.set_grad_enabled(train):
            for batch in loader:
                image = batch[0].to(self.device)
                label = batch[1].to(self.device)
                box_size = batch[2] if len(batch) > 2 else None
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
                if metrics is not None:
                    metrics.update(prediction, label, box_size)
                self.ui.advance(total_loss / total_samples)

        if total_samples == 0:
            raise ValueError("Loader is empty")
        stats = {"loss": total_loss / total_samples,
                 "l1": total_l1 / total_samples}
        if metrics is not None:
            stats.update(metrics.compute())
        return stats, metrics

    def _step_schedulers(self):
        for scheduler in self.lr_scheduler:
            lr = scheduler.get_last_lr()[0]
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

    def _metric_tags(self) -> list[tuple[str, str]]:
        """(metrics key, TensorBoard tag) for every landmark metric."""
        tags = [("nme_io", "NME/inter_ocular"), ("nme_ip", "NME/inter_pupil")]
        tags += [(f"fr@{t:g}", f"FailureRate/{t:g}")
                 for t in self.metric_thresholds]
        tags += [(f"auc@{t:g}", f"AUC/{t:g}") for t in self.metric_thresholds]
        tags += [(f"nme_{region}", f"NME_region/{region}")
                 for region in REGIONS]
        tags.append(("point_error_px", "PixelError"))
        return tags

    def _tracking_model(self, record: dict, faces: torch.Tensor | None):
        epoch = record["epoch"]
        splits = {name: record[name] for name in ("train", "test")
                  if record[name] is not None}
        self._writer.add_scalars(
            "Loss", {f"{name}_loss": s["loss"] for name, s in splits.items()},
            global_step=epoch)
        self._writer.add_scalars(
            "L1", {f"{name}_l1": s["l1"] for name, s in splits.items()},
            global_step=epoch)
        self._writer.add_scalar("LR", record["lr"], global_step=epoch)
        if not self.compute_metrics:
            return
        for key, tag in self._metric_tags():
            values = {name: s[key] for name, s in splits.items() if key in s}
            if values:
                self._writer.add_scalars(tag, values, global_step=epoch)
        if faces is not None and len(faces):
            split = "test" if record["test"] is not None else "train"
            self._writer.add_histogram(f"NME_per_face/{split}", faces,
                                       global_step=epoch)

    def _plot_loss(self) -> str:
        epochs = [r["epoch"] + 1 for r in self.history]
        fig, ax = plt.subplots()
        ax.plot(epochs, [r["train"]["loss"] for r in self.history],
                label="train_loss")
        if any(r["test"] is not None for r in self.history):
            ax.plot(epochs, [r["test"]["loss"] for r in self.history],
                    label="test_loss")
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.savefig(os.path.join(self.log_dir, "loss.png"))
        plt.close(fig)
        return "loss.png"

    def _plot_ced(self, faces: torch.Tensor, best: dict) -> str:
        """CED curve of the best checkpoint's inter-ocular NME."""
        split = "test" if best["test"] is not None else "train"
        max_threshold = max(self.metric_thresholds) * 1.5
        thresholds, fractions = ced_curve(faces.numpy(), max_threshold)
        stats = best[split]
        fig, ax = plt.subplots()
        ax.plot(thresholds * 100, fractions * 100,
                label=f"{split}, epoch {best['epoch'] + 1} "
                      f"(NME {100 * stats['nme_io']:.2f}%)")
        for t in self.metric_thresholds:
            ax.axvline(t * 100, color="grey", linestyle="--", linewidth=0.8)
            ax.text(t * 100, 2, f" AUC@{t:g} = {100 * stats[f'auc@{t:g}']:.1f}%",
                    rotation=90, va="bottom", fontsize=8, color="grey")
        ax.set_xlim(0, max_threshold * 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("NME, inter-ocular (%)")
        ax.set_ylabel("Faces with NME ≤ x (%)")
        ax.set_title("Cumulative error distribution")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        fig.savefig(os.path.join(self.log_dir, "ced.png"))
        plt.close(fig)
        return "ced.png"

    def _write_metrics(self, best: dict | None, stop_reason: str,
                       total_time: float) -> str:
        """Every epoch's metrics and the best one. Epochs are 0-based, as in
        the checkpoint and TensorBoard."""
        with open(os.path.join(self.log_dir, "metrics.json"), "w") as f:
            json.dump({"stop_reason": stop_reason,
                       "total_time_s": total_time,
                       "thresholds": list(self.metric_thresholds),
                       "best_epoch": best["epoch"] if best else None,
                       "best": best,
                       "history": self.history}, f, indent=2)
        return "metrics.json"

    def _run_info(self) -> dict[str, str]:
        params = list(self.model.parameters())
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)

        def size(loader):
            try:
                return f"{len(loader.dataset)}"
            except (AttributeError, TypeError):
                return "?"

        data = f"{size(self.trainloader)} train"
        if self.testloader is not None:
            data += f" / {size(self.testloader)} test"
        batch_size = getattr(self.trainloader, "batch_size", None)
        if batch_size:
            data += f", batch {batch_size}"
        epochs = f"{self.start_epoch + 1} → {self.start_epoch + self.num_epochs}"
        if self.early_stopping:
            epochs += f", early stopping after {self.patience} epochs"
        monitored = "test" if self.testloader is not None else "train"
        return {
            "Model": f"{type(self.model).__name__}, "
                     f"{format_count(trainable)} trainable / "
                     f"{format_count(total)} parameters",
            "Device": str(self.device),
            "Data": data,
            "Optimizer": f"{type(self.optimizer).__name__}, "
                         f"lr {self.optimizer.param_groups[0]['lr']:g}",
            "Loss": type(self.criterion).__name__,
            "Epochs": epochs,
            "Metrics": ("NME, failure rate, AUC, per-region NME"
                        if self.compute_metrics
                        else f"loss and L1 only ({self.num_points} points)"),
            "Checkpoint": f"best {monitored} loss → model.pth",
            "Log dir": self.log_dir,
        }

    def _load_model(self):
        if self.model_path is None:
            raise ValueError("Model path is None")
        checkpoint = load_checkpoint(self.model_path, self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for scheduler, state in zip(self.lr_scheduler,
                                    checkpoint.get("lr_state_dict", [])):
            scheduler.load_state_dict(state)
        self.start_epoch = checkpoint["epoch"] + 1
