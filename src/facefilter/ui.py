"""Terminal display for training and evaluation, built on rich.

While training it shows a progress bar for the epochs and one for the
batches of the current phase, and prints one row per finished epoch. At the
end it prints a summary of the best checkpoint.
"""
from collections.abc import Sequence
from contextlib import contextmanager

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .metrics import DEFAULT_THRESHOLDS, REGIONS

_DASH = "—"


def format_duration(seconds: float) -> str:
    seconds = round(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def format_count(n: int) -> str:
    for unit, size in (("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def _loss(value) -> str:
    return _DASH if value is None else f"{value:.6f}"


def _pct(value) -> str:
    return _DASH if value is None else f"{100 * value:.2f}%"


def _px(value) -> str:
    return _DASH if value is None else f"{value:.2f} px"


class TrainingUI:
    """Rich-based progress and result display for ``Trainer``."""

    def __init__(self, console: Console | None = None,
                 thresholds: Sequence[float] = DEFAULT_THRESHOLDS):
        self.console = console or Console(highlight=False)
        self.thresholds = tuple(thresholds)
        self._progress = None
        self._epoch_task = None
        self._batch_task = None
        self._columns = []

    # ----------------------------------------------------------- live part
    def header(self, title: str, info: dict[str, str]):
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", no_wrap=True)
        grid.add_column()
        for key, value in info.items():
            grid.add_row(key, str(value))
        self.console.print(Panel(grid, title=f"[bold]{title}",
                                 title_align="left", border_style="cyan",
                                 expand=False))

    @contextmanager
    def live(self, num_epochs: int | None = None):
        """Show progress bars until the block ends; they vanish afterwards,
        leaving only the printed epoch rows."""
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description:<7}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("<"),
            TimeRemainingColumn(),
            TextColumn("{task.fields[info]}"),
            console=self.console, transient=True)
        with progress:
            self._progress = progress
            if num_epochs:
                self._epoch_task = progress.add_task("Epochs",
                                                     total=num_epochs,
                                                     info="")
            self._batch_task = progress.add_task("", total=None, info="",
                                                 visible=False)
            try:
                yield self
            finally:
                self._progress = self._epoch_task = self._batch_task = None

    def begin_phase(self, name: str, total: int | None):
        if self._progress is not None:
            self._progress.reset(self._batch_task, total=total,
                                 description=name, info="", visible=True)

    def advance(self, running_loss: float):
        if self._progress is not None:
            self._progress.update(self._batch_task, advance=1,
                                  info=f"loss {running_loss:.6f}")

    def epoch_header(self, has_test: bool, show_metrics: bool):
        """Print the column titles of the per-epoch rows."""
        t = self.thresholds[0]
        split = "Test" if has_test else "Train"
        self._columns = [("Epoch", 9), ("LR", 9), ("Train loss", 11)]
        if has_test:
            self._columns.append(("Test loss", 11))
        if show_metrics:
            self._columns += [(f"{split} NME", 10), (f"FR@{t:g}", 8),
                              (f"AUC@{t:g}", 9)]
        self._columns.append(("Time", 7))
        titles = " ".join(f"{name:>{width}}" for name, width in self._columns)
        self.console.print(f"[bold]{titles}[/]")

    def epoch_row(self, record: dict, last_epoch: int, saved: bool,
                  patience: tuple[int, int] | None = None):
        """Print one finished epoch. ``record`` is a ``Trainer.history``
        entry; ``saved`` marks a new best checkpoint."""
        train, test = record["train"], record["test"]
        shown = test or train
        t = self.thresholds[0]
        values = {
            "Epoch": f"{record['epoch'] + 1}/{last_epoch}",
            "LR": f"{record['lr']:.2e}",
            "Train loss": _loss(train["loss"]),
            "Test loss": _loss(test["loss"]) if test else _DASH,
            "Time": format_duration(record["time"]),
        }
        if "nme_io" in shown:
            values.update({
                f"{'Test' if test else 'Train'} NME": _pct(shown["nme_io"]),
                f"FR@{t:g}": _pct(shown[f"fr@{t:g}"]),
                f"AUC@{t:g}": _pct(shown[f"auc@{t:g}"]),
            })
        monitored = "Test loss" if test else "Train loss"
        cells = []
        for name, width in self._columns:
            cell = f"{values.get(name, _DASH):>{width}}"
            if saved and name == monitored:
                cell = f"[green]{cell}[/]"
            cells.append(cell)
        if saved:
            cells.append("[green]★ saved[/]")
        elif patience is not None:
            cells.append(f"[yellow]patience {patience[0]}/{patience[1]}[/]")
        if self._epoch_task is not None:
            self._progress.update(self._epoch_task, advance=1, info="")
        self.console.print(" ".join(cells))

    # ------------------------------------------------------------- results
    def summary(self, *, best: dict | None, epochs_run: int, last_epoch: int,
                stop_reason: str, total_time: float, loss_name: str,
                log_dir: str, files: Sequence[str]):
        """Print the result of a training run: how it ended, the best
        checkpoint's metrics, NME per face region and the saved files."""
        ok = stop_reason == "completed" or stop_reason.startswith("early")
        info = Table.grid(padding=(0, 2))
        info.add_column(style="bold", no_wrap=True)
        info.add_column()
        info.add_row("Stopped", stop_reason)
        info.add_row("Epochs run", str(epochs_run))
        info.add_row("Time", format_duration(total_time))
        if best is not None:
            monitored = "test loss" if best["test"] else "train loss"
            info.add_row("Best epoch",
                         f"{best['epoch'] + 1}/{last_epoch} "
                         f"(lowest {monitored})")
        self.console.print(Panel(
            info, title="[bold]Training finished" if ok
            else "[bold]Training interrupted",
            title_align="left", border_style="green" if ok else "yellow",
            expand=False))

        if best is None:
            self.console.print("[yellow]No epoch finished, nothing saved.[/]")
            return
        splits = {"Train": best["train"]}
        if best["test"]:
            splits["Test"] = best["test"]
        self.console.print(self._metrics_table(
            splits, loss_name,
            title=f"Best checkpoint (epoch {best['epoch'] + 1})"))
        self.console.print("[dim]Train values are averaged over the epoch "
                           "while the weights change, on augmented images."
                           "[/]\n")
        regions = self._region_table(best["test"] or best["train"],
                                     "test" if best["test"] else "train")
        if regions is not None:
            self.console.print(regions)
        self._print_files(log_dir, files)

    def evaluation_summary(self, stats: dict, loss_name: str):
        self.console.print(self._metrics_table({"Test": stats}, loss_name,
                                               title="Evaluation"))
        regions = self._region_table(stats, "test")
        if regions is not None:
            self.console.print(regions)

    def _metrics_table(self, splits: dict[str, dict], loss_name: str,
                       title: str) -> Table:
        rows = [("loss", f"Loss ({loss_name})", _loss),
                ("l1", "L1 (box units)", _loss),
                ("nme_io", "NME inter-ocular", _pct),
                ("nme_ip", "NME inter-pupil", _pct)]
        for t in self.thresholds:
            rows.append((f"fr@{t:g}", f"Failure rate @{t:g}", _pct))
        for t in self.thresholds:
            rows.append((f"auc@{t:g}", f"AUC @{t:g}", _pct))
        rows.append(("point_error_px", "Mean error", _px))

        table = Table(title=f"[bold]{title}", title_justify="left",
                      box=box.SIMPLE_HEAD, show_edge=False)
        table.add_column("Metric", style="bold")
        for name in splits:
            table.add_column(name, justify="right")
        for key, label, fmt in rows:
            if any(key in stats for stats in splits.values()):
                table.add_row(label, *(fmt(stats.get(key))
                                       for stats in splits.values()))
        return table

    def _region_table(self, stats: dict, split: str) -> Table | None:
        values = {region: stats.get(f"nme_{region}") for region in REGIONS}
        if any(v is None for v in values.values()):
            return None
        worst = max(values.values()) or 1.0
        table = Table(title=f"[bold]NME by face region ({split}, "
                            "inter-ocular)",
                      title_justify="left", box=box.SIMPLE_HEAD,
                      show_edge=False)
        table.add_column("Region", style="bold")
        table.add_column("Points", justify="right")
        table.add_column("NME", justify="right")
        table.add_column("")
        for region, value in values.items():
            indices = REGIONS[region]
            bar = "█" * max(1, round(20 * value / worst))
            style = "red" if value == worst else "cyan"
            table.add_row(region, f"{indices[0]}-{indices[-1]}", _pct(value),
                          f"[{style}]{bar}[/]")
        return table

    def _print_files(self, log_dir: str, files: Sequence[str]):
        lines = [f"[bold]Saved to[/] {log_dir}/"]
        lines += [f"  • {name}" for name in files]
        lines.append(f"[bold]TensorBoard[/] uv run tensorboard --logdir "
                     f"{log_dir}")
        self.console.print(Group(*lines))
