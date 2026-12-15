import hydra
from hydra.utils import execution_whitelist
from omegaconf import DictConfig
from rich.console import Console
from torch.utils.data import DataLoader

from ..conf import INSTANTIATE_ALLOWLIST
from ..data import LandmarkDataset, LoadData
from ..device import get_device
from ..metrics import LandmarkMetrics
from ..models import build_landmark_model, load_landmark_checkpoint
from ..trainer import Trainer


def load_model(cfg: DictConfig):
    """The landmark model of ``cfg.checkpoint`` on ``cfg.device``, in eval
    mode."""
    device = get_device(cfg.device)
    model = build_landmark_model(cfg.model.name, cfg.model.num_layers,
                                 cfg.num_classes)
    return load_landmark_checkpoint(model, cfg.checkpoint, device)


def evaluate(cfg: DictConfig, model=None, console: Console | None = None
             ) -> tuple[dict[str, float], LandmarkMetrics | None]:
    """Loss, L1 and landmark metrics of ``cfg.checkpoint`` (or ``model``)
    on the whole test set. Prints a summary.

    Returns the summary values and the per-face errors, in the order of the
    test set's rows (None unless the model predicts 68 points).
    """
    model = model if model is not None else load_model(cfg)
    test_data = LoadData(cfg.testset.path).load()
    testloader = DataLoader(
        LandmarkDataset(test_data, cfg.dataset.path, cfg.input_size,
                        train=False),
        batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers)
    with execution_whitelist(INSTANTIATE_ALLOWLIST):
        criterion = hydra.utils.instantiate(cfg.criterion)
    trainer = Trainer(num_epochs=0, model=model, criterion=criterion,
                      optimizer=None, testloader=testloader,
                      device=next(model.parameters()).device,
                      num_points=cfg.num_classes // 2, console=console)
    stats = trainer.evaluate()
    return stats, trainer.eval_metrics


@hydra.main(config_name="config",
            config_path="../conf",
            execution_whitelist=INSTANTIATE_ALLOWLIST)
def main(cfg: DictConfig) -> None:
    """Print test-set metrics, then plot predictions next to ground truth
    for random test images.

    Pick the checkpoint with e.g. ``facefilter-eval checkpoint=logs/.../model.pth``.
    """
    from ..visualizer import Visualizer

    model = load_model(cfg)
    evaluate(cfg, model)

    visualizer = Visualizer(dataset=LoadData(cfg.testset.path).load(),
                            data_path=cfg.dataset.path,
                            input_size=cfg.input_size,
                            model=model)
    visualizer.visual_random_predicted_image(5)


if __name__ == "__main__":
    main()
