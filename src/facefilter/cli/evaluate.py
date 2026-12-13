import hydra
from omegaconf import DictConfig

from ..data import LoadData
from ..device import get_device
from ..models import build_landmark_model, load_landmark_checkpoint
from ..visualizer import Visualizer


@hydra.main(config_name="config",
            config_path="../conf",
            execution_whitelist=())
def main(cfg: DictConfig) -> None:
    """Plot predictions next to ground truth for random test images.

    Pick the checkpoint with e.g. ``facefilter-eval checkpoint=logs/.../model.pth``.
    """
    model = build_landmark_model(cfg.model.name, cfg.model.num_layers,
                                 cfg.num_classes)
    model = load_landmark_checkpoint(model, cfg.checkpoint,
                                     get_device("cpu"))

    test_data = LoadData(cfg.testset.path).load()
    visualizer = Visualizer(dataset=test_data,
                            data_path=cfg.dataset.path,
                            input_size=cfg.input_size,
                            model=model)
    visualizer.visual_random_predicted_image(5)


if __name__ == "__main__":
    main()
