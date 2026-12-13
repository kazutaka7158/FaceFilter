from pathlib import Path

import hydra
from omegaconf import DictConfig

from utils.device import get_device
from utils.filters import Filter
from utils.models import (build_landmark_model, load_landmark_checkpoint,
                          load_yolo)


@hydra.main(config_name="config", config_path="config",
            execution_whitelist=())
def main(cfg: DictConfig) -> None:
    device = get_device(cfg.device)
    detector = load_yolo(cfg.detector_weights, cfg.device)
    landmark_model = build_landmark_model(cfg.model.name,
                                          cfg.model.num_layers,
                                          cfg.num_classes)
    landmark_model = load_landmark_checkpoint(landmark_model, cfg.checkpoint,
                                              device)

    filter_vid = Filter(detector=detector,
                        landmark_model=landmark_model,
                        input_size=cfg.input_size)
    output_path = Path(cfg.output_path) if cfg.output_path else None
    filter_vid.apply_filter(source=cfg.source, output_path=output_path)


if __name__ == "__main__":
    main()
