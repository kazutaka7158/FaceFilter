from pathlib import Path

import hydra
from hydra.utils import execution_whitelist
from omegaconf import DictConfig
from rich.console import Console
from torch.utils.data import DataLoader

from ..conf import INSTANTIATE_ALLOWLIST
from ..data import GetData, LandmarkDataset, LoadData
from ..models import build_landmark_model
from ..trainer import Trainer


def train(cfg: DictConfig, console: Console | None = None) -> Trainer:
    """Train a landmark model as configured by ``cfg``; return the Trainer.

    Used by ``facefilter-train`` and by notebooks, with ``cfg`` from
    ``facefilter.conf.load_config``.
    """
    if Path(cfg.dataset.path).is_dir():
        print("Data already existed, begin training...")
    else:
        print("Preparing data...")
        GetData(raw_data_path="data/archive.zip",
                extract_path="data/").extract_zip_data()
        print("Data was prepared, ready to train...")

    train_data = LoadData(cfg.trainset.path).load()
    test_data = LoadData(cfg.testset.path).load()

    trainset = LandmarkDataset(train_data, cfg.dataset.path, cfg.input_size,
                               train=True)
    testset = LandmarkDataset(test_data, cfg.dataset.path, cfg.input_size,
                              train=False)

    trainloader = DataLoader(trainset,
                             batch_size=cfg.batch_size,
                             shuffle=True,
                             num_workers=cfg.num_workers)
    testloader = DataLoader(testset,
                            batch_size=cfg.batch_size,
                            shuffle=False,
                            num_workers=cfg.num_workers)

    transfer = cfg.train_type == "transfer"
    model = build_landmark_model(cfg.model.name, cfg.model.num_layers,
                                 cfg.num_classes, pretrained=transfer)
    if transfer:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
        params = model.fc.parameters()
    else:
        params = model.parameters()

    # Outside @hydra.main (e.g. in a notebook) Hydra would allow any target,
    # so set the allowlist here too.
    with execution_whitelist(INSTANTIATE_ALLOWLIST):
        criterion = hydra.utils.instantiate(cfg.criterion)
        # _convert_="all": pass plain lists (e.g. Adam betas) rather than
        # omegaconf containers, so checkpoints hold only plain Python types.
        optimizer = hydra.utils.instantiate(cfg.optimizer, params=params,
                                            _convert_="all")
        lr_scheduler = hydra.utils.instantiate(cfg.lr_scheduler,
                                               optimizer=optimizer)

    trainer = Trainer(num_epochs=cfg.num_epochs,
                      model=model,
                      criterion=criterion,
                      optimizer=optimizer,
                      trainloader=trainloader,
                      testloader=testloader,
                      lr_scheduler=[lr_scheduler],
                      lr_threshold=cfg.lr_threshold,
                      early_stopping=cfg.early_stopping,
                      patience=cfg.early_stop_patience,
                      num_points=cfg.num_classes // 2,
                      console=console)
    trainer.train()
    return trainer


@hydra.main(config_name="config",
            config_path="../conf",
            execution_whitelist=INSTANTIATE_ALLOWLIST)
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
