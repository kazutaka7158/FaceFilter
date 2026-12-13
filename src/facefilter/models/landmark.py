import torch
from torchvision import models

_RESNETS = {
    18: (models.resnet18, models.ResNet18_Weights),
    34: (models.resnet34, models.ResNet34_Weights),
    50: (models.resnet50, models.ResNet50_Weights),
}


def build_landmark_model(name: str, num_layers: int, num_classes: int,
                         pretrained: bool = False) -> torch.nn.Module:
    """torchvision ResNet with a ``num_classes``-output regression head.

    Used by training, evaluation and the live filter so that checkpoints
    always match the architecture that loads them.
    """
    if name != "resnet" or num_layers not in _RESNETS:
        raise ValueError(f"Unsupported model: {name}{num_layers}")
    builder, weights = _RESNETS[num_layers]
    model = builder(weights=weights.DEFAULT if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def _legacy_checkpoint_globals() -> list:
    """Classes found in checkpoints saved before optimizer configs were
    converted to plain Python types: the Adam ``betas`` was pickled as an
    omegaconf ListConfig. These are plain data containers, so allowing
    them keeps ``weights_only=True`` (no arbitrary code on load)."""
    import collections
    import typing

    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode
    return [ListConfig, DictConfig, ContainerMetadata, Metadata, AnyNode,
            typing.Any, collections.defaultdict, list, dict, int]


def load_checkpoint(path: str, device: torch.device) -> dict:
    """Load a training checkpoint safely (``weights_only=True``)."""
    with torch.serialization.safe_globals(_legacy_checkpoint_globals()):
        return torch.load(path, weights_only=True, map_location=device)


def load_landmark_checkpoint(model: torch.nn.Module, path: str,
                             device: torch.device) -> torch.nn.Module:
    checkpoint = load_checkpoint(path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()
