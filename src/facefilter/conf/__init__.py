"""Hydra configs; a package so Hydra can load them from the installed module.

``load_config`` composes the same config as the command-line apps, for use
in notebooks and scripts.
"""
from collections.abc import Sequence

# Classes the criterion/optimizer/lr_scheduler configs may instantiate.
# Hydra refuses any other _target_, so a config cannot run arbitrary code.
# Hydra 1.4 checks both the name in the config and the class's defining
# module, so each class is listed under both.
INSTANTIATE_ALLOWLIST = (
    "torch.nn.L1Loss", "torch.nn.modules.loss.L1Loss",
    "torch.nn.MSELoss", "torch.nn.modules.loss.MSELoss",
    "torch.optim.Adam", "torch.optim.adam.Adam",
    "torch.optim.SGD", "torch.optim.sgd.SGD",
    "torch.optim.lr_scheduler.StepLR",
)


def load_config(overrides: Sequence[str] = ()):
    """Compose ``config.yaml`` with command-line style overrides.

    >>> cfg = load_config(["num_epochs=5", "model.num_layers=18"])
    """
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module=__name__,
                                  job_name="facefilter"):
        return compose(config_name="config", overrides=list(overrides))
