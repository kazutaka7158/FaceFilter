import torch
import torchvision

from facefilter.models import (build_landmark_model, load_landmark_checkpoint,
                          resnet50)
from facefilter.models.resnet import BottleNeck


def test_custom_resnet50_forward():
    model = resnet50(num_classes=136).eval()
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 136)


def test_bottleneck_default_norm_layer():
    block = BottleNeck(64, 16, norm_layer=None,
                       downsample=torch.nn.Conv2d(64, 64, 1))
    assert block(torch.zeros(1, 64, 8, 8)).shape == (1, 64, 8, 8)


def test_checkpoint_from_old_train_script_loads(tmp_path):
    # The previous train.py saved torchvision.resnet50(num_classes=136).
    old = torchvision.models.resnet50(num_classes=136)
    torch.save({"epoch": 3, "model_state_dict": old.state_dict(),
                "loss": 0.1}, tmp_path / "model.pth")
    model = build_landmark_model("resnet", 50, 136)
    model = load_landmark_checkpoint(model, str(tmp_path / "model.pth"),
                                     torch.device("cpu"))
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(model(x), old.eval()(x))


def test_legacy_checkpoint_with_omegaconf_optimizer_state(tmp_path):
    # Older train runs pickled Adam betas as an omegaconf ListConfig, which
    # plain weights_only loading rejects.
    from omegaconf import OmegaConf
    model = build_landmark_model("resnet", 18, 136)
    opt = torch.optim.Adam(model.parameters(),
                           betas=OmegaConf.create([0.9, 0.99]))
    torch.save({"epoch": 0, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict()},
               tmp_path / "old.pth")
    loaded = load_landmark_checkpoint(build_landmark_model("resnet", 18, 136),
                                      str(tmp_path / "old.pth"),
                                      torch.device("cpu"))
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(loaded(x), model.eval()(x))
