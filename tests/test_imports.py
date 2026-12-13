import importlib
import sys

import pytest


@pytest.mark.parametrize("module", ["facefilter", "facefilter.models", "facefilter.filters",
                                    "facefilter.data", "facefilter.trainer",
                                    "facefilter.visualizer"])
def test_import(module):
    importlib.import_module(module)


def test_filter_import_does_not_need_training_deps():
    for name in [m for m in sys.modules if m.startswith("facefilter")]:
        del sys.modules[name]
    sys.modules.pop("torch.utils.tensorboard", None)
    importlib.import_module("facefilter.filters")
    assert "facefilter.trainer" not in sys.modules
    assert "facefilter.visualizer" not in sys.modules
