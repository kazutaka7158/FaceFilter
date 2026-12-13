import importlib
import sys

import pytest


@pytest.mark.parametrize("module", ["utils", "utils.models", "utils.filters",
                                    "utils.data", "utils.trainer",
                                    "utils.visualizer"])
def test_import(module):
    importlib.import_module(module)


def test_filter_import_does_not_need_training_deps():
    for name in [m for m in sys.modules if m.startswith("utils")]:
        del sys.modules[name]
    sys.modules.pop("torch.utils.tensorboard", None)
    importlib.import_module("utils.filters")
    assert "utils.trainer" not in sys.modules
    assert "utils.visualizer" not in sys.modules
