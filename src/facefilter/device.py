from typing import Literal

import torch


def get_device(device: Literal["cpu", "cuda"] = "cuda") -> torch.device:
    """Return the requested device, falling back to CPU if CUDA is absent."""
    if device == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("CUDA is not available, switching to 'cpu'")
    return torch.device("cpu")
