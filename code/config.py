# config.py
from image_ops import (
    gamma_correction,
    gaussian_blur,
    unsharp_mask,
    hist_equalisation,
    contrast_stretch
)

OPS = {
    "gamma": {"fn": gamma_correction, "params": {"gamma": (0.2, 3.0)}},
    "gaussian": {"fn": gaussian_blur, "params": {"ksize": (3, 9), "sigma": (0.3, 3.0)}},
    "unsharp": {"fn": unsharp_mask, "params": {"ksize": (3, 9), "amount": (0.1, 2.5), "sigma": (0.3, 3.0)}},
    "histeq": {"fn": hist_equalisation, "params": {}},
    "stretch": {"fn": contrast_stretch, "params": {"low": (0, 20), "high": (80, 100)}},
}
OP_NAMES = list(OPS.keys())