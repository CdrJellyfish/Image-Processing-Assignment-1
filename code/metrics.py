# metrics.py
import sys
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import mean_squared_error as mse_metric
from image_ops import to_gray_uint8

def metrics(pred, gt):
    """Calculates a dictionary of image quality metrics."""
    pred = to_gray_uint8(pred)
    gt = to_gray_uint8(gt)
    m = float(mse_metric(gt, pred))
    p = float(psnr_metric(gt, pred, data_range=255))
    s = float(ssim_metric(gt, pred, data_range=255, channel_axis=None))
    
    try:
        ms_ssim = float(ssim_metric(gt, pred, data_range=255, channel_axis=None, multiscale=True))
    except TypeError:
        if not getattr(metrics, "has_warned", False):
            print("Warning: MS-SSIM calculation failed. Falling back to standard SSIM. Your scikit-image version might be outdated.", file=sys.stderr)
            metrics.has_warned = True
        ms_ssim = s
    
    return {"MSE": m, "PSNR": p, "SSIM": s, "MS-SSIM": ms_ssim}

def fitness(pred, gt, objective="ssim", weights=None):
    """Calculates a single fitness score based on a chosen objective."""
    if weights is None:
        weights = (0.6, 0.3, 0.1)
    mets = metrics(pred, gt)
    if objective == "ssim":
        return mets["SSIM"]
    elif objective == "ms_ssim":
        return mets["MS-SSIM"]
    elif objective == "psnr":
        return mets["PSNR"] / 50.0
    elif objective == "combo":
        s, p, m = mets["SSIM"], mets["PSNR"], mets["MSE"]
        score = weights[0] * s + weights[1] * (p / 50.0) - weights[2] * (m / (255.0**2))
        return score
    elif objective == "combo_ms":
        ms, p, m = mets["MS-SSIM"], mets["PSNR"], mets["MSE"]
        score = weights[0] * ms + weights[1] * (p / 50.0) - weights[2] * (m / (255.0**2))
        return score
    else:
        return mets["SSIM"]