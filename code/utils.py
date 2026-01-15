# utils.py
import random
from pathlib import Path
import cv2
import numpy as np
from config import OPS, OP_NAMES
from image_ops import to_gray_uint8
from metrics import fitness, metrics

def find_pairs(folder):
    """Finds pairs of (distorted, ground_truth) images in a folder."""
    folder = Path(folder)
    img_exts = {".jpg", ".jpeg", ".png"}
    files = [p for p in folder.rglob("*") if p.suffix.lower() in img_exts]
    pairs = []
    index = {p.stem: p for p in files}
    for p in files:
        if "_gt" in p.stem:
            base = p.stem.replace("_gt", "")
            distorted = index.get(base)
            if distorted:
                pairs.append((distorted, p))
    if not pairs:
        raise RuntimeError(f"No pairs found in {folder}. Expect files like name.jpg and name_gt.jpg")
    pairs.sort(key=lambda x: x[0].name)
    return pairs

def pipeline_to_str(p):
    """Converts a pipeline dictionary to a readable string."""
    parts = []
    for op in p:
        pstr = ",".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in op.get("params", {}).items())
        parts.append(f"{op['name']}({pstr})" if pstr else op['name'])
    return " → ".join(parts)

def random_params(op_name):
    """Generates random parameters for a given operation."""
    spec = OPS[op_name]["params"]
    params = {}
    for k, (lo, hi) in spec.items():
        if isinstance(lo, int) and isinstance(hi, int):
            params[k] = int(random.randint(lo, hi))
        else:
            params[k] = float(random.uniform(lo, hi))
    return params

def clamp_params(op_name, params):
    """Clamps parameters to their valid ranges."""
    spec = OPS[op_name]["params"]
    out = {}
    for k, v in params.items():
        if k in spec:
            lo, hi = spec[k]
            if isinstance(lo, int) and isinstance(hi, int):
                out[k] = int(np.clip(round(v), lo, hi))
            else:
                out[k] = float(np.clip(v, lo, hi))
    return out

def apply_op(img, op):
    """Applies a single operation dictionary to an image."""
    name = op["name"]
    params = op.get("params", {})
    fn = OPS[name]["fn"]
    valid_params = OPS[name]["params"].keys()
    filtered_params = {k: v for k, v in params.items() if k in valid_params}
    return fn(img, **filtered_params) if filtered_params else fn(img)

def apply_pipeline(img, pipeline):
    """Applies a sequence of operations to an image."""
    out = to_gray_uint8(img)
    for op in pipeline:
        out = apply_op(out, op)
    return out

def get_pipeline_metrics(pipeline, pairs):
    """Calculates the average metrics for a pipeline over a list of image pairs."""
    all_mets = []
    for distorted_path, gt_path in pairs:
        d = to_gray_uint8(cv2.imread(str(distorted_path), cv2.IMREAD_UNCHANGED))
        g = to_gray_uint8(cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED))
        pred = apply_pipeline(d, pipeline)
        all_mets.append(metrics(pred, g))
    
    avg_mets = {
        "SSIM": np.mean([m["SSIM"] for m in all_mets]),
        "MS-SSIM": np.mean([m["MS-SSIM"] for m in all_mets]),
        "PSNR": np.mean([m["PSNR"] for m in all_mets]),
        "MSE": np.mean([m["MSE"] for m in all_mets]),
    }
    return avg_mets

def evaluate_pipeline_on_pairs(pipeline, pairs, objective, weights=None, consistency_penalty=0.0, improvement_factor=0.0):
    """Evaluates the fitness of a pipeline across a set of image pairs."""
    if not pairs:
        return 0.0
        
    scores = []
    for distorted_path, gt_path in pairs:
        d = to_gray_uint8(cv2.imread(str(distorted_path), cv2.IMREAD_UNCHANGED))
        g = to_gray_uint8(cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED))

        pred = apply_pipeline(d, pipeline)
        enhanced_score = fitness(pred, g, objective=objective, weights=weights)
        final_score = enhanced_score

        if improvement_factor > 0:
            original_score = fitness(d, g, objective=objective, weights=weights)
            improvement = enhanced_score - original_score
            final_score += (improvement_factor * improvement)

        scores.append(final_score)
    
    mean_score = np.mean(scores)
    
    if consistency_penalty > 0 and len(scores) > 1:
        std_dev = np.std(scores)
        final_fitness = mean_score - (consistency_penalty * std_dev)
    else:
        final_fitness = mean_score
        
    return float(final_fitness)

def evaluate_wrapper(args):
    """Wrapper function for multiprocessing."""
    pipeline, pairs, objective, weights, consistency_penalty, improvement_factor = args
    return evaluate_pipeline_on_pairs(pipeline, pairs, objective, weights, consistency_penalty, improvement_factor)