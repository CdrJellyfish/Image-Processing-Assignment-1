# vns_optimizer.py
import random
import numpy as np
from config import OPS, OP_NAMES
from utils import random_params, clamp_params, evaluate_pipeline_on_pairs, get_pipeline_metrics
from ga_optimizer import random_pipeline, mutate_pipeline

def neighbourhoods(pipeline, min_len=4, max_len=7):
    """Generates a list of neighboring pipelines."""
    p = pipeline
    neighs = []
    # Jitter parameters
    for i, op in enumerate(p):
        name = op["name"]
        params = dict(op.get("params", {}))
        valid_params = list(OPS[name]["params"].keys())
        for k in list(params.keys()):
            if k in valid_params:
                q = [{"name": o["name"], "params": dict(o.get("params", {}))} for o in p]
                q[i]["params"][k] = params[k] + (np.random.normal(0, 0.2) if isinstance(params[k], float) else int(np.random.randint(-2, 3)))
                q[i]["params"] = clamp_params(name, q[i]["params"])
                neighs.append(q)
    # Swap operations
    if len(p) >= 2:
        for _ in range(min(3, len(p))):
            i, j = random.sample(range(len(p)), 2)
            q = [{"name": o["name"], "params": dict(o.get("params", {}))} for o in p]
            q[i], q[j] = q[j], q[i]
            neighs.append(q)
    # Replace operation
    for i in range(len(p)):
        q = [{"name": o["name"], "params": dict(o.get("params", {}))} for o in p]
        new_op_name = random.choice(OP_NAMES)
        q[i] = {"name": new_op_name, "params": random_params(new_op_name)}
        neighs.append(q)
    # Add operation
    if len(p) < max_len:
        q = [{"name": o["name"], "params": dict(o.get("params", {}))} for o in p]
        new_op_name = random.choice(OP_NAMES)
        q.insert(random.randrange(len(q) + 1), {"name": new_op_name, "params": random_params(new_op_name)})
        neighs.append(q)
    # Delete operation
    if len(p) > min_len:
        q = [{"name": o["name"], "params": dict(o.get("params", {}))} for o in p]
        del q[random.randrange(len(q))]
        neighs.append(q)
    return neighs

def vns_optimize(pairs, iters=200, objective="ssim", shake_rate=0.4, neighborhoods_to_explore=5,
                 min_len=4, max_len=7, weights=None, consistency_penalty=0.0,
                 batch_size=0, improvement_factor=0.0, verbose=True):
    """Optimizes an image enhancement pipeline using Variable Neighborhood Search."""
    current = random_pipeline(min_len, max_len)
    effective_batch_size = batch_size if 0 < batch_size < len(pairs) else len(pairs)
    
    best = current
    best_score = evaluate_pipeline_on_pairs(current, pairs, objective, weights=weights, consistency_penalty=consistency_penalty, improvement_factor=improvement_factor)
    
    for t in range(iters):
        random.shuffle(pairs)
        current_batch = pairs[:effective_batch_size]
        
        current_score = evaluate_pipeline_on_pairs(current, current_batch, objective, weights=weights, consistency_penalty=consistency_penalty, improvement_factor=improvement_factor)
        
        improved = False
        all_neighs = neighbourhoods(current, min_len, max_len)
        random.shuffle(all_neighs)
        
        for neigh in all_neighs[:neighborhoods_to_explore]:
            score = evaluate_pipeline_on_pairs(neigh, current_batch, objective, weights=weights, consistency_penalty=consistency_penalty, improvement_factor=improvement_factor)
            if score > current_score + 1e-6:
                current, current_score = neigh, score
                improved = True
                break
        
        if not improved: # Shake
            current = mutate_pipeline(current, rate=shake_rate, min_len=min_len, max_len=max_len)

        if (t + 1) % 10 == 0 or t == iters - 1:
            full_dataset_score = evaluate_pipeline_on_pairs(current, pairs, objective, weights=weights, consistency_penalty=consistency_penalty, improvement_factor=improvement_factor)
            if full_dataset_score > best_score:
                best, best_score = current, full_dataset_score
            if verbose:
                print(f"[VNS] iter {t+1}/{iters} best (on full set)={best_score:.4f}")

    detailed_metrics = get_pipeline_metrics(best, pairs)
    return best, best_score, detailed_metrics