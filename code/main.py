# main.py
import argparse
import random
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from utils import find_pairs, pipeline_to_str, apply_pipeline
from image_ops import to_gray_uint8
from metrics import metrics
from ga_optimizer import ga_optimize
from vns_optimizer import vns_optimize

def run_method(name, pipeline, pairs, out_dir, dataset_name, seed):
    """Applies a pipeline to a dataset, saves images, and returns a results DataFrame."""
    rows = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for distorted_path, gt_path in pairs:
        d_original = to_gray_uint8(cv2.imread(str(distorted_path), cv2.IMREAD_UNCHANGED))
        g = to_gray_uint8(cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED))
        
        original_mets = metrics(d_original, g)
        pred_enhanced = apply_pipeline(d_original, pipeline)
        enhanced_mets = metrics(pred_enhanced, g)
        
        row_data = {
            "Image": distorted_path.name, "Dataset": dataset_name, "Seed": seed, "Method": name,
            "Original_SSIM": original_mets["SSIM"], "Enhanced_SSIM": enhanced_mets["SSIM"],
            "Original_MS_SSIM": original_mets["MS-SSIM"], "Enhanced_MS_SSIM": enhanced_mets["MS-SSIM"],
            "Original_PSNR": original_mets["PSNR"], "Enhanced_PSNR": enhanced_mets["PSNR"],
            "Original_MSE": original_mets["MSE"], "Enhanced_MSE": enhanced_mets["MSE"],
        }
        rows.append(row_data)
        
        cv2.imwrite(str(out_dir / f"{distorted_path.stem}_{name}.png"), pred_enhanced)
        
    return pd.DataFrame(rows)

def run_single_pass(args, train_pairs, test_pairs):
    """Runs one full pass of training and evaluation for GA and VNS."""
    ga_params = {
        'generations': args.generations, 'pop_size': args.pop_size, 'objective': args.objective,
        'elitism': args.elitism, 'mutation_rate': args.mutation_rate, 'crossover_prob': args.crossover_prob,
        'tournament_size': args.tournament_size, 'min_len': args.min_len, 'max_len': args.max_len,
        'weights': tuple(args.weights), 'consistency_penalty': args.consistency_penalty,
        'batch_size': args.batch_size, 'improvement_factor': args.improvement_factor, 'verbose': True
    }
    vns_params = {
        'iters': args.iters, 'objective': args.objective, 'shake_rate': args.shake_rate,
        'neighborhoods_to_explore': args.neighborhoods_to_explore, 'min_len': args.min_len,
        'max_len': args.max_len, 'weights': tuple(args.weights), 'consistency_penalty': args.consistency_penalty,
        'batch_size': args.batch_size, 'improvement_factor': args.improvement_factor, 'verbose': True
    }

    print("\n--- Training GA to find a generalized pipeline ---")
    ga_pipeline, _, ga_train_metrics = ga_optimize(train_pairs, **ga_params)
    
    print("\n--- Training VNS to find a generalized pipeline ---")
    vns_pipeline, _, vns_train_metrics = vns_optimize(train_pairs, **vns_params)
    
    return {
        "ga_pipeline": ga_pipeline, "vns_pipeline": vns_pipeline,
        "ga_train_metrics": ga_train_metrics, "vns_train_metrics": vns_train_metrics,
    }

def main():
    parser = argparse.ArgumentParser(description="Find optimal image enhancement pipelines using metaheuristics.")
    # General arguments
    parser.add_argument("--train_dir", type=str, default="train_data")
    parser.add_argument("--test_dir", type=str, default="test_data")
    parser.add_argument("--out", type=str, default="output", help="Base directory for output artifacts.")
    parser.add_argument("--objective", type=str, default="ms_ssim", choices=["ssim", "ms_ssim", "psnr", "combo", "combo_ms"])
    parser.add_argument("--min_len", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=12)
    parser.add_argument("--seed", type=int, default=random.randint(1, 100000), help="Random seed for reproducibility.")
    parser.add_argument('--weights', type=float, nargs=3, default=[0.8, 0.2, 0.1], help='Fitness weights for combo objectives.')
    
    # Feature arguments
    parser.add_argument('--batch_size', type=int, default=4, help='Number of images for evaluation in each generation/iteration.')
    parser.add_argument('--consistency_penalty', type=float, default=0, help='Factor to penalize fitness based on score variance.')
    parser.add_argument('--improvement_factor', type=float, default=0.5, help='Factor to reward a pipeline based on its score improvement.')

    # GA-specific arguments
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--pop_size", type=int, default=60)
    parser.add_argument("--mutation_rate", type=float, default=0.4)
    parser.add_argument("--crossover_prob", type=float, default=0.6)
    parser.add_argument("--tournament_size", type=int, default=3)
    parser.add_argument("--elitism", type=int, default=2)

    # VNS-specific arguments
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--shake_rate", type=float, default=0.4)
    parser.add_argument("--neighborhoods_to_explore", type=int, default=7)

    args = parser.parse_args()
    
    train_pairs = find_pairs(args.train_dir)
    test_pairs = find_pairs(args.test_dir)
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    print("Current Settings:", args)
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_output_dir = Path(args.out) / f"run_{timestamp}"
    train_img_dir = run_output_dir / "train_images"
    test_img_dir = run_output_dir / "test_images"
    run_output_dir.mkdir(parents=True, exist_ok=True)
    train_img_dir.mkdir()
    test_img_dir.mkdir()

    results = run_single_pass(args, train_pairs, test_pairs)
    
    best_ga_pipeline = results['ga_pipeline']
    best_vns_pipeline = results['vns_pipeline']

    print("\nBest Pipelines Found (evaluated on training data):")
    ga_metrics = results['ga_train_metrics']
    vns_metrics = results['vns_train_metrics']
    ga_pipeline_str = pipeline_to_str(best_ga_pipeline)
    vns_pipeline_str = pipeline_to_str(best_vns_pipeline)
    print(f"GA : {ga_pipeline_str} (MS-SSIM: {ga_metrics['MS-SSIM']:.4f}, PSNR: {ga_metrics['PSNR']:.2f})")
    print(f"VNS: {vns_pipeline_str} (MS-SSIM: {vns_metrics['MS-SSIM']:.4f}, PSNR: {vns_metrics['PSNR']:.2f})")
    
    with open(run_output_dir / "pipelines.txt", "w") as f:
        f.write(f"Seed: {args.seed}\n")
        f.write("--- Best GA Pipeline ---\n")
        f.write(f"{ga_pipeline_str}\n\n")
        f.write("--- Best VNS Pipeline ---\n")
        f.write(f"{vns_pipeline_str}\n")
        
    df_train_ga = run_method("GA", best_ga_pipeline, train_pairs, train_img_dir, dataset_name="Train", seed=args.seed)
    df_train_vns = run_method("VNS", best_vns_pipeline, train_pairs, train_img_dir, dataset_name="Train", seed=args.seed)
    df_test_ga = run_method("GA", best_ga_pipeline, test_pairs, test_img_dir, dataset_name="Test", seed=args.seed)
    df_test_vns = run_method("VNS", best_vns_pipeline, test_pairs, test_img_dir, dataset_name="Test", seed=args.seed)

    train_df = pd.concat([df_train_ga, df_train_vns], ignore_index=True)
    test_df = pd.concat([df_test_ga, df_test_vns], ignore_index=True)

    train_df.to_csv(run_output_dir / "train_results.csv", index=False)
    test_df.to_csv(run_output_dir / "test_results.csv", index=False)


    print("\n--- Optimization Complete ---")
    print(f"\nAll results and images saved in the directory: '{run_output_dir}'")

if __name__ == "__main__":
    main()