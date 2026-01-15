# Automatic Image Enhancement using Metaheuristic Optimization

This repository implements **Genetic Algorithms (GA)** and **Variable Neighborhood Search (VNS)** to automatically generate image enhancement pipelines. The goal is to find a generalized sequence of image processing operators (and their parameters) that improves the quality of distorted or low-quality images, maximizing metrics such as **MS-SSIM**, **SSIM**, and **PSNR**.

## 📌 Features

* **Two Optimization Methods:** Includes full implementations of a Genetic Algorithm (population-based) and Variable Neighborhood Search (trajectory-based).
* **Dynamic Pipeline Generation:** Automatically selects operators, orders them, and tunes parameters (e.g., kernel sizes, sigma values).
* **Robust Metrics:** optimization can be driven by SSIM, MS-SSIM (Multi-Scale Structural Similarity), PSNR, or a weighted combination.
* **Batched Processing:** Supports batch training to ensure pipelines are generalized across multiple images rather than over-fitting a single input.
* **Detailed Logging:** Saves best pipelines, visual comparisons (original vs. enhanced), and CSV reports of metrics.

## 🛠️ Image Processing Operators

The system constructs pipelines using the following fundamental grayscale operators:

1. **Gamma Correction:** Adjusts luminance and brightness.
2. **Gaussian Blur:** Reduces noise (smoothing).
3. **Unsharp Masking:** Enhances edges and details (sharpening).
4. **Histogram Equalization:** Global contrast adjustment.
5. **Contrast Stretching:** Rescales intensity to utilize the full dynamic range.

## 📦 Installation & Requirements

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install numpy opencv-python pandas scikit-image

```

### Directory Setup

The project expects the following directory structure for data:

```
project_root/
├── train_data/       # Place training input/ground-truth pairs here
├── test_data/        # Place testing input/ground-truth pairs here
├── main.py
├── ...

```

## 🚀 Usage

To run the optimization process with default settings:

```bash
python main.py

```

### Custom Configuration

You can customize the optimization process using command-line arguments:

```bash
python main.py \
  --train_dir "my_train_data" \
  --test_dir "my_test_data" \
  --objective ms_ssim \
  --generations 50 \
  --iters 300 \
  --pop_size 80 \
  --out "results"

```

### Key Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--objective` | `ms_ssim` | The metric to maximize (`ssim`, `ms_ssim`, `psnr`, `combo`). |
| `--generations` | `30` | Number of generations for the Genetic Algorithm. |
| `--iters` | `200` | Number of iterations for Variable Neighborhood Search. |
| `--min_len` | `4` | Minimum number of operators in a pipeline. |
| `--max_len` | `12` | Maximum number of operators in a pipeline. |
| `--batch_size` | `4` | Number of images used per fitness evaluation (prevents overfitting). |

## 🧠 Optimization Algorithms

### 1. Genetic Algorithm (GA)

The GA evolves a population of image processing pipelines.

* **Selection:** Tournament selection.
* **Crossover:** Single-point crossover mixing two pipelines.
* **Mutation:** Randomly adds, removes, swaps, or parameter-jitters operators.
* **Elitism:** Preserves the best performing solutions across generations.

### 2. Variable Neighborhood Search (VNS)

VNS improves a single solution by systematically exploring changing neighborhoods.

* **Shaking:** Perturbs the current solution to escape local optima.
* **Local Search:** Explores neighbors via parameter jittering, swapping, replacing, adding, or deleting operators.
* **Neighborhood Change:** Moves to a new solution only if it strictly improves the objective score.

