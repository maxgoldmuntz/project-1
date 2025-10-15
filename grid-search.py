import argparse
import subprocess
import itertools
import re
import csv
import os

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, choices=["logreg", "mlp", "cnn"], required=True,
                   help="Which model type to run grid search over")
    p.add_argument("--data-dir", type=str, default="data", help="Path to dataset")
    p.add_argument("--embedding", type=str, choices=["sparse", "random", "glove"], required=True,
                   help="Specify embedding type")
    p.add_argument("--output-csv", type=str, default=None, help="Optional CSV to save all results")
    return p.parse_args()

def run_gridsearch(model, data_dir, embedding, output_csv=None):
    # Hyperparameter grids
    if model == "logreg":
        param_grid = {
            "lr": [1e-3, 5e-4, 1e-4],
            "batch-size": [32, 64],
            "epochs": [5, 8, 12],
        }
    elif model == "mlp":
        param_grid = {
            "lr": [1e-3, 5e-4],
            "batch-size": [32, 64],
            "hidden-sizes": ["256 128", "512 256 128"],
            "dropout": [0.1, 0.3, 0.5],
            "epochs": [5, 8, 12],
        }
    elif model == "cnn":
        param_grid = {
            "lr": [1e-3, 5e-4],
            "batch-size": [32, 64],
            "dropout": [0.1, 0.3, 0.5],
            "epochs": [5, 8, 12],
        }
    else:
        raise ValueError(f"Unknown model {model}")

    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))

    best_params = None
    best_score = float("-inf")
    all_results = []

    for combo in combinations:
        params = dict(zip(keys, combo))

        # Build command
        command = ["uv", "run", "main.py", "--data-dir", data_dir,
                   "--model", model, "--embedding", embedding]
        for k, v in params.items():
            command += [f"--{k}"]
            if k == "hidden-sizes":
                command += v.split()
            else:
                command += [str(v)]

        print(f"\n>>> Running: {' '.join(command)}")

        # Suppress tqdm bars via environment variable
        env = os.environ.copy()
        env["DISABLE_TQDM"] = "1"

        process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

        stdout_lines = []
        for line in process.stdout:
            clean_line = line.replace("\r", "").strip()
            print(clean_line)
            stdout_lines.append(clean_line)

        process.wait()
        stdout = "\n".join(stdout_lines)

        # Parse last F1 robustly
        matches = re.findall(r"f1\s*=\s*([0-9.]+)", stdout, flags=re.IGNORECASE)
        score = float(matches[-1]) if matches else None

        if score is not None:
            print(f"Params {params} => F1: {score:.4f}")
            all_results.append({**params, "f1": score})
            if score > best_score:
                best_score = score
                best_params = params
        else:
            print("⚠️ Could not parse F1 from output")

    print("\n==========================")
    print(f"Best Params for model={model} with embedding={embedding}: {best_params}")
    print(f"Best F1: {best_score:.4f}")

    # Save CSV if requested
    if output_csv:
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"All results saved to {output_csv}")

if __name__ == "__main__":
    args = parse_args()
    run_gridsearch(args.model, args.data_dir, args.embedding, args.output_csv)