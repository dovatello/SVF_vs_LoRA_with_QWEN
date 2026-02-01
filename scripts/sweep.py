import argparse
import itertools
import json
import os
import subprocess
import sys

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lora", "svf"], required=True)
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/sweeps")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    return parser.parse_args()


def _grid_lora():
    # Modest grid to keep runtime reasonable on a single GPU.
    return list(
        itertools.product(
            [4, 8, 16],  # r
            [8, 16, 32],  # alpha
            [1e-4, 2e-4, 5e-4],  # lr
        )
    )


def _grid_svf():
    # Smaller grid for SVF since it's slower than LoRA.
    return list(
        itertools.product(
            [2e-4, 5e-4, 1e-3],  # lr
            [2, 3, 4],  # epochs
        )
    )


def run(cmd):
    # Print the command for traceability, then execute.
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    if args.mode == "lora":
        grid = _grid_lora()
        for r, alpha, lr in tqdm(grid, desc="LoRA sweep"):
            tag = f"lora_r{r}_a{alpha}_lr{lr}"
            out_dir = os.path.join(args.output_dir, tag)
            cmd = [
                sys.executable,
                "scripts/train_lora.py",
                "--model_id",
                args.model_id,
                "--output_dir",
                out_dir,
                "--lora_r",
                str(r),
                "--lora_alpha",
                str(alpha),
                "--learning_rate",
                str(lr),
            ]
            if args.max_train_samples:
                cmd += ["--max_train_samples", str(args.max_train_samples)]
            if args.max_eval_samples:
                cmd += ["--max_eval_samples", str(args.max_eval_samples)]
            cmd += ["--num_train_epochs", "3"]
            run(cmd)
            results.append({"tag": tag, "output_dir": out_dir})
    else:
        grid = _grid_svf()
        for lr, epochs in tqdm(grid, desc="SVF sweep"):
            tag = f"svf_lr{lr}_ep{epochs}"
            out_dir = os.path.join(args.output_dir, tag)
            cmd = [
                sys.executable,
                "scripts/train_svf_sft.py",
                "--model_id",
                args.model_id,
                "--output_dir",
                out_dir,
                "--learning_rate",
                str(lr),
                "--num_train_epochs",
                str(epochs),
            ]
            if args.max_train_samples:
                cmd += ["--max_train_samples", str(args.max_train_samples)]
            if args.max_eval_samples:
                cmd += ["--max_eval_samples", str(args.max_eval_samples)]
            run(cmd)
            results.append({"tag": tag, "output_dir": out_dir})

    with open(os.path.join(args.output_dir, "sweep_runs.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
