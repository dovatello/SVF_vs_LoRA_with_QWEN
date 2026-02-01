import argparse
import os
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from load_env import load_env


def _default_cache_dir() -> str:
    # Keep models inside the repo for reproducibility and easy cleanup.
    repo_root = Path(__file__).resolve().parent.parent
    return str(repo_root / "models")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--cache_dir", default=None)
    return parser.parse_args()


def main():
    load_env()
    args = parse_args()
    # Prefer explicit arg, then env override, otherwise default repo-local cache.
    cache_dir = args.cache_dir or os.environ.get("MODEL_CACHE_DIR") or _default_cache_dir()
    os.environ["MODEL_CACHE_DIR"] = cache_dir
    AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, use_fast=True)
    AutoModelForCausalLM.from_pretrained(args.model_id, cache_dir=cache_dir)
    print(f"Model downloaded to: {cache_dir}")


if __name__ == "__main__":
    main()
