import argparse

import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from utils_arc import ARC_CHALLENGE, ARC_EASY
from load_env import load_env


def _default_cache_dir() -> str:
    # Default to repo-local cache to keep datasets colocated with the project.
    repo_root = Path(__file__).resolve().parent.parent
    return str(repo_root / "data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default=None)
    return parser.parse_args()


def main():
    load_env()
    args = parse_args()
    # Prefer explicit arg, then env override, otherwise default repo-local cache.
    cache_dir = args.cache_dir or os.environ.get("ARC_CACHE_DIR") or _default_cache_dir()
    tasks = [
        (subset, split)
        for subset in [ARC_EASY, ARC_CHALLENGE]
        for split in ["train", "validation", "test"]
    ]
    for subset, split in tqdm(tasks, desc="Downloading ARC"):
        # Trigger download into the chosen cache directory.
        load_dataset("ai2_arc", subset, split=split, cache_dir=cache_dir)
    print(f"ARC datasets downloaded to: {cache_dir}")


if __name__ == "__main__":
    main()
