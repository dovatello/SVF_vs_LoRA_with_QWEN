import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from load_env import load_env


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LORA_DIR = "outputs/lora-arc-easy"
DEFAULT_SVF_DIR = "outputs/svf-arc-easy-sft"


def _run(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def _has_arc_data() -> bool:
    return (Path("data") / "ai2_arc").exists()


def _has_model(model_id: str) -> bool:
    cache_dir = os.environ.get("MODEL_CACHE_DIR", "models")
    repo_name = model_id.replace("/", "--")
    return any((Path(cache_dir) / f"models--{repo_name}" / "snapshots").glob("*"))


def _has_lora(path: str) -> bool:
    root = Path(path)
    if not root.exists():
        return False
    return (root / "adapter_config.json").exists() and any(
        root.glob("adapter_model.*")
    )


def _has_svf(path: str) -> bool:
    root = Path(path)
    if not root.exists():
        return False
    return (root / "svf_config.json").exists() and (root / "svf_adapter.safetensors").exists()


def _eval_and_parse(
    model_type: str,
    model_id: str,
    adapter_path: str | None = None,
    *,
    offline: bool = False,
    subset: str | None = None,
    split: str | None = None,
    max_samples: int | None = None,
) -> float:
    cmd = [
        sys.executable,
        "scripts/eval_arc.py",
        "--model_type",
        model_type,
    ]
    if subset:
        cmd += ["--subset", subset]
    if split:
        cmd += ["--split", split]
    if max_samples is not None:
        cmd += ["--max_samples", str(max_samples)]
    if model_type == "base":
        cmd += ["--model_id", model_id]
    else:
        cmd += ["--model_id", model_id, "--adapter_path", adapter_path]
    if offline:
        cmd.append("--offline")
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        print("Eval command failed:")
        print(" ".join(cmd))
        if proc.stdout:
            print("---- stdout ----")
            print(proc.stdout)
        if proc.stderr:
            print("---- stderr ----")
            print(proc.stderr)
        raise RuntimeError(f"Eval failed with exit code {proc.returncode}")
    match = re.search(r"Accuracy:\s+([0-9.]+)", proc.stdout)
    if not match:
        raise RuntimeError("Failed to parse eval accuracy.")
    return float(match.group(1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--lora_dir", default=DEFAULT_LORA_DIR)
    parser.add_argument("--svf_dir", default=DEFAULT_SVF_DIR)
    parser.add_argument("--force_train", action="store_true")
    parser.add_argument("--force_lora", action="store_true")
    parser.add_argument("--force_svf", action="store_true")
    parser.add_argument("--svf_lr", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline", action="store_true", default=True)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--no_train_with_test", action="store_true")
    return parser.parse_args()


def _plot_bar_comparison(
    labels: list[str],
    values: list[float],
    *,
    title: str,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _run_step(step_pbar: tqdm, title: str, substeps: list[tuple[str, callable]]) -> None:
    step_pbar.set_description(title)
    with tqdm(total=len(substeps), unit="sub", position=1, leave=False) as sub_pbar:
        for label, action in substeps:
            sub_pbar.set_description(label)
            action()
            sub_pbar.update(1)
    step_pbar.update(1)


def main():
    load_env()
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    args = parse_args()
    if args.online:
        args.offline = False
    if args.smoke:
        if args.lora_dir == DEFAULT_LORA_DIR:
            args.lora_dir = "outputs/lora-arc-easy-smoke"
        if args.svf_dir == DEFAULT_SVF_DIR:
            args.svf_dir = "outputs/svf-arc-easy-sft-smoke"
        os.environ.setdefault("RUN_OUTPUT_DIR", "outputs/smoke")

    steps = [
        "Ensure ARC data",
        "Ensure base model",
        "Train LoRA",
        "Train SVF (SFT)",
    ]
    if not args.skip_eval:
        steps += [
            "Evaluate base",
            "Evaluate LoRA",
            "Evaluate SVF",
            "Plot ARC-Challenge comparison",
        ]
    steps.append("Write report")

    with tqdm(total=len(steps), unit="step", position=0) as pbar:
        _run_step(
            pbar,
            steps[0],
            [
                ("Check ARC data", lambda: None),
                (
                    "Download ARC data",
                    lambda: _run([sys.executable, "scripts/download_data.py"])
                    if not _has_arc_data()
                    else print("ARC data present; skipping download."),
                ),
            ],
        )

        _run_step(
            pbar,
            steps[1],
            [
                ("Check base model", lambda: None),
                (
                    "Download base model",
                    lambda: _run(
                        [sys.executable, "scripts/download_model.py", "--model_id", args.model_id]
                    )
                    if not _has_model(args.model_id)
                    else print("Base model present; skipping download."),
                ),
            ],
        )

        _run_step(
            pbar,
            steps[2],
            [
                ("Check LoRA outputs", lambda: None),
                (
                    "Train LoRA",
                    lambda: print(f"LoRA output exists; skipping training: {args.lora_dir}")
                    if _has_lora(args.lora_dir) and not (args.force_train or args.force_lora)
                    else _run(
                        [
                            sys.executable,
                            "scripts/train_lora.py",
                            "--model_id",
                            args.model_id,
                            "--output_dir",
                            args.lora_dir,
                        ]
                        + (["--max_train_samples", "50", "--max_eval_samples", "50"] if args.smoke else [])
                        + (["--no_train_with_test"] if args.no_train_with_test else [])
                        + ([] if args.offline else ["--online"])
                    ),
                ),
            ],
        )

        def _run_svf():
            if _has_svf(args.svf_dir) and not (args.force_train or args.force_svf):
                print(f"SVF output exists; skipping training: {args.svf_dir}")
                return
            lr = args.svf_lr if args.svf_lr is not None else 7e-4
            cmd = [
                sys.executable,
                "scripts/train_svf_sft.py",
                "--model_id",
                args.model_id,
                "--output_dir",
                args.svf_dir,
                "--learning_rate",
                str(lr),
            ]
            if args.smoke:
                cmd += ["--max_train_samples", "50", "--max_eval_samples", "50"]
            if not args.offline:
                cmd.append("--online")
            if args.no_train_with_test:
                cmd.append("--no_train_with_test")
            _run(cmd)

        _run_step(
            pbar,
            steps[3],
            [
                ("Check SVF outputs", lambda: None),
                ("Train SVF", _run_svf),
            ],
        )

        def _eval_base():
            nonlocal base_acc, base_eval_runtime
            t0 = time.time()
            base_acc = _eval_and_parse(
                "base",
                args.model_id,
                offline=args.offline,
                split="validation",
                max_samples=10 if args.smoke else None,
            )
            base_eval_runtime = time.time() - t0

        def _eval_lora():
            nonlocal lora_acc, lora_eval_runtime
            t0 = time.time()
            lora_acc = _eval_and_parse(
                "lora",
                args.model_id,
                args.lora_dir,
                offline=args.offline,
                split="validation",
                max_samples=10 if args.smoke else None,
            )
            lora_eval_runtime = time.time() - t0

        def _eval_svf():
            nonlocal svf_acc, svf_eval_runtime
            t0 = time.time()
            svf_acc = _eval_and_parse(
                "svf",
                args.model_id,
                args.svf_dir,
                offline=args.offline,
                split="validation",
                max_samples=10 if args.smoke else None,
            )
            svf_eval_runtime = time.time() - t0

        base_acc = 0.0
        lora_acc = 0.0
        svf_acc = 0.0
        base_eval_runtime = None
        lora_eval_runtime = None
        svf_eval_runtime = None
        eval_plot_path = None

        if args.skip_eval:
            def _write_report():
                report = [
                    "ARC-Challenge Evaluation Report",
                    f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    f"Model: {args.model_id}",
                    "",
                    "Base accuracy: N/A (eval skipped)",
                    "LoRA accuracy: N/A (eval skipped)",
                    "SVF (SFT) accuracy: N/A (eval skipped)",
                ]
                os.makedirs(os.environ.get("RUN_OUTPUT_DIR", "outputs"), exist_ok=True)
                report_path = Path(os.environ.get("RUN_OUTPUT_DIR", "outputs")) / "report.txt"
                report_path.write_text("\n".join(report), encoding="utf-8")
                print(report_path)
            _run_step(
                pbar,
                "Write report",
                [
                    ("Write report file", _write_report),
                ],
            )
            return

        _run_step(
            pbar,
            "Evaluate base",
            [
                ("Run base eval", _eval_base),
            ],
        )
        _run_step(
            pbar,
            "Evaluate LoRA",
            [
                ("Run LoRA eval", _eval_lora),
            ],
        )
        _run_step(
            pbar,
            "Evaluate SVF",
            [
                ("Run SVF eval", _eval_svf),
            ],
        )

        def _plot_eval():
            nonlocal eval_plot_path
            eval_plot_path = _plot_bar_comparison(
                ["Base", "LoRA", "SVF"],
                [base_acc, lora_acc, svf_acc],
                title="ARC-Challenge (Validation) Accuracy",
                out_path=Path(os.environ.get("RUN_OUTPUT_DIR", "outputs")) / "arc_challenge_comparison.png",
            )
            print(eval_plot_path)

        _run_step(
            pbar,
            "Plot ARC-Challenge comparison",
            [
                ("Write ARC-Challenge plot", _plot_eval),
            ],
        )

        def _write_report():
            report = [
                "ARC-Challenge Evaluation Report",
                f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Model: {args.model_id}",
                "",
                f"Base accuracy (ARC-Challenge validation): {base_acc:.4f}",
                f"LoRA accuracy (ARC-Challenge validation): {lora_acc:.4f}",
                f"SVF (SFT) accuracy (ARC-Challenge validation): {svf_acc:.4f}",
                f"Base ARC-Challenge runtime (s): {base_eval_runtime:.1f}"
                if base_eval_runtime is not None
                else "Base ARC-Challenge runtime (s): N/A",
                f"LoRA ARC-Challenge runtime (s): {lora_eval_runtime:.1f}"
                if lora_eval_runtime is not None
                else "LoRA ARC-Challenge runtime (s): N/A",
                f"SVF ARC-Challenge runtime (s): {svf_eval_runtime:.1f}"
                if svf_eval_runtime is not None
                else "SVF ARC-Challenge runtime (s): N/A",
                f"ARC-Challenge plot: {eval_plot_path}"
                if eval_plot_path
                else "ARC-Challenge plot: <not generated>",
            ]
            os.makedirs(os.environ.get("RUN_OUTPUT_DIR", "outputs"), exist_ok=True)
            report_path = Path(os.environ.get("RUN_OUTPUT_DIR", "outputs")) / "report.txt"
            report_path.write_text("\n".join(report), encoding="utf-8")
            print(report_path)
            # Training curve plotting is disabled by design.

        _run_step(
            pbar,
            steps[-1],
            [
                ("Write report file", _write_report),
            ],
        )


if __name__ == "__main__":
    main()
