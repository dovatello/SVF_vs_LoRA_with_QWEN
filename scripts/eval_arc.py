import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import concatenate_datasets
from peft import PeftModel
from tqdm import tqdm

from svf import SVFConfig, apply_svf, load_svf_adapter
from utils_arc import ARC_CHALLENGE, ARC_EASY, apply_chat_template, label_token_ids, load_arc, make_prompt
from load_env import load_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--model_type", choices=["base", "lora", "svf"], default="base")
    parser.add_argument("--subset", choices=[ARC_CHALLENGE, ARC_EASY], default=ARC_CHALLENGE)
    parser.add_argument("--split", default="all")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lora_4bit", action="store_true")
    return parser.parse_args()


def format_batch(batch: List[Dict]) -> List[str]:
    # Legacy helper; kept for possible future reuse.
    prompts = []
    for ex in batch:
        prompts.append(make_prompt(ex["question"], ex["choices"]))
    return prompts


def _score_choice_logits(model, tokenizer, examples, max_length: int) -> List[torch.Tensor]:
    prompts = [make_prompt(ex["question"], ex["choices"]) for ex in examples]
    messages = [[{"role": "user", "content": p}] for p in prompts]
    enc = apply_chat_template(
        tokenizer,
        messages,
        max_length=max_length,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
    )
    if isinstance(enc, dict):
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)
    elif hasattr(enc, "input_ids"):
        input_ids = enc.input_ids.to(model.device)
        attention_mask = enc.attention_mask.to(model.device)
    else:
        input_ids = enc.to(model.device)
        attention_mask = (input_ids != tokenizer.pad_token_id).long()

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    seq_lens = attention_mask.sum(dim=1)
    last_pos = seq_lens - 1
    batch_idx = torch.arange(input_ids.size(0), device=model.device)
    next_logits = logits[batch_idx, last_pos, :]

    scores = []
    for idx, ex in enumerate(examples):
        labels = ex["choices"]["label"]
        label_ids = label_token_ids(tokenizer, labels)
        label_tensor = torch.tensor(label_ids, device=model.device)
        scores.append(next_logits[idx][label_tensor])
    return scores


def _load_svf_config(adapter_path: str) -> dict:
    cfg_path = Path(adapter_path) / "svf_config.json"
    if not cfg_path.exists():
        raise RuntimeError(f"svf_config.json not found: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def main():
    load_env()
    args = parse_args()
    torch.manual_seed(42)
    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. RTX 5060 is required for eval.")

    cache_dir = os.environ.get("MODEL_CACHE_DIR")
    local_files_only = bool(args.offline)
    # Resolve local snapshot path if available to avoid network calls.
    local_model_path = args.model_id
    if cache_dir:
        repo_name = args.model_id.replace("/", "--")
        snapshots_root = Path(cache_dir) / f"models--{repo_name}" / "snapshots"
        if snapshots_root.exists():
            snapshots = sorted(snapshots_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if snapshots:
                local_model_path = str(snapshots[0])

    tokenizer = AutoTokenizer.from_pretrained(
        local_model_path,
        use_fast=True,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load the requested model type (base, LoRA adapter, or SVF checkpoint).
    if args.model_type == "lora":
        if not args.adapter_path:
            raise ValueError("adapter_path is required for lora eval.")
        if args.lora_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            base = AutoModelForCausalLM.from_pretrained(
                local_model_path,
                cache_dir=cache_dir,
                quantization_config=quant_config,
                torch_dtype=torch.float16,
                device_map={"": 0},
                local_files_only=local_files_only,
            )
        else:
            base = AutoModelForCausalLM.from_pretrained(
                local_model_path,
                cache_dir=cache_dir,
                torch_dtype=torch.float16,
                device_map={"": 0},
                local_files_only=local_files_only,
            )
        model = PeftModel.from_pretrained(base, args.adapter_path)
    else:
        if args.model_type == "svf" and not args.adapter_path:
            raise ValueError("adapter_path is required for svf eval.")
        if args.model_type == "svf":
            cfg = _load_svf_config(args.adapter_path)
            if args.model_id != cfg.get("model_id"):
                raise RuntimeError(
                    f"model_id mismatch: args={args.model_id} cfg={cfg.get('model_id')}"
                )
            model = AutoModelForCausalLM.from_pretrained(
                local_model_path,
                cache_dir=cache_dir,
                torch_dtype=torch.float16,
                device_map={"": 0},
                local_files_only=local_files_only,
            )
            replaced = apply_svf(
                model,
                SVFConfig(
                    target_modules=cfg.get(
                        "target_modules",
                        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    ),
                    init_scale=cfg.get("init_scale", 0.1),
                    clamp_range=(
                        cfg.get("clamp_min"),
                        cfg.get("clamp_max"),
                    )
                    if cfg.get("clamp_min") is not None and cfg.get("clamp_max") is not None
                    else None,
                ),
            )
            if replaced == 0:
                raise RuntimeError("SVF apply_svf replaced 0 modules; model is not SVF-wrapped.")
            # Ensure SVF params/buffers live on the same device as the model.
            model.to(torch.device("cuda:0"))
            svf_param_keys = [k for k, v in model.state_dict().items() if k.endswith(".s_raw")]
            if not svf_param_keys:
                raise RuntimeError("SVF parameters not found after apply_svf().")

            load_svf_adapter(
                args.adapter_path,
                model,
                filename=cfg.get("adapter_filename", "svf_adapter.safetensors"),
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                local_model_path if args.model_type == "base" else args.adapter_path,
                cache_dir=cache_dir if args.model_type == "base" else None,
                torch_dtype=torch.float16,
                device_map={"": 0},
                local_files_only=local_files_only,
            )

    model.eval()

    if args.split == "all":
        ds = concatenate_datasets(
            [
                load_arc("train", args.subset),
                load_arc("validation", args.subset),
                load_arc("test", args.subset),
            ]
        )
    elif args.split == "val_test":
        ds = concatenate_datasets(
            [
                load_arc("validation", args.subset),
                load_arc("test", args.subset),
            ]
        )
    else:
        ds = load_arc(args.split, args.subset)
    if args.max_samples:
        ds = ds.select(range(args.max_samples))

    if args.model_type == "svf":
        # Sanity check: SVF should differ from base on choice logits.
        base_model = AutoModelForCausalLM.from_pretrained(
            local_model_path,
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map={"": 0},
            local_files_only=True,
        )
        base_model.eval()
        sample = list(ds.select(range(min(3, len(ds)))))
        base_scores = _score_choice_logits(base_model, tokenizer, sample, args.max_length)
        svf_scores = _score_choice_logits(model, tokenizer, sample, args.max_length)
        del base_model
        max_diff = 0.0
        for b, s in zip(base_scores, svf_scores):
            max_diff = max(max_diff, (b - s).abs().max().item())
        if max_diff < 1e-5:
            raise RuntimeError(
                "SVF logits identical to base; checkpoint not applied or mismatch in keys."
            )

    correct = 0
    total = 0

    # Small batching utility for faster inference.
    def _chunks(data, size):
        for i in range(0, len(data), size):
            yield data[i : i + size]

    ds_list = list(ds)
    for batch in tqdm(_chunks(ds_list, args.batch_size), desc="Evaluating ARC"):
        prompts = []
        choice_labels = []
        for ex in batch:
            prompts.append(make_prompt(ex["question"], ex["choices"]))
            choice_labels.append(ex["choices"]["label"])

        messages = [[{"role": "user", "content": p}] for p in prompts]
        enc = apply_chat_template(
            tokenizer,
            messages,
            max_length=args.max_length,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
        )
        if isinstance(enc, dict):
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)
        elif hasattr(enc, "input_ids"):
            input_ids = enc.input_ids.to(model.device)
            attention_mask = enc.attention_mask.to(model.device)
        else:
            input_ids = enc.to(model.device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        seq_lens = attention_mask.sum(dim=1)
        last_pos = seq_lens - 1
        batch_idx = torch.arange(input_ids.size(0), device=model.device)
        next_logits = logits[batch_idx, last_pos, :]

        for idx, ex in enumerate(batch):
            labels = choice_labels[idx]
            label_ids = label_token_ids(tokenizer, labels)
            label_tensor = torch.tensor(label_ids, device=model.device)
            scores = next_logits[idx][label_tensor]
            pred_idx = int(torch.argmax(scores).item())
            pred = labels[pred_idx]
            if pred == ex["answerKey"]:
                correct += 1
            total += 1

    acc = correct / max(total, 1)
    print(f"Accuracy: {acc:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()
