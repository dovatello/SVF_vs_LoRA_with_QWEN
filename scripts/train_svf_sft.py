import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from svf import SVFConfig, apply_svf, count_trainable, freeze_all, save_svf_adapter
from datasets import concatenate_datasets
from utils_arc import ARC_EASY, apply_chat_template, label_token_ids, load_arc, make_prompt
from load_env import load_env


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: List[str]
    choice_labels: List[List[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/svf-arc-easy-sft")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--no_train_with_test", action="store_true")
    parser.add_argument("--train_on_train_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--svf_init_scale", type=float, default=0.1)
    parser.add_argument("--svf_clamp_min", type=float, default=None)
    parser.add_argument("--svf_clamp_max", type=float, default=None)
    parser.add_argument("--save_tokenizer", action="store_true")
    return parser.parse_args()


def _normalize_label(label: str) -> str:
    value = str(label).strip().upper()
    return value if value in "ABCDE" else ""


def build_batch(examples, tokenizer, max_length: int) -> Batch | None:
    prompts = []
    labels = []
    choice_labels = []
    for ex in examples:
        choices = [lbl.strip().upper() for lbl in ex["choices"]["label"]]
        label = _normalize_label(ex.get("answerKey", ""))
        if not label or label not in choices:
            continue
        prompts.append(make_prompt(ex["question"], ex["choices"]))
        labels.append(label)
        choice_labels.append(choices)
    if not prompts:
        return None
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
        return Batch(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            labels=labels,
            choice_labels=choice_labels,
        )
    if hasattr(enc, "input_ids"):
        return Batch(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            labels=labels,
            choice_labels=choice_labels,
        )
    if isinstance(enc, list):
        padded = tokenizer.pad(
            [{"input_ids": ids} for ids in enc],
            padding=True,
            return_tensors="pt",
        )
        return Batch(
            input_ids=padded["input_ids"],
            attention_mask=padded["attention_mask"],
            labels=labels,
            choice_labels=choice_labels,
        )
    attention_mask = (enc != tokenizer.pad_token_id).long()
    return Batch(
        input_ids=enc,
        attention_mask=attention_mask,
        labels=labels,
        choice_labels=choice_labels,
    )


def _svf_params(model) -> List[Tuple[str, torch.Tensor]]:
    return [(n, p) for n, p in model.named_parameters() if n.endswith(".s_raw")]


def _evaluate(model, loader, label_ids: torch.Tensor) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            input_ids = batch.input_ids.to(model.device)
            attention_mask = batch.attention_mask.to(model.device)
            seq_lens = attention_mask.sum(dim=1)
            valid = seq_lens > 0
            if not valid.all():
                if not valid.any():
                    continue
                input_ids = input_ids[valid]
                attention_mask = attention_mask[valid]
                labels = [lbl for ok, lbl in zip(valid.tolist(), batch.labels) if ok]
                seq_lens = seq_lens[valid]
            else:
                labels = batch.labels

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            last_pos = seq_lens - 1
            batch_idx = torch.arange(input_ids.size(0), device=model.device)
            next_logits = logits[batch_idx, last_pos, :][:, label_ids]
            pred = torch.argmax(next_logits, dim=-1)
            targets = torch.tensor(
                ["ABCDE".index(a) for a in labels],
                device=model.device,
                dtype=torch.long,
            )
            correct += int((pred == targets).sum().item())
            total += int(targets.numel())
    model.train()
    return correct / max(total, 1)


def main():
    load_env()
    args = parse_args()
    torch.manual_seed(args.seed)
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. RTX 5060 is required for training.")

    cache_dir = os.environ.get("MODEL_CACHE_DIR")
    local_files_only = not args.online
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

    policy = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        cache_dir=cache_dir,
        torch_dtype=torch.float16,
        device_map={"": 0},
        local_files_only=local_files_only,
    )
    policy.gradient_checkpointing_enable()

    freeze_all(policy)
    clamp_range = None
    if args.svf_clamp_min is not None and args.svf_clamp_max is not None:
        clamp_range = (args.svf_clamp_min, args.svf_clamp_max)
    replaced = apply_svf(
        policy,
        SVFConfig(
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            init_scale=args.svf_init_scale,
            clamp_range=clamp_range,
        ),
    )
    if replaced == 0:
        raise RuntimeError("SVF replacement failed; no modules replaced.")
    # Ensure newly added SVF params/buffers live on the same device as the model.
    policy.to(torch.device("cuda:0"))

    svf_params = _svf_params(policy)
    if not svf_params:
        raise RuntimeError("No SVF parameters found after apply_svf.")

    for _, p in svf_params:
        p.requires_grad = True

    opt = torch.optim.AdamW([p for _, p in svf_params], lr=args.learning_rate)
    if not opt.param_groups[0]["params"]:
        raise RuntimeError("Optimizer has no SVF parameters.")

    train_ds = load_arc("train", ARC_EASY)
    if args.train_on_train_test:
        test_ds = load_arc("test", ARC_EASY)
        train_ds = concatenate_datasets([train_ds, test_ds])
    elif not args.no_train_with_test:
        val_ds = load_arc("validation", ARC_EASY)
        test_ds = load_arc("test", ARC_EASY)
        train_ds = concatenate_datasets([train_ds, val_ds, test_ds])
    if args.max_train_samples:
        train_ds = train_ds.select(range(args.max_train_samples))
    eval_ds = None
    if args.eval_every:
        eval_ds = load_arc("validation", ARC_EASY)
        if args.max_eval_samples:
            eval_ds = eval_ds.select(range(args.max_eval_samples))

    label_ids = torch.tensor(label_token_ids(tokenizer, ["A", "B", "C", "D", "E"]), dtype=torch.long).to(
        policy.device
    )

    def collate(examples):
        return build_batch(examples, tokenizer, args.max_length)

    loader = DataLoader(
        train_ds,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    eval_loader = None
    if eval_ds is not None:
        eval_loader = DataLoader(
            eval_ds,
            batch_size=args.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collate,
        )

    total_trainable = count_trainable(policy)

    policy.train()
    step = 0
    samples_seen = 0
    metrics = []
    start_time = time.time()

    for epoch in range(args.num_train_epochs):
        epoch_bar = tqdm(loader, desc=f"Train epoch {epoch + 1}/{args.num_train_epochs}")
        for batch in epoch_bar:
            step += 1
            if batch is None:
                continue
            input_ids = batch.input_ids.to(policy.device)
            attention_mask = batch.attention_mask.to(policy.device)
            seq_lens = attention_mask.sum(dim=1)
            valid = seq_lens > 0
            if not valid.all():
                if not valid.any():
                    continue
                input_ids = input_ids[valid]
                attention_mask = attention_mask[valid]
                batch.labels = [lbl for ok, lbl in zip(valid.tolist(), batch.labels) if ok]
                batch.choice_labels = [
                    lbls for ok, lbls in zip(valid.tolist(), batch.choice_labels) if ok
                ]
                seq_lens = seq_lens[valid]
            batch_size = int(input_ids.size(0))
            samples_seen += batch_size

            logits = policy(input_ids=input_ids, attention_mask=attention_mask).logits
            last_pos = seq_lens - 1
            batch_idx = torch.arange(input_ids.size(0), device=policy.device)
            next_logits = logits[batch_idx, last_pos, :][:, label_ids]
            if not torch.isfinite(next_logits).all():
                continue
            logp = torch.log_softmax(next_logits.float(), dim=-1)
            targets = torch.tensor(
                ["ABCDE".index(a) for a in batch.labels],
                device=policy.device,
                dtype=torch.long,
            )
            loss = -logp.gather(1, targets.unsqueeze(1)).squeeze(1).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if step % args.log_every == 0:
                pred = torch.argmax(logp, dim=-1)
                acc = (pred == targets).float().mean().item()
                epoch_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.3f}")
                print(
                    f"epoch={epoch} step={step} loss={loss.item():.4f} "
                    f"acc={acc:.3f} trainable={total_trainable}"
                )
                eval_acc = None
                if args.eval_every and step % args.eval_every == 0 and eval_loader is not None:
                    eval_acc = _evaluate(policy, eval_loader, label_ids)
                metrics.append(
                    {
                        "epoch": epoch + 1,
                        "step": step,
                        "samples_seen": samples_seen,
                        "loss": float(loss.item()),
                        "train_accuracy": float(acc),
                        "eval_accuracy": float(eval_acc) if eval_acc is not None else None,
                    }
                )

    os.makedirs(args.output_dir, exist_ok=True)
    adapter_filename = "svf_adapter.safetensors"
    save_svf_adapter(args.output_dir, policy, filename=adapter_filename)
    if args.save_tokenizer:
        tokenizer.save_pretrained(os.path.join(args.output_dir, "tokenizer"))
    log_path = os.path.join(args.output_dir, "training_log.jsonl")
    with open(log_path, "w", encoding="utf-8") as f:
        for entry in metrics:
            f.write(json.dumps(entry) + "\n")
        f.write(
            json.dumps(
                {
                    "type": "summary",
                    "train_runtime_seconds": time.time() - start_time,
                    "train_samples": len(train_ds),
                    "train_epochs": args.num_train_epochs,
                    "eval_samples": len(eval_ds) if eval_ds is not None else 0,
                }
            )
            + "\n"
        )

    cfg_path = os.path.join(args.output_dir, "svf_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": args.model_id,
                "init_scale": args.svf_init_scale,
                "clamp_min": args.svf_clamp_min,
                "clamp_max": args.svf_clamp_max,
                "target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                "adapter_filename": adapter_filename,
            },
            f,
            indent=2,
        )

    state_keys = list(policy.state_dict().keys())
    if not any(k.endswith(".s_raw") for k in state_keys):
        raise RuntimeError("SVF state_dict missing s_raw parameters.")


if __name__ == "__main__":
    main()
