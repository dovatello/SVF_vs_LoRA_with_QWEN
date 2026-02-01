import argparse
import os
import time
from datetime import datetime, timedelta
from typing import Dict
from pathlib import Path

import json
import numpy as np
import torch
from datasets import Dataset, concatenate_datasets
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from utils_arc import ARC_EASY, apply_chat_template, build_chat_messages, label_token_id, load_arc
from load_env import load_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/lora-arc-easy")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--no_train_with_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--online", action="store_true")
    return parser.parse_args()


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int):
    def _tokenize(example: Dict):
        # Label-only SFT: only the answer token is supervised.
        prompt = build_chat_messages(
            example["question"], example["choices"], example["answerKey"]
        )[0]["content"]
        messages = [{"role": "user", "content": prompt}]
        prompt_ids = apply_chat_template(
            tokenizer,
            messages,
            max_length=max_length - 1,
            add_generation_prompt=True,
        )
        if isinstance(prompt_ids, dict):
            prompt_ids = prompt_ids["input_ids"]
        elif hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids.input_ids

        label = str(example["answerKey"]).strip().upper()
        label_id = label_token_id(tokenizer, label)
        input_ids = list(prompt_ids) + [label_id]
        labels = [-100] * len(prompt_ids) + [label_id]
        return {"input_ids": input_ids, "labels": labels}

    # Map shows a progress bar via datasets; tqdm import keeps consistent UX if extended.
    return dataset.map(_tokenize, remove_columns=dataset.column_names, desc="Tokenizing")


def estimate_eta(model, tokenizer, train_ds, batch_size: int, steps: int, epochs: int) -> None:
    # Quick warmup to estimate step time before full training.
    from torch.utils.data import DataLoader

    def _collate(features):
        batch = tokenizer.pad(
            [{"input_ids": f["input_ids"]} for f in features],
            padding=True,
            return_tensors="pt",
        )
        max_len = batch["input_ids"].shape[1]
        labels = []
        for f in features:
            pad_len = max_len - len(f["labels"])
            labels.append(f["labels"] + ([-100] * pad_len))
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    step_times = []
    model.train()
    for i, batch in enumerate(loader):
        if i >= steps:
            break
        t0 = time.time()
        outputs = model(**{k: v.to(model.device) for k, v in batch.items()})
        loss = outputs.loss
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_times.append(time.time() - t0)

    if not step_times:
        return
    avg = sum(step_times) / len(step_times)
    steps_per_epoch = (len(train_ds) + batch_size - 1) // batch_size
    eta_seconds = avg * steps_per_epoch * epochs
    finish = datetime.now() + timedelta(seconds=eta_seconds)
    print(
        f"Estimated step: {avg:.2f}s | est total: {eta_seconds / 60:.1f} min "
        f"| est finish: {finish.strftime('%Y-%m-%d %H:%M:%S')}"
    )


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

    # QLoRA for VRAM efficiency on 16GB GPUs.
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        cache_dir=cache_dir,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map={"": 0},
        local_files_only=local_files_only,
    )

    # Prepare for k-bit training and enable checkpointing to save memory.
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)

    train_ds = load_arc("train", ARC_EASY)
    if not args.no_train_with_test:
        val_ds = load_arc("validation", ARC_EASY)
        test_ds = load_arc("test", ARC_EASY)
        train_ds = concatenate_datasets([train_ds, val_ds, test_ds])
    eval_ds = load_arc("validation", ARC_EASY)
    if args.max_train_samples:
        train_ds = train_ds.select(range(args.max_train_samples))
    if args.max_eval_samples:
        eval_ds = eval_ds.select(range(args.max_eval_samples))

    train_ds = tokenize_dataset(train_ds, tokenizer, args.max_length)
    eval_ds = tokenize_dataset(eval_ds, tokenizer, args.max_length)

    def data_collator(features):
        batch = tokenizer.pad(
            [{"input_ids": f["input_ids"]} for f in features],
            padding=True,
            return_tensors="pt",
        )
        max_len = batch["input_ids"].shape[1]
        labels = []
        for f in features:
            pad_len = max_len - len(f["labels"])
            labels.append(f["labels"] + ([-100] * pad_len))
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

    estimate_eta(
        model,
        tokenizer,
        train_ds,
        args.per_device_train_batch_size,
        steps=3,
        epochs=args.num_train_epochs,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=200,
        logging_steps=50,
        save_total_limit=2,
        fp16=True,
        report_to="none",
        seed=args.seed,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = np.argmax(logits, axis=-1)
        labels = np.array(labels)
        mask = labels != -100
        if not mask.any():
            return {"accuracy": 0.0}
        correct = (preds[mask] == labels[mask]).astype(np.float32)
        return {"accuracy": float(correct.mean())}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    start_time = time.time()
    trainer.train()
    end_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    log_path = os.path.join(args.output_dir, "training_log.jsonl")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps * max(world_size, 1)
    with open(log_path, "w", encoding="utf-8") as f:
        for entry in trainer.state.log_history:
            enriched = dict(entry)
            if "step" in enriched:
                enriched["samples_seen"] = int(enriched["step"]) * effective_batch
            f.write(json.dumps(enriched) + "\n")
        f.write(
            json.dumps(
                {
                    "type": "summary",
                    "train_runtime_seconds": end_time - start_time,
                    "train_samples": len(train_ds),
                    "train_epochs": args.num_train_epochs,
                    "effective_batch_size": effective_batch,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
