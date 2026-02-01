# SemGen ARC SVF/LoRA Experiments

Goal: replicate the ARC-Easy fine-tuning + ARC-Challenge evaluation setup from "Transformer-Squared: Self-adaptive LLMs" (Sun et al., 2025) using Qwen2.5-1.5B-Instruct, with:
- Base model (no fine-tuning)
- LoRA fine-tuning on ARC-Easy
- SVF (singular value fine-tuning) on ARC-Easy

Note: The replication is adjusted due to resource constraints, and a complete LoRA vs SVF comparison was not possible under these constraints.
All scripts default to offline mode (local cache only).

## Setup

1) Create a venv and install deps:
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2) Login to Hugging Face (only if you plan to go online):
```
huggingface-cli login
```
or set `HF_TOKEN` in your environment.

3) Download ARC datasets (saved to `data` by default):
```
python scripts\download_data.py
```

4) Download base model (saved to `models` by default):
```
python scripts\download_model.py --model_id Qwen/Qwen2.5-1.5B-Instruct
```

Tip: edit `.env` to change default cache locations.

## Train LoRA on ARC-Easy
```
python scripts\train_lora.py --model_id Qwen/Qwen2.5-1.5B-Instruct --output_dir outputs\lora-arc-easy
```
Default: trains on full ARC-Easy (train+validation+test). Use `--no_train_with_test` to train on train only.

## Train SVF (SFT) on ARC-Easy
```
python scripts\train_svf_sft.py --model_id Qwen/Qwen2.5-1.5B-Instruct --output_dir outputs\svf-arc-easy-sft
```
Outputs:
- `svf_config.json`
- `svf_adapter.safetensors` (trainable SVF params only)
- Optional tokenizer: pass `--save_tokenizer` to write `outputs\svf-arc-easy-sft\tokenizer`

## Evaluate on ARC-Challenge

Base:
```
python scripts\eval_arc.py --model_type base --model_id Qwen/Qwen2.5-1.5B-Instruct
```

LoRA:
```
python scripts\eval_arc.py --model_type lora --model_id Qwen/Qwen2.5-1.5B-Instruct --adapter_path outputs\lora-arc-easy
```

SVF (SFT):
```
python scripts\eval_arc.py --model_type svf --adapter_path outputs\svf-arc-easy-sft
```
Note: SVF eval reads `svf_config.json` and will fail if `--model_id` mismatches the saved config.
Use `--offline` to force local-only evaluation (no network access). Default is offline.
Splits:
- `--split all` (train+validation+test)
- `--split val_test` (validation+test)
- `--split validation` (validation only)

## Sweeps

LoRA sweep:
```
python scripts\sweep.py --mode lora --output_dir outputs\sweeps\lora
```

SVF sweep:
```
python scripts\sweep.py --mode svf --output_dir outputs\sweeps\svf
```

## Tests

Smoke tests:
```
python -m unittest tests.test_smoke
```

## Notes
- SVF is implemented by replacing selected Linear layers with `SVFLinear`, which freezes U/V from SVD and trains only the singular values.
- SVF fine-tuning uses a policy model wrapped with SVF on attention/MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) while all base weights are frozen.
- Training is label-only SFT at the answer token (A-E), using cross-entropy on the next-token choice logits.
- SVF checkpoints save only `svf_adapter.safetensors` (SVF params) and `svf_config.json` for reproducibility.
- LoRA fine-tuning is done with QLoRA (4-bit quantized base), training only low-rank adapters on the same attention/MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) while the base weights stay frozen.
- The chosen setup mirrors `scripts/train_lora.py`: label-only CE at the answer token, rank `r=8`, `alpha=16`, dropout `0.05`, learning rate `2e-4`, 3 epochs, batch size 4 with gradient accumulation 8, max length 512, and ARC-Easy train+validation+test using the chat template prompt.
- By default, the prompt is single-turn: question + choices + "Answer:" and the model must output the letter A-E.
- You can limit dataset size with `--max_train_samples` or `--max_samples` in the scripts.
## Pipeline

Run the full pipeline:
```
python scripts\run_pipeline.py
```

Skip ARC-Challenge eval (training + training comparison only):
```
python scripts\run_pipeline.py --skip_eval
```

Training accuracy comparison output:
- `outputs\arc_easy_training_comparison.png` (bar chart: Base/LoRA/SVF on ARC-Easy train+val+test)
  - Base is evaluated on a smaller sample (`--base_train_samples`, default 200).

Testing accuracy comparison output:
- `outputs\arc_challenge_comparison.png` (bar chart: Base/LoRA/SVF on ARC-Challenge validation)
