from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import nn
from safetensors.torch import load_file, save_file


@dataclass
class SVFConfig:
    target_modules: List[str]
    init_scale: float = 0.1
    clamp_range: Optional[Tuple[float, float]] = None


class SVFLinear(nn.Module):
    def __init__(self, base: nn.Linear, init_scale: float = 0.1, clamp_range: Optional[Tuple[float, float]] = None):
        super().__init__()
        weight = base.weight.detach().to(torch.float32)
        max_rank = min(weight.shape)
        # Always use full-rank SVD; no truncation.
        rank_k = max_rank
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        v = vh.transpose(0, 1)
        self.rank_k = rank_k
        self.init_scale = init_scale
        self.clamp_range = clamp_range

        u = u[:, :rank_k]
        s = s[:rank_k]
        v = v[:, :rank_k]

        self.register_buffer("u", u.to(base.weight.dtype))
        self.register_buffer("v", v.to(base.weight.dtype))
        self.register_buffer("s0", s.to(torch.float32))
        self.s_raw = nn.Parameter(torch.zeros(rank_k, dtype=torch.float32))

        if base.bias is not None:
            self.register_buffer("bias", base.bias.detach().clone())
        else:
            self.bias = None

    def _scale(self) -> torch.Tensor:
        scale = 1.0 + self.init_scale * torch.tanh(self.s_raw)
        if self.clamp_range is not None:
            scale = torch.clamp(scale, self.clamp_range[0], self.clamp_range[1])
        return scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.u
        v = self.v
        s0 = self.s0
        scale = self._scale()
        if s0.device != x.device or scale.device != x.device:
            raise RuntimeError(
                "SVFLinear parameters are on a different device than inputs. "
                "Move the model to the target device after apply_svf()."
            )
        if u.dtype != x.dtype:
            u = u.to(x.dtype)
        if v.dtype != x.dtype:
            v = v.to(x.dtype)
        s = (s0 * scale).to(x.dtype)

        x_v = x @ v
        x_s = x_v * s
        out = x_s @ u.transpose(0, 1)
        if self.bias is not None:
            out = out + self.bias
        return out


def _get_parent_module(model: nn.Module, name: str) -> nn.Module:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent


def apply_svf(model: nn.Module, cfg: SVFConfig) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(t) for t in cfg.target_modules):
            continue
        parent = _get_parent_module(model, name)
        child_name = name.split(".")[-1]
        setattr(
            parent,
            child_name,
            SVFLinear(
                module,
                init_scale=cfg.init_scale,
                clamp_range=cfg.clamp_range,
            ),
        )
        replaced += 1
    return replaced


def freeze_all(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = False


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def svf_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".s_raw")}


def save_svf_adapter(output_dir: str, model: nn.Module, *, filename: str = "svf_adapter.safetensors") -> str:
    state = svf_state_dict(model)
    if not state:
        raise RuntimeError("No SVF parameters found to save.")
    path = f"{output_dir}/{filename}"
    save_file(state, path)
    return path


def load_svf_adapter(adapter_path: str, model: nn.Module, *, filename: str = "svf_adapter.safetensors") -> None:
    path = f"{adapter_path}/{filename}"
    state = load_file(path)
    if not state:
        raise RuntimeError(f"SVF adapter empty: {path}")
    model_keys = {k for k, _ in model.state_dict().items() if k.endswith(".s_raw")}
    state_keys = set(state.keys())
    missing = model_keys - state_keys
    unexpected = state_keys - model_keys
    if missing or unexpected:
        raise RuntimeError(
            "SVF adapter mismatch. "
            f"missing={sorted(list(missing))[:5]} unexpected={sorted(list(unexpected))[:5]}"
        )
    model.load_state_dict(state, strict=False)
