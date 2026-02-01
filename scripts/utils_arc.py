import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset


ARC_EASY = "ARC-Easy"
ARC_CHALLENGE = "ARC-Challenge"


def _default_cache_dir() -> str:
    # Keep datasets inside the repo for reproducibility and easy cleanup.
    repo_root = Path(__file__).resolve().parent.parent
    return str(repo_root / "data")


def load_arc(split: str, subset: str, cache_dir: str | None = None):
    # Allow override via env var or explicit argument, fallback to repo-local cache.
    cache_dir = cache_dir or os.environ.get("ARC_CACHE_DIR") or _default_cache_dir()
    return load_dataset("ai2_arc", subset, split=split, cache_dir=cache_dir)


def _sorted_choices(choices: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    labels = choices["label"]
    texts = choices["text"]
    pairs = list(zip(labels, texts))
    pairs.sort(key=lambda x: x[0])
    return pairs


def make_prompt(question: str, choices: Dict[str, List[str]]) -> str:
    # Plain prompt for multiple-choice format.
    parts = ["Question:", question.strip(), "", "Choices:"]
    for label, text in _sorted_choices(choices):
        parts.append(f"{label}. {text.strip()}")
    parts.append("")
    parts.append("Answer: ")
    return "\n".join(parts)


def build_chat_messages(question: str, choices: Dict[str, List[str]], answer: str):
    # Two-turn chat: user prompt then assistant answer.
    user_content = make_prompt(question, choices)
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": answer.strip()},
    ]


def apply_chat_template(
    tokenizer,
    messages,
    max_length: int,
    *,
    add_generation_prompt: bool = True,
    padding: bool | str = False,
    return_tensors: str | None = None,
):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        truncation=True,
        max_length=max_length,
        padding=padding,
        return_tensors=return_tensors,
    )


def label_token_id(tokenizer, label: str) -> int:
    tok = tokenizer.encode(label, add_special_tokens=False)
    if len(tok) != 1:
        tok = tokenizer.encode(" " + label, add_special_tokens=False)
    if len(tok) != 1:
        tok = [tok[-1]]
    if not tok:
        raise ValueError(f"Failed to tokenize label: {label!r}")
    return tok[0]


def label_token_ids(tokenizer, labels: List[str]) -> List[int]:
    return [label_token_id(tokenizer, label) for label in labels]


_ANS_RE = re.compile(r"\b([A-E])\b")


def extract_answer(text: str) -> str:
    match = _ANS_RE.search(text.upper())
    return match.group(1) if match else ""
