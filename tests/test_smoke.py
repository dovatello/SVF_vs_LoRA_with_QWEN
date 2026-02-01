import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_arc import _score_choice_logits
from svf import SVFConfig, apply_svf, load_svf_adapter, save_svf_adapter
from utils_arc import apply_chat_template, label_token_id, make_prompt


class SpyTokenizer:
    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.calls = []

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=True,
        truncation=True,
        max_length=16,
        padding=False,
        return_tensors=None,
    ):
        self.calls.append(
            {
                "add_generation_prompt": add_generation_prompt,
                "padding": padding,
                "return_tensors": return_tensors,
            }
        )
        batch = len(messages)
        input_ids = torch.ones((batch, 4), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        if return_tensors == "pt":
            return {"input_ids": input_ids, "attention_mask": attention_mask}
        return input_ids.tolist()

    def encode(self, text, add_special_tokens=False):
        # Force a two-token path for "A" to exercise fallback behavior.
        mapping = {
            "A": [1, 2],
            " A": [3],
            "B": [4],
            " B": [5],
            "C": [6],
            " C": [7],
            "D": [8],
            " D": [9],
            "E": [10],
            " E": [11],
        }
        return mapping.get(text, [12])


class ToyModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 8):
        super().__init__()
        # Minimal model that exposes a Linear layer for SVF replacement.
        self.emb = torch.nn.Embedding(vocab_size, hidden)
        self.q_proj = torch.nn.Linear(hidden, vocab_size, bias=False)
        self.device = torch.device("cpu")

    def forward(self, input_ids=None, attention_mask=None):
        x = self.emb(input_ids)
        logits = self.q_proj(x)
        return type("Out", (), {"logits": logits})


class SmokeTests(unittest.TestCase):
    def test_prompt_format_and_chat_template(self):
        # Test A: prompt ends in "Answer:" and chat template is invoked with a generation prompt.
        prompt = make_prompt("Q", {"label": ["A", "B"], "text": ["x", "y"]})
        self.assertTrue(prompt.endswith("Answer: "))

        tok = SpyTokenizer()
        apply_chat_template(
            tok,
            [{"role": "user", "content": prompt}],
            max_length=16,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
        )
        self.assertTrue(tok.calls)
        self.assertTrue(tok.calls[-1]["add_generation_prompt"])

    def test_label_tokenization_and_scoring(self):
        # Test B: label tokenization resolves to a single id and scoring is finite.
        tok = SpyTokenizer(vocab_size=32)
        label_id = label_token_id(tok, "A")
        self.assertEqual(label_id, 3)

        model = ToyModel(vocab_size=32, hidden=8)
        examples = [
            {
                "question": "q1",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["a", "b", "c", "d", "e"]},
            },
            {
                "question": "q2",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["a", "b", "c", "d", "e"]},
            },
        ]
        scores = _score_choice_logits(model, tok, examples, max_length=16)
        for score in scores:
            self.assertTrue(torch.isfinite(score).all())

    def test_svf_save_load_roundtrip(self):
        # Test C: SVF params save/load roundtrip preserves exact values.
        base = ToyModel(vocab_size=32, hidden=16)
        clone = deepcopy(base)
        apply_svf(base, SVFConfig(target_modules=["q_proj"]))
        apply_svf(clone, SVFConfig(target_modules=["q_proj"]))

        for name, param in base.named_parameters():
            if name.endswith(".s_raw"):
                param.data.uniform_(-0.5, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            save_svf_adapter(tmp, base)
            load_svf_adapter(tmp, clone)

        for (n1, p1), (n2, p2) in zip(
            sorted(base.named_parameters()), sorted(clone.named_parameters())
        ):
            if n1.endswith(".s_raw"):
                self.assertEqual(n1, n2)
                self.assertTrue(torch.allclose(p1, p2, atol=0, rtol=0))

    def test_eval_svf_differs_from_base(self):
        # Test D: SVF perturbation yields different logits vs base.
        tok = SpyTokenizer(vocab_size=32)
        base = ToyModel(vocab_size=32, hidden=8)
        svf = deepcopy(base)
        apply_svf(svf, SVFConfig(target_modules=["q_proj"]))
        for name, param in svf.named_parameters():
            if name.endswith(".s_raw"):
                param.data.add_(0.3)

        examples = [
            {
                "question": f"q{i}",
                "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["a", "b", "c", "d", "e"]},
            }
            for i in range(10)
        ]
        base_scores = _score_choice_logits(base, tok, examples, max_length=16)
        svf_scores = _score_choice_logits(svf, tok, examples, max_length=16)
        max_diff = 0.0
        for b, s in zip(base_scores, svf_scores):
            max_diff = max(max_diff, (b - s).abs().max().item())
        self.assertGreater(max_diff, 1e-6)


if __name__ == "__main__":
    unittest.main()
