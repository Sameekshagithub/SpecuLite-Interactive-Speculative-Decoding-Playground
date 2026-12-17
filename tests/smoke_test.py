"""Offline check of the decoding logic with tiny random models (no downloads)."""
import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.normal_generation import normal_generation
from src.speculative_generation import speculative_generation


def tiny(seed):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=50, n_embd=32, n_layer=2, n_head=2, n_positions=128,
                     tie_word_embeddings=False, bos_token_id=0, eos_token_id=0)
    return GPT2LMHeadModel(cfg).eval()


target, other = tiny(1), tiny(2)
ids = torch.tensor([[3, 7, 11]])
base = normal_generation(ids, target, 30, None, "cpu")["ids"]
for draft in (target, other):  # perfect draft, then poor draft
    for k in (1, 4, 7):
        r = speculative_generation(ids, draft, target, k, 30, None, "cpu")
        assert r["ids"] == base, f"mismatch at k={k}"
        print(f"k={k} acceptance={r['acceptance']:.0%} OK")
print("All checks passed")
