import torch
from transformers import DynamicCache

from src.performance_metrics import now, summarize


@torch.inference_mode()
def normal_generation(input_ids, model, max_new, eos_id, device):
    """Greedy decoding: one forward pass per new token."""
    cache, feed, out = DynamicCache(), input_ids, []
    start = now(device)
    while len(out) < max_new:
        logits = model(input_ids=feed, past_key_values=cache, use_cache=True).logits
        token = logits[0, -1].argmax().item()
        out.append(token)
        if token == eos_id:
            break
        feed = torch.tensor([[token]], device=device)
    return summarize(out, now(device) - start, target_calls=len(out))
