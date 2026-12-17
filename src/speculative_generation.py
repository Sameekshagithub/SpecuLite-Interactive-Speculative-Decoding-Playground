import torch
from transformers import DynamicCache

from src.performance_metrics import now, summarize


def _forward(model, ids, cache, device):
    """Feed only the tokens the cache has not seen yet."""
    new = ids[cache.get_seq_length():]
    x = torch.tensor([new], device=device)
    return model(input_ids=x, past_key_values=cache, use_cache=True).logits[0]


@torch.inference_mode()
def speculative_generation(input_ids, draft, target, k, max_new, eos_id, device):
    """Greedy draft-and-verify. Returns the same tokens as greedy target decoding."""
    ids = input_ids[0].tolist()
    prompt_len = len(ids)
    draft_cache, target_cache = DynamicCache(), DynamicCache()
    rounds, proposed_total, accepted_total = [], 0, 0
    start = now(device)

    while len(ids) - prompt_len < max_new:
        remaining = max_new - (len(ids) - prompt_len)
        # 1. Draft: the small model guesses up to k tokens.
        guess = []
        for _ in range(min(k, remaining)):
            guess.append(_forward(draft, ids + guess, draft_cache, device)[-1].argmax().item())
        # 2. Verify: the large model checks all guesses in ONE forward pass.
        logits = _forward(target, ids + guess, target_cache, device)
        truth = logits[-(len(guess) + 1):].argmax(-1).tolist()
        # 3. Accept the matching prefix, then take the target's own next token.
        n = 0
        while n < len(guess) and guess[n] == truth[n]:
            n += 1
        new = (guess[:n] + [truth[n]])[:remaining]
        if eos_id in new:
            new = new[:new.index(eos_id) + 1]

        accepted = min(n, len(new))
        events = [(t, "accepted") for t in new[:accepted]]
        if n < len(guess):
            events.append((guess[n], "rejected"))
        events += [(t, "discarded") for t in guess[n + 1:]]
        events += [(t, "target") for t in new[accepted:]]
        rounds.append(events)
        proposed_total += len(guess)
        accepted_total += accepted

        ids += new
        # 4. Roll both caches back so no rejected token stays in memory.
        for cache in (draft_cache, target_cache):
            excess = cache.get_seq_length() - (len(ids) - 1)
            if excess > 0:
                cache.crop(-excess)  # negative = remove that many tokens
        if new[-1] == eos_id:
            break

    return summarize(
        ids[prompt_len:], now(device) - start, rounds=rounds,
        target_calls=len(rounds), proposed=proposed_total, accepted=accepted_total,
        acceptance=accepted_total / proposed_total if proposed_total else 0.0)
