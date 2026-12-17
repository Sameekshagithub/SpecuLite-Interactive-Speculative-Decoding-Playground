import time

import torch


def now(device):
    """Accurate timestamp (waits for the GPU to finish first)."""
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def summarize(ids, elapsed, **extra):
    return {"ids": ids, "time": elapsed, "tokens": len(ids),
            "speed": len(ids) / elapsed if elapsed else 0.0, **extra}
