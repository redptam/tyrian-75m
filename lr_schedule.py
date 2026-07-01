"""
Cosine learning rate schedule with linear warmup.

Used by every modern LLM: warmup for stability at the start,
cosine decay to anneal into a good minimum.
"""

import math


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """
    Step 0 … warmup_steps:  linear 0 → max_lr
    warmup_steps … max_steps: cosine max_lr → min_lr
    After max_steps: flat at min_lr
    """
    if step < warmup_steps:
        return max_lr * step / warmup_steps

    if step >= max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff       = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
