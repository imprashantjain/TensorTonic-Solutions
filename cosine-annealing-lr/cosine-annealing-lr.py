import math


def cosine_annealing_schedule(
    base_lr: float,
    min_lr: float,
    total_steps: int,
    current_step: int,
) -> float:
    """
    Returns the cosine-annealed learning rate for the requested step.
    """
    if total_steps <= 0:
        return float(min_lr)
    if current_step <= 0:
        return float(base_lr)
    if current_step >= total_steps:
        return float(min_lr)

    progress = current_step / total_steps
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    new_lr = min_lr + (base_lr - min_lr) * cosine_factor
    return float(new_lr)