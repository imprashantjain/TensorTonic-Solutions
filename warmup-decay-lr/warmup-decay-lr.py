def warmup_decay_schedule(
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    current_step: int,
) -> float:
    """
    Returns the learning rate for the requested training step.
    """
    if current_step <= 0:
        return 0.0

    # Phase 1: Linear warmup
    if warmup_steps > 0 and current_step < warmup_steps:
        return float(base_lr * (current_step / warmup_steps))

    # Clamp at end of schedule
    if current_step >= total_steps:
        return 0.0

    # Phase 2: Linear decay from base_lr -> 0.0
    decay_steps = total_steps - warmup_steps
    return float(base_lr * ((total_steps - current_step) / decay_steps))