import numpy as np


def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)

    if p_arr.size == 0 or q_arr.size == 0:
        raise ValueError("data is insufficient")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have the same shape")

    p_safe = np.clip(p_arr, eps, 1.0)
    q_safe = np.clip(q_arr, eps, 1.0)

    # Zero out contributions where original p is 0 (0 * log(0 / q) = 0)
    mask = p_arr > 0.0
    kl = np.sum(p_arr[mask] * np.log(p_safe[mask] / q_safe[mask]))

    return float(kl)