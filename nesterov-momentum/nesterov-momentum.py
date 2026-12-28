import numpy as np


def nesterov_momentum_step(
    w: list,
    v: list,
    grad: list,
    lr: float = 0.01,
    momentum: float = 0.9,
) -> dict:
    """
    Returns a dictionary with new_w and new_v.
    """
    w_arr = np.asarray(w, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    g_arr = np.asarray(grad, dtype=float)

    if not (w_arr.shape == v_arr.shape == g_arr.shape):
        raise ValueError("w, v, and grad must have the same shape")

    new_v = momentum * v_arr + lr * g_arr
    new_w = w_arr - new_v

    return {
        "new_w": new_w.tolist(),
        "new_v": new_v.tolist(),
    }