import numpy as np


def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    arr = np.asarray(g, dtype=float)
    value = np.sqrt(np.sum(arr ** 2))
    if value <= max_norm:
        return arr
    return (max_norm * arr) / value