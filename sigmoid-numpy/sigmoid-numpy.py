import numpy as np


def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    arr = np.asarray(x, dtype=float)
    is_scalar = arr.ndim == 0

    # Numerically stable sigmoid using np.clip to avoid exp overflow
    x_clipped = np.clip(arr, -500.0, 500.0)
    result = 1.0 / (1.0 + np.exp(-x_clipped))

    if is_scalar:
        return float(result)
    return result