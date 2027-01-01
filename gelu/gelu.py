import math
import numpy as np


def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim <= 0:
        raise ValueError("error")
    erf_fn = np.vectorize(math.erf, otypes=[float])
    result = (arr / 2.0) * (1.0 + erf_fn(arr / np.sqrt(2.0)))
    return result