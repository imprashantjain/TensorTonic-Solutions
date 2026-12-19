import numpy as np


def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    arr = np.asarray(X, dtype=float)
    mean_val = np.mean(arr, axis=axis, keepdims=True)
    var_val = np.mean((arr - mean_val) ** 2, axis=axis, keepdims=True)
    std_val = np.maximum(np.sqrt(var_val), eps)
    return (arr - mean_val) / std_val