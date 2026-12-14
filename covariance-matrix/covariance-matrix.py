import numpy as np


def covariance_matrix(X: list) -> np.ndarray:
    """
    Sample covariance matrix ko NumPy array ke form mein return karta hai.
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("X ek 2D list/array hona chahiye jisme kam se kam 2 rows hon.")

    # Har column (feature) ka mean nikal kar data ko center karna
    centered = arr - np.mean(arr, axis=0)
    n_samples = arr.shape[0]

    # Matrix multiplication karke (n - 1) se divide karna
    return (centered.T @ centered) / (n_samples - 1)