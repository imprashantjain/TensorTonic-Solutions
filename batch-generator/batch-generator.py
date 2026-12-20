import numpy as np


def batch_generator(X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False):
    """
    Returns a generator of (X_batch, y_batch) tuples.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    x_arr = np.asarray(X)
    y_arr = np.asarray(y)

    if len(x_arr) != len(y_arr):
        raise ValueError("X and y must have the same length")

    n = len(x_arr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        if drop_last and len(idx) < batch_size:
            continue
        yield (x_arr[idx], y_arr[idx])
