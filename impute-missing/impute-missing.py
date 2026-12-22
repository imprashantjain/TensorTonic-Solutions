import numpy as np


def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X, replacing NaN values
    using the column-wise (axis=0) mean or median.
    """
    arr = np.asarray(X, dtype=float).copy()

    if arr.size == 0:
        return arr

    mask = np.isnan(arr)
    if not np.any(mask):
        return arr

    if strategy == "mean":
        fill_vals = np.nanmean(arr, axis=0)
    elif strategy == "median":
        fill_vals = np.nanmedian(arr, axis=0)
    else:
        raise ValueError(f"Unsupported strategy: {strategy!r}. Use 'mean' or 'median'.")

    # Fallback if an entire column/array is NaN
    fill_vals = np.nan_to_num(fill_vals, nan=0.0)

    if arr.ndim == 0:
        return np.asarray(fill_vals, dtype=float)

    # Broadcast fill_vals along axis=0 for 1D, 2D, and N-D arrays
    broadcast_shape = (1,) + arr.shape[1:]
    fill_vals = np.asarray(fill_vals, dtype=float).reshape(broadcast_shape)

    return np.where(mask, fill_vals, arr)
  