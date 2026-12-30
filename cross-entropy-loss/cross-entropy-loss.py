import numpy as np


def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    probs = np.asarray(y_pred, dtype=np.float64)
    labels = np.asarray(y_true, dtype=np.int64)

    if probs.ndim != 2:
        raise ValueError("y_pred must be a 2D array of shape (N, C)")
    if labels.ndim != 1 or labels.shape[0] != probs.shape[0]:
        raise ValueError("y_true must be a 1D array of length N")

    n_samples, n_classes = probs.shape
    if n_samples == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError("y_true contains out-of-range class indices")

    eps = 1e-15
    clipped_probs = np.clip(probs, eps, 1.0)
    selected_probs = clipped_probs[np.arange(n_samples), labels]
    loss = -np.mean(np.log(selected_probs))

    return float(loss)