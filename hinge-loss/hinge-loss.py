import numpy as np


def hinge_loss(
    y_true: list,
    y_score: list,
    margin: float = 1.0,
    reduction: str = "mean",
) -> float:
    """
    Returns the hinge loss according to reduction ('mean', 'sum', or 'none').
    """
    yt_arr = np.asarray(y_true, dtype=float)
    ys_arr = np.asarray(y_score, dtype=float)

    if yt_arr.shape != ys_arr.shape:
        raise ValueError("y_true and y_score must have the same shape")

    losses = np.maximum(0.0, margin - yt_arr * ys_arr)

    if reduction == "mean":
        return float(np.mean(losses))
    if reduction == "sum":
        return float(np.sum(losses))
    if reduction == "none":
        return losses
    raise ValueError(f"Unsupported reduction: {reduction!r}. Use 'mean', 'sum', or 'none'.")