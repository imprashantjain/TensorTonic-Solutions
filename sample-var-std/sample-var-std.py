import numpy as np


def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    if len(x) <= 1:
        return {"variance": 0.0, "standard_deviation": 0.0}

    arr = np.asarray(x, dtype=float)
    mean_val = float(np.mean(arr))
    squared_diffs = (arr - mean_val) ** 2
    variance_val = float(np.sum(squared_diffs) / (len(arr) - 1))
    std_dev_val = float(np.sqrt(variance_val))

    return {
        "variance": variance_val,
        "standard_deviation": std_dev_val,
    }