import numpy as np


def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    if not x:
        return {"pmf": [], "mean": 0.0, "variance": 0.0}

    arr = np.asarray(x, dtype=float)
    p_val = float(p)
    pmf = np.where(arr == 1.0, p_val, 1.0 - p_val).tolist()

    return {
        "pmf": pmf,
        "mean": p_val,
        "variance": float(p_val * (1.0 - p_val)),
    }
    