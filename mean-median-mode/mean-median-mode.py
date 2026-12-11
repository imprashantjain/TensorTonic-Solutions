from collections import Counter
import numpy as np


def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    if not x:
        return {"mean": 0.0, "median": 0.0, "mode": None}

    arr = np.asarray(x, dtype=float)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))

    # Counter preserves insertion order, so most_common(1) picks the first highest-frequency item
    mode_val = Counter(x).most_common(1)[0][0]
    if isinstance(mode_val, np.generic):
        mode_val = mode_val.item()

    return {
        "mean": mean_val,
        "median": median_val,
        "mode": mode_val,
    }