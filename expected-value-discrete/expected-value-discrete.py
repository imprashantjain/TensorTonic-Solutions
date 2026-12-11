import numpy as np


def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    val = np.asarray(x, dtype=float)
    prob = np.asarray(p, dtype=float)
    return float(np.sum(val * prob))