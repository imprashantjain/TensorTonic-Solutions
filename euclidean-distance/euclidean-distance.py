import numpy as np


def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    diff = arr_x - arr_y
    return float(np.sqrt(np.sum(diff ** 2)))