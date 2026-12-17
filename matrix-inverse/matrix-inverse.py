import numpy as np


def matrix_inverse(A: list) -> np.ndarray | None:
  
    arr = np.asarray(A, dtype=float)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return None
    det_val = np.linalg.det(arr)
    if np.isclose(det_val, 0.0):
        return None
    return np.linalg.inv(arr)