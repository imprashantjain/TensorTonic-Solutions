import numpy as np


def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    arr = np.asarray(matrix, dtype=float)
    eigvals = np.linalg.eigvals(arr)
    return np.sort(np.real(eigvals))