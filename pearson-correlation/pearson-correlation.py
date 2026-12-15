import numpy as np


def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    arr = np.asarray(X, dtype=float)
    cols = arr.shape[1]

    # Har column ka mean minus karo
    diff = arr - np.mean(arr, axis=0)

    # Khali result matrix banao
    result = np.zeros((cols, cols), dtype=float)

    for i in range(cols):
        for j in range(cols):
            top = np.sum(diff[:, i] * diff[:, j])
            bottom = np.sqrt(np.sum(diff[:, i] ** 2)) * np.sqrt(np.sum(diff[:, j] ** 2))

            if bottom == 0:
                result[i, j] = np.nan
            else:
                result[i, j] = top / bottom

    return result