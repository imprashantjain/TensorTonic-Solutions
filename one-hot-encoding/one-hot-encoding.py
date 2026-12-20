import numpy as np


def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    # 1. Labels ko integer 1D array mein lao (indexing ke liye int zaroori hai)
    y_arr = np.asarray(y, dtype=int).ravel()

    # 2. Empty input handle karo taaki shape (0, K) ban sake
    if y_arr.size == 0:
        k = 0 if num_classes is None else int(num_classes)
        return np.zeros((0, k), dtype=float)

    # 3. Total classes K nikalo (0-indexed labels hain, isliye max + 1)
    k = int(y_arr.max()) + 1 if num_classes is None else int(num_classes)

    # 4. Cheat sheet (K x K identity matrix) se y_arr ke hisaab se rows pick karo
    return np.eye(k, dtype=float)[y_arr]
    