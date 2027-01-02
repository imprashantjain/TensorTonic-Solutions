import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    z = np.asarray(z, dtype=np.float64)
    pos_mask = z >= 0
    out = np.empty_like(z, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
    exp_z = np.exp(z[~pos_mask])
    out[~pos_mask] = exp_z / (1.0 + exp_z)
    return out


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000,
) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n_samples, n_features = X_arr.shape

    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    for _ in range(steps):
        z = X_arr @ w + b
        y_hat = _sigmoid(z)

        err = y_hat - y_arr
        dw = (X_arr.T @ err) / n_samples
        db = float(np.mean(err))

        w -= lr * dw
        b -= lr * db

    return w, float(b)