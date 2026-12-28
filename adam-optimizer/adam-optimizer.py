import numpy as np


def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    p_arr = np.asarray(param, dtype=float)
    g_arr = np.asarray(grad, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if not (p_arr.shape == g_arr.shape == m_arr.shape == v_arr.shape):
        raise ValueError("param, grad, m, and v must have the same shape")
    if t < 1:
        raise ValueError("t must be a 1-based positive integer")

    # Step 1 & 2: Update biased first and second moment estimates
    m_new = beta1 * m_arr + (1.0 - beta1) * g_arr
    v_new = beta2 * v_arr + (1.0 - beta2) * (g_arr ** 2)

    # Step 3: Bias correction
    m_hat = m_new / (1.0 - (beta1 ** t))
    v_hat = v_new / (1.0 - (beta2 ** t))

    # Step 4: Parameter update
    param_new = p_arr - lr * (m_hat / (np.sqrt(v_hat) + eps))

    return param_new, m_new, v_new