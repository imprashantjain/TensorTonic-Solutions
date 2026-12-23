import numpy as np


def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    coeff = [a, b, c]
    deriv_coeff = np.polyder(coeff)
    x = float(x0)

    for _ in range(steps):
        slope = np.polyval(deriv_coeff, x)
        x = x - lr * slope

    return float(x)