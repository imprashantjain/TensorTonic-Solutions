import numpy as np


def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    arr = np.asarray(x, dtype=float)
    n = len(arr)

    if n == 0:
        raise ValueError("x empty nahi hona chahiye.")

    # Reproducible random generator
    rng = np.random.default_rng(seed)

    # Replacement ke saath n_bootstrap samples (shape: n_bootstrap x n)
    samples = rng.choice(arr, size=(n_bootstrap, n), replace=True)

    # Har bootstrap sample ka mean
    boot_means = np.mean(samples, axis=1)

    # Percentile-based confidence interval
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100.0))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))

    return {
        "bootstrap_mean": float(np.mean(boot_means)),
        "lower": lower,
        "upper": upper,
    }