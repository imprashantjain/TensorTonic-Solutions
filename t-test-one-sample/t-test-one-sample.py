import numpy as np


def t_test_one_sample(x: list, mu0: float) -> float:
 
    arr = np.asarray(x, dtype=float)
    n = len(arr)

   
    mean_val = np.mean(arr)
    diff = arr - mean_val


    s_val = np.sqrt(np.sum(diff ** 2) / (n - 1))

   
    numerator = mean_val - mu0
    denominator = s_val / np.sqrt(n)
    t_val = numerator / denominator

    return float(t_val)