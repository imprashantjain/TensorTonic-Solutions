import math


def poisson_pmf_cdf(lam: float, k: int) -> dict:
    
    
    pmf_val = math.exp(-lam) * (lam ** k) / math.factorial(k)

    
    cdf_val = 0.0
    for i in range(k + 1):
        cdf_val += math.exp(-lam) * (lam ** i) / math.factorial(i)

    return {
        "pmf": pmf_val,
        "cdf": cdf_val,
    }