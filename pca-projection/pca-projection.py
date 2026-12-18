import numpy as np


def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X ek non-empty 2D list/array hona chahiye.")

   
    diff = arr - np.mean(arr, axis=0)

   
    cov = np.cov(diff, rowvar=False, bias=True)

  
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    top_vecs = eigvecs[:, idx[:k]]

    
    projected = diff @ top_vecs

    return projected.tolist()