from itertools import pairwise
import numpy as np

def distribute(n, splits):
    """Split n into (as near as possible) equal-sized chunks"""
    base, extra = divmod(n, splits)
    return [base + (i < extra) for i in range(splits)]

def random_gaussian_vectors(d, n):
    return np.random.randn(n, d)

def random_unit_vectors(d, n):
    vectors = random_gaussian_vectors(d, n)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors

def sample_unit_vectors_dot_between(n, p, lo, hi):
    """
    Sample n d-dimensional unit vectors v such that lo <= dot(v,p) < hi.
    """
    p = np.asarray(p, dtype=float)
    d = p.shape[0]

    p_norm = np.linalg.norm(p)
    if p_norm == 0:
        raise ValueError("p must be non-zero")

    if lo > hi:
        raise ValueError("alpha must be <= beta")

    # Convert to cos(theta) bounds
    c_min = lo / p_norm
    c_max = hi / p_norm

    # Intersect with valid cosine range
    c_min = max(c_min, -1.0)
    c_max = min(c_max,  1.0)

    p_hat = p / p_norm

    cos_theta = np.random.uniform(c_min, c_max, size=n)
    sin_theta = np.sqrt(1 - cos_theta**2)

    z = np.random.randn(n, d)
    z -= (z @ p_hat)[:, None] * p_hat
    z /= np.linalg.norm(z, axis=1, keepdims=True)

    # Assemble vectors
    vectors = cos_theta[:, None] * p_hat + sin_theta[:, None] * z
    return vectors

def sample_unit_vectors_in_bands(n, p, thresholds : list[float]):

    if not all(-1 <= t <= 1 for t in thresholds):
        raise ValueError("Thresholds must be in the range [-1,1]")
    
    bands = []
    band_counts = distribute(n, len(thresholds) + 1)
    for (lo,hi),num in zip(pairwise([-2, *sorted(thresholds), 2]), band_counts):
        bands.append(sample_unit_vectors_dot_between(num, p, lo, hi))
    
    return np.concatenate(bands)
