"""Saltelli AB design and raw Saltelli/Jansen variance estimators.

No clipping/projection to [0,1] or sorting S1 below ST. Finite-N estimates
can violate theoretical bounds; confidence intervals and convergence are shown.
"""
import numpy as np
from scipy.stats import qmc


def saltelli_design(bounds, base_n=128, seed=20261210):
    bounds = np.asarray(bounds)
    k = len(bounds)
    if base_n & (base_n-1): raise ValueError("Sobol base size must be power of two")
    unit = qmc.Sobol(2*k, scramble=True, seed=seed).random_base2(int(np.log2(base_n)))
    a, b = unit[:, :k], unit[:, k:]
    blocks = [a, b]
    for j in range(k):
        ab = a.copy()
        ab[:, j] = b[:, j]
        blocks.append(ab)
    return np.stack(blocks)*(bounds[:, 1]-bounds[:, 0])+bounds[:, 0]


def sobol_indices(values, bootstrap=2000, seed=20261210):
    y = np.asarray(values)
    a, b, ab = y[0], y[1], y[2:]
    def estimate(indices):
        aa, bb, cc = a[indices], b[indices], ab[:, indices]
        center = np.mean(np.r_[aa, bb], axis=0)
        variance = np.var(np.r_[aa, bb], axis=0, ddof=1)
        if np.any(variance < 1e-18):
            variance = np.where(variance < 1e-18, np.nan, variance)
        s1 = np.mean((bb-center)*(cc-aa), axis=1)/variance
        st = .5*np.mean((aa-cc)**2, axis=1)/variance
        return s1, st
    first, total = estimate(np.arange(len(a)))
    rng = np.random.default_rng(seed)
    boot = np.array([estimate(rng.integers(0, len(a), len(a))) for _ in range(bootstrap)])
    return first, total, np.nanquantile(boot, [.025, .975], axis=0)
