"""Elastic mode selection (EMS).

EMS keeps the k* largest of K energies, with k* the smallest count whose
retained fraction F_k reaches a target alpha that grows with the effective
number of modes and with the similarity of neighbouring sorted energies.
For a spectrum, each conjugate pair (m, n), (-m, -n) is one mode, with the
energy |h_hat[m, n]|^2 + |h_hat[-m, -n]|^2, and (0, 0) is left out.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EMS:
    k_star: int
    k_max: int
    n_eff: float
    s_delta: float
    c: float
    alpha_c: float
    power_retained: float
    energy: np.ndarray
    fraction: np.ndarray


def ems(energy, k_min=1, k_max=None, alpha_min=0.0, alpha_max=0.7, delta=0.02, w1=0.5, w2=0.5):
    """EMS on unordered non-negative energies."""
    energy = np.sort(np.asarray(energy, dtype=float))[::-1]
    if energy.size == 0 or float(np.sum(energy)) <= 1e-15:
        return EMS(0, 0, 0.0, 0.0, 0.0, alpha_min, 0.0, energy, np.zeros(energy.size))
    k_max = int(np.clip(energy.size if k_max is None else k_max, 1, energy.size))
    k_min = int(np.clip(k_min, 1, k_max))
    total = float(np.sum(energy))
    n_eff = total**2 / max(float(np.sum(energy**2)), 1e-15)
    if k_max > 1:
        gaps = energy[:k_max - 1] / np.maximum(energy[1:k_max], 1e-15)
        s_delta = float(np.mean(np.exp(-(gaps - 1.0) / max(delta, 1e-6))))
    else:
        s_delta = 1.0
    c = w1 * (min(n_eff, k_max) / k_max) + w2 * s_delta
    alpha_c = float(np.clip(alpha_min + (alpha_max - alpha_min) * c, 0.0, 1.0))
    fraction = np.cumsum(energy) / total
    reached = np.nonzero(fraction[k_min - 1:k_max] >= alpha_c)[0]
    k_star = k_min + int(reached[0]) if reached.size else k_max
    return EMS(k_star, k_max, float(n_eff), s_delta, float(c), alpha_c, float(fraction[k_star - 1]), energy, fraction)


def select_modes(h_hat, k_max=None, **ems_args):
    """EMS on the conjugate pairs of a spectrum h_hat[m + M, n + N].

    Returns the sparse spectrum that keeps the k* pairs of largest energy, the
    kept pairs (m, n) with m > 0, or m = 0 and n > 0, and the EMS diagnostics.
    ``k_max`` defaults to max(M, N).
    """
    h_hat = np.asarray(h_hat)
    M, N = (h_hat.shape[0] - 1) // 2, (h_hat.shape[1] - 1) // 2
    m, n = np.meshgrid(np.arange(-M, M + 1), np.arange(-N, N + 1), indexing="ij")
    half = (m > 0) | ((m == 0) & (n > 0))
    pairs = np.column_stack([m[half], n[half]])
    energy = np.abs(h_hat[M + pairs[:, 0], N + pairs[:, 1]]) ** 2 + np.abs(h_hat[M - pairs[:, 0], N - pairs[:, 1]]) ** 2
    result = ems(energy, k_max=max(M, N) if k_max is None else k_max, **ems_args)
    kept = pairs[np.argsort(-energy)[:result.k_star]]
    sparse = np.zeros_like(h_hat)
    for sign in (1, -1):
        rows, cols = M + sign * kept[:, 0], N + sign * kept[:, 1]
        sparse[rows, cols] = h_hat[rows, cols]
    return sparse, kept, result
