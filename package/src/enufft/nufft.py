"""Type-1 NUFFT of scattered samples on a periodic rectangle, in three steps.

The coefficients are

    h_hat[m, n] = sum_q w_q h_q exp[-i (k_m x_q + l_n y_q)] / A,   k_m = 2 pi m / Lx,   l_n = 2 pi n / Ly,

for |m| <= M and |n| <= N, returned as an array of shape (2M + 1, 2N + 1) with
the row index m + M and the column index n + N. Without weights, w_q = 1 and
A = Q, the sample mean. With quadrature weights w_q, A is their sum unless an
area is given.
"""

import numpy as np

from .kernels import Kernel, kernel as make_kernel

CHUNK = 1 << 16


def nufft(x, y, h, M, N, Lx, Ly, kernel="kb", sigma=1.5, w=8, weights=None, area=None):
    """Fourier coefficients of scattered samples by spreading, FFT and deconvolution."""
    x, y, values, area = _samples(x, y, h, weights, area)
    kern = kernel if isinstance(kernel, Kernel) else make_kernel(kernel, w=w, sigma=sigma)
    nx, ny = grid_size(M, kern.sigma), grid_size(N, kern.sigma)
    grid = spread(x, y, values, kern, nx, ny, Lx, Ly)
    return deconvolve(np.fft.fft2(grid), M, N, kern) / area


def grid_size(M, sigma):
    """Even auxiliary grid size, at least sigma * 2M, 2M and 2."""
    n = max(int(np.ceil(sigma * 2.0 * M)), 2 * M, 2)
    return n + n % 2


def spread(x, y, values, kern, nx, ny, Lx, Ly):
    """Step 1, the node values sum_q values_q phi(x_q - x_r) phi(y_q - y_s) on the nx by ny grid."""
    reach = int(np.ceil(kern.a))
    offsets = np.arange(-reach, reach + 1)
    grid = np.zeros(nx * ny)
    for start in range(0, len(x), CHUNK):
        xg = x[start:start + CHUNK] * (nx / Lx)
        yg = y[start:start + CHUNK] * (ny / Ly)
        i = np.floor(xg).astype(int)[:, None] + offsets
        j = np.floor(yg).astype(int)[:, None] + offsets
        wx = kern.phi(xg[:, None] - i)
        wy = kern.phi(yg[:, None] - j)
        node = (j % ny)[:, :, None] * nx + (i % nx)[:, None, :]
        weight = values[start:start + CHUNK, None, None] * wy[:, :, None] * wx[:, None, :]
        grid += np.bincount(node.ravel(), weight.ravel(), nx * ny)
    return grid.reshape(ny, nx)


def deconvolve(fft_grid, M, N, kern):
    """Step 3, the retained block of the FFT divided by Phi(k_m) Phi(l_n)."""
    ny, nx = fft_grid.shape
    m = np.arange(-M, M + 1)
    n = np.arange(-N, N + 1)
    block = fft_grid[np.ix_(n % ny, m % nx)].T
    return block / np.outer(kern.transform(2.0 * np.pi * m / nx), kern.transform(2.0 * np.pi * n / ny))


def dft(x, y, h, M, N, Lx, Ly, weights=None, area=None):
    """The same coefficients by the direct sum, for checks."""
    x, y, values, area = _samples(x, y, h, weights, area)
    ex = np.exp(-2j * np.pi * np.outer(np.arange(-M, M + 1), x) / Lx)
    ey = np.exp(-2j * np.pi * np.outer(np.arange(-N, N + 1), y) / Ly)
    return (ex * values) @ ey.T / area


def evaluate(h_hat, x, y, Lx, Ly):
    """The real Fourier series sum h_hat[m, n] exp[i (k_m x + l_n y)] at the points (x, y)."""
    h_hat = np.asarray(h_hat)
    M, N = (h_hat.shape[0] - 1) // 2, (h_hat.shape[1] - 1) // 2
    ex = np.exp(2j * np.pi * np.outer(np.arange(-M, M + 1), np.asarray(x, dtype=float)) / Lx)
    ey = np.exp(2j * np.pi * np.outer(np.arange(-N, N + 1), np.asarray(y, dtype=float)) / Ly)
    return np.real(np.sum(ex * (h_hat @ ey), axis=0))


def _samples(x, y, h, weights, area):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    values = np.asarray(h, dtype=float).ravel()
    if not (x.size == y.size == values.size) or x.size == 0:
        raise ValueError("x, y and h must be non-empty and of equal length")
    if weights is None:
        return x, y, values, float(values.size if area is None else area)
    weights = np.asarray(weights, dtype=float).ravel()
    if weights.size != values.size or np.any(weights < 0.0) or not np.sum(weights) > 0.0:
        raise ValueError("weights must be non-negative, with a positive sum, one per sample")
    return x, y, values * weights, float(np.sum(weights) if area is None else area)
