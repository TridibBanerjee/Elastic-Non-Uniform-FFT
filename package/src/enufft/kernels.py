"""Spreading kernels and their Fourier transforms.

Everything is in grid units. A kernel of width ``w`` vanishes for offsets
``|u| > a = w / 2`` grid spacings, ``phi(u)`` is its value at the offset ``u``,
and ``transform(kdx)`` is its Fourier transform ``Phi(k) / dx`` as a function
of ``k * dx``. The normalization constant cancels in the deconvolution, so the
families differ only in their shape.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import i0

FAMILIES = ("kb", "es", "gauss", "bspline")


@dataclass(frozen=True)
class Kernel:
    """One spreading kernel: family, width ``w``, oversampling ``sigma``, shape parameter and scale."""

    family: str
    w: float
    sigma: float
    shape: float = 0.0
    scale: float = 1.0

    @property
    def a(self):
        return 0.5 * self.w

    def phi(self, u):
        u = np.asarray(u, dtype=float)
        t = u / self.a
        inside = np.abs(t) <= 1.0
        root = np.sqrt(np.where(inside, 1.0 - t**2, 0.0))
        if self.family == "kb":
            values = self.scale * i0(self.shape * root)
        elif self.family == "es":
            values = np.exp(self.shape * (root - 1.0))
        elif self.family == "gauss":
            values = np.exp(-(u**2) / (2.0 * self.shape**2))
        else:
            values = np.nan_to_num(_bspline(int(self.w))(u))
        return np.where(inside, values, 0.0)

    def transform(self, kdx):
        kdx = np.asarray(kdx, dtype=float)
        if self.family == "kb":
            inside = self.shape**2 - (self.a * kdx) ** 2
            root = np.sqrt(np.abs(inside) + 1e-15)
            ratio = np.where(inside >= 0.0, np.sinh(root), np.sin(root)) / root
            return 2.0 * self.a * self.scale * ratio
        if self.family == "bspline":
            return np.sinc(kdx / (2.0 * np.pi)) ** self.w
        # ES and Gaussian have no closed form, so integrate phi(u) cos(k u) over |u| <= a.
        theta, weight = np.polynomial.legendre.leggauss(int(8 * self.w + 32))
        theta = 0.5 * np.pi * theta
        weight = 0.5 * np.pi * weight
        u = self.a * np.sin(theta)
        jacobian = self.a * np.cos(theta)
        return np.cos(np.multiply.outer(kdx, u)) @ (weight * jacobian * self.phi(u))


def kernel(family="kb", w=8, sigma=1.5, gamma="beatty", beta=None, s=None):
    """Return a kernel of width ``w`` for the oversampling ``sigma``.

    ``kb``: Kaiser-Bessel ``C I0(gamma sqrt(1 - t^2))``, with ``gamma`` the rule
    ``"beatty"`` (default), ``"potts"`` or ``"fessler"``, or a number.
    ``es``: exponential of semicircle ``exp(beta[sqrt(1 - t^2) - 1])``, ``beta = a k_{N-M} dx`` by default.
    ``gauss``: ``exp(-u^2 / 2 s^2)`` cut at ``a``, with ``s^2 = a / (k_{N-M} dx)`` by default.
    ``bspline``: the cardinal B-spline of order ``w``.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if sigma <= 1.0:
        raise ValueError("sigma must be larger than 1")
    if w <= 0:
        raise ValueError("w must be positive")
    alias = np.pi * (2.0 - 1.0 / sigma)  # k_{N-M} dx, the nearest alias of the band edge
    a = 0.5 * w
    if family == "kb":
        if gamma in ("beatty", "potts", "fessler"):
            value = float(kb_gamma(gamma, w, sigma))
            if not value > 0.0:
                raise ValueError("the Beatty rule needs w^2 (1 - 1/2 sigma)^2 > 0.8")
            return Kernel("kb", w, sigma, value, 1.0 / w if gamma == "beatty" else 1.0 / i0(value))
        return Kernel("kb", w, sigma, float(gamma), 1.0 / w)
    if family == "es":
        return Kernel("es", w, sigma, a * alias if beta is None else float(beta))
    if family == "gauss":
        return Kernel("gauss", w, sigma, np.sqrt(a / alias) if s is None else float(s))
    if int(w) != w:
        raise ValueError("the B-spline order w must be an integer")
    return Kernel("bspline", int(w), sigma)


def kb_gamma(rule, w, sigma):
    """Kaiser-Bessel shape parameter gamma of the rule "beatty", "potts" or "fessler", for scalars or arrays."""
    w, sigma = np.asarray(w, dtype=float), np.asarray(sigma, dtype=float)
    if rule == "beatty":
        return np.pi * np.sqrt(np.maximum(w**2 * (1.0 - 1.0 / (2.0 * sigma)) ** 2 - 0.8, 0.0))
    if rule == "potts":
        return np.pi * w * (1.0 - 1.0 / (2.0 * sigma))
    if rule == "fessler":
        return 2.34 * w * np.ones_like(sigma)
    raise ValueError("rule must be 'beatty', 'potts' or 'fessler'")


def _bspline(order):
    knots = np.arange(order + 1) - 0.5 * order
    return BSpline.basis_element(knots, extrapolate=False)
