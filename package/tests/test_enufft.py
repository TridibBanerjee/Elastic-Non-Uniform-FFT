import numpy as np
import pytest
from scipy.integrate import quad

import enufft

FAMILIES = ("kb", "es", "gauss", "bspline")
L = 30.0


def scattered(seed=1, count=3000):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0.0, L, count), rng.uniform(0.0, L, count)
    h = 900.0 * np.cos(2.0 * np.pi * (3 * x + 2 * y) / L + 0.3) + 300.0 * np.sin(2.0 * np.pi * (-x + 5 * y) / L)
    return x, y, h + 50.0 * rng.standard_normal(count)


@pytest.mark.parametrize("family", FAMILIES)
def test_transform_is_the_integral_of_the_kernel(family):
    k = enufft.kernel(family, w=8, sigma=1.5)
    for kdx in (0.0, 0.7, np.pi / 1.5, np.pi * (2.0 - 1.0 / 1.5)):
        reference = quad(lambda u: k.phi(u) * np.cos(kdx * u), -k.a, k.a, limit=400, points=list(range(-4, 5)))[0]
        assert abs(k.transform(kdx) - reference) <= 1e-10 * abs(k.transform(0.0))
    assert np.all(k.phi(np.array([-4.01, 4.01, 10.0])) == 0.0)


def test_kaiser_bessel_rules():
    w, sigma = 8, 1.5
    assert np.isclose(enufft.kernel("kb", w, sigma).shape, np.pi * np.sqrt(w**2 * (1 - 1 / (2 * sigma)) ** 2 - 0.8))
    assert np.isclose(enufft.kernel("kb", w, sigma, gamma="potts").shape, np.pi * w * (1 - 1 / (2 * sigma)))
    assert np.isclose(enufft.kernel("kb", w, sigma, gamma="fessler").shape, 2.34 * w)
    assert enufft.kernel("kb", w, sigma, gamma=12.0).shape == 12.0
    with pytest.raises(ValueError):
        enufft.kernel("kb", w=1, sigma=1.1)
    with pytest.raises(ValueError):
        enufft.kernel("kb", w=8, sigma=1.0)


def test_direct_sum_recovers_a_grid_cosine():
    x, y = (v.ravel() for v in np.meshgrid(np.arange(32) * L / 32, np.arange(32) * L / 32))
    h = 3.0 * np.cos(2.0 * np.pi * (2 * x - y) / L + 0.37)
    h_hat = enufft.dft(x, y, h, 4, 4, L, L)
    assert np.isclose(h_hat[4 + 2, 4 - 1], 1.5 * np.exp(0.37j))
    assert np.isclose(h_hat[4 - 2, 4 + 1], 1.5 * np.exp(-0.37j))
    h_hat[[6, 2], [3, 5]] = 0.0
    assert np.max(np.abs(h_hat)) < 1e-12
    assert np.allclose(enufft.evaluate(enufft.dft(x, y, h, 4, 4, L, L), x, y, L, L), h)


@pytest.mark.parametrize("family, tolerance", [("kb", 1e-6), ("es", 2e-5), ("gauss", 1e-3), ("bspline", 2e-3)])
def test_nufft_matches_the_direct_sum(family, tolerance):
    x, y, h = scattered()
    reference = enufft.dft(x, y, h, 8, 6, L, L)
    for sigma in (1.25, 1.5, 2.0):
        error = np.max(np.abs(enufft.nufft(x, y, h, 8, 6, L, L, kernel=family, sigma=sigma) - reference))
        assert error <= tolerance * (1.5 / sigma) ** 8 * np.max(np.abs(reference)) * 10.0
    error = np.max(np.abs(enufft.nufft(x, y, h, 8, 6, L, L, kernel=family) - reference))
    assert error <= tolerance * np.max(np.abs(reference))


def test_nufft_of_real_samples_is_conjugate_symmetric():
    x, y, h = scattered()
    h_hat = enufft.nufft(x, y, h, 6, 6, L, L)
    assert np.allclose(h_hat[::-1, ::-1], np.conj(h_hat), rtol=0.0, atol=1e-10 * np.max(np.abs(h_hat)))


def test_weights():
    x, y, h = scattered()
    plain = enufft.nufft(x, y, h, 5, 5, L, L)
    assert np.allclose(enufft.nufft(x, y, h, 5, 5, L, L, weights=np.full(x.size, 7.0)), plain)
    assert np.allclose(enufft.nufft(x, y, h, 5, 5, L, L, weights=np.ones(x.size), area=2.0 * x.size), 0.5 * plain)
    weights = np.where(x < L / 2, 1.0, 0.0)
    left = x < L / 2
    assert np.allclose(enufft.nufft(x, y, h, 5, 5, L, L, weights=weights), enufft.nufft(x[left], y[left], h[left], 5, 5, L, L))
    assert np.allclose(enufft.dft(x, y, h, 5, 5, L, L, weights=weights), enufft.dft(x[left], y[left], h[left], 5, 5, L, L))


def test_windows():
    triangle = np.array([[2.0, 3.0], [20.0, 5.0], [9.0, 18.0]])
    window = enufft.Window.around(triangle, alignment="edge", support="polygon", expansion=1.5)
    x, y = window.local(triangle)
    assert np.isclose(y[0], y[1])
    (ax, ay), (bx, by) = triangle[1] - triangle[0], triangle[2] - triangle[0]
    assert np.isclose(window.area, 0.5 * abs(ax * by - ay * bx))
    inside = window.contains(np.array([triangle.mean(axis=0), [30.0, 30.0]]))
    assert inside.tolist() == [True, False]
    box = enufft.Window.box(0.0, 0.0, L, support="circle")
    assert np.isclose(box.area, np.pi * (L / 2) ** 2, rtol=1e-4)
    x, y = (v.ravel() for v in np.meshgrid((np.arange(10) + 0.5) * L / 10, (np.arange(10) + 0.5) * L / 10))
    weights = enufft.voronoi_weights(x, y, enufft.Window.box(0.0, 0.0, L))
    assert np.allclose(weights, L**2 / 100)


def test_ems():
    assert enufft.ems([100.0, 1.0, 1.0, 1.0], k_max=4).k_star == 1
    assert enufft.ems(np.ones(12), k_max=12, alpha_max=1.0).k_star == 12
    x, y, h = scattered()
    h_hat = enufft.nufft(x, y, h, 6, 6, L, L)
    sparse, kept, result = enufft.select_modes(h_hat, k_max=6)
    assert kept.tolist() == [[3, 2]]
    sparse, kept, result = enufft.select_modes(h_hat, k_max=6, alpha_min=0.95, alpha_max=0.95)
    assert kept.tolist() == [[3, 2], [1, -5]]
    assert np.count_nonzero(sparse) == 2 * result.k_star
    assert np.allclose(sparse[::-1, ::-1], np.conj(sparse), atol=1e-10 * np.max(np.abs(sparse)))
