# ENUFFT API

All functions are imported from `enufft`.

## Coefficients

The coefficients of samples `h_q` at `(x_q, y_q)` on the periodic rectangle
`[0, Lx] x [0, Ly]` are

```text
h_hat[m, n] = sum_q w_q h_q exp[-i (k_m x_q + l_n y_q)] / A,   k_m = 2 pi m / Lx,   l_n = 2 pi n / Ly,
```

for `|m| <= M` and `|n| <= N`, stored as an array of shape `(2M + 1, 2N + 1)`
with the row index `m + M` and the column index `n + N`. Without weights,
`w_q = 1` and `A = Q`, the sample mean. With quadrature weights, `A` is their
sum unless `area` is given.

| Function | Returns |
|---|---|
| `nufft(x, y, h, M, N, Lx, Ly, kernel="kb", sigma=1.5, w=8, weights=None, area=None)` | the coefficients by spreading, FFT and deconvolution |
| `dft(x, y, h, M, N, Lx, Ly, weights=None, area=None)` | the same coefficients by the direct sum |
| `evaluate(h_hat, x, y, Lx, Ly)` | the real Fourier series at the points |

`nufft` is the three steps below, which are public for illustrations.

| Function | Returns |
|---|---|
| `grid_size(M, sigma)` | the even auxiliary grid size, at least `2 sigma M` |
| `spread(x, y, values, kern, nx, ny, Lx, Ly)` | the node values, shape `(ny, nx)` |
| `deconvolve(fft_grid, M, N, kern)` | the retained block of `fft2` of the nodes, divided by the kernel transforms |

## Kernels

`kernel(family="kb", w=8, sigma=1.5, gamma="beatty", beta=None, s=None)`
returns a `Kernel` of width `w`, which vanishes beyond the half-width `w / 2`
grid spacings.

| Family | Shape at the offset `u = a t`, `a = w / 2` | Parameter |
|---|---|---|
| `"kb"` | `C I0(gamma sqrt(1 - t^2))` | `gamma`: `"beatty"`, `"potts"`, `"fessler"` or a number |
| `"es"` | `exp(beta [sqrt(1 - t^2) - 1])` | `beta`, default `pi w (1 - 1 / 2 sigma)` |
| `"gauss"` | `exp(-u^2 / 2 s^2)` | `s`, default `sqrt(a / (pi (2 - 1 / sigma)))` |
| `"bspline"` | cardinal B-spline of order `w` | none |

`Kernel.phi(u)` is the kernel at offsets `u` in grid spacings, and
`Kernel.transform(kdx)` its Fourier transform divided by the grid spacing, as a
function of `k dx`. The Kaiser-Bessel and B-spline transforms are closed forms,
the others Gauss-Legendre quadratures. `kb_gamma(rule, w, sigma)` gives the
Kaiser-Bessel shape of a rule for scalars or arrays.

## Windows

`Window` is the square `[0, L]^2` in local coordinates, which are the physical
coordinates rotated by `-theta` and shifted by the corner `(x0, y0)`.

| Constructor or method | Returns |
|---|---|
| `Window.around(polygon, alignment="centroid", support="square", expansion=1.0, domain=None)` | the window centred on a convex polygon, of side `expansion` times its larger extent; `alignment="edge"` puts its longest edge along `x` |
| `Window.box(x0, y0, L, support="square", polygon=None, domain=None)` | the window `[x0, x0 + L] x [y0, y0 + L]` without rotation |
| `window.contains(points)` | whether each point lies in the square and the support |
| `window.local(points)` | the local coordinates `(x, y)` |
| `voronoi_weights(x, y, window)` | the Voronoi cell areas of the local points, clipped to `window.region` and scaled to sum to `window.area` |

The support is `"square"`, `"polygon"` (the convex polygon) or `"circle"` (the
inscribed circle). `window.region` is the support clipped to the square and to
the optional data `domain`, and `window.area` its area.

## Elastic mode selection

| Function | Returns |
|---|---|
| `ems(energy, k_min=1, k_max=None, alpha_min=0.0, alpha_max=0.7, delta=0.02, w1=0.5, w2=0.5)` | an `EMS` result for unordered energies |
| `select_modes(h_hat, k_max=None, **ems_args)` | the sparse spectrum, the kept pairs and the `EMS` result, with each conjugate pair one mode |

`EMS` holds `k_star`, `k_max`, `n_eff`, `s_delta`, `c`, `alpha_c`,
`power_retained`, the sorted energies `energy` and their cumulative fractions
`fraction`. `select_modes` keeps the pairs `(m, n)` with `m > 0`, or `m = 0` and
`n > 0`, leaves out `(0, 0)` and uses `k_max = max(M, N)` by default.
