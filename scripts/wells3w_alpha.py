"""How much can the choice of the exponent matter? Exploratory, 2026-12-28.

population  J(alpha) = b'F^{-1}b of the four-function basis (tau = bisquare psi) for a known density, by
            quadrature with the exact score, as a share of the Fisher information I. Laws of Table 1 and
            the kernel-smoothed cycle errors of four wells at three bandwidths. HL6 = six half-line powers
            tau_+^{p_i(a)}, tau_-^{p_i(c)}, i = 1..3, the size of Newey's bases.
records     uncertainty of the gain from the choice of records: bootstrap of whole records, and an honest
            gain, with alpha chosen on a random half of the records and evaluated on the other half.
optimism    the variance promised by the in-sample criterion against the realised slope MSE.

Usage:
  wells3w_alpha.py population <out_dir>
  wells3w_alpha.py records <out_dir> <well: 02, 04, 05 or 10> <bandwidth factor>
  wells3w_alpha.py optimism <out_dir> <law: Gauss, Laplace, 02, 04, 05 or 10> <N>
"""

import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

import baselines_mc as bm
import wells3w_cycles as w3
from newey_weighted_mc import transformed, weighted

GRID = bm.GRID
FINE = np.r_[np.linspace(0, 0.45, 46), np.linspace(0.55, 1, 46)]  # the basis collapses at 1/2


def kde(pool, factor):
    """Gaussian kernel density of the pool and its derivative on a uniform grid."""
    h = w3.bandwidth(pool) * factor
    x = np.linspace(pool.min() - 6 * h, pool.max() + 6 * h, 24001)
    f, d = np.zeros_like(x), np.zeros_like(x)
    for c in np.array_split(pool, 60):
        z = (x[:, None] - c) / h
        k = np.exp(-z * z / 2) / (math.sqrt(2 * math.pi) * h * len(pool))
        f += k.sum(1)
        d += (-z / h * k).sum(1)
    return x, f, d


def symmetric(f, d, end):
    """Grid dense near zero, for densities with a cusp there."""
    y = np.linspace(0, 1, 40001)[1:] ** 4 * end
    x = np.r_[-y[::-1], y]
    return x, f(x), d(x)


def table1_laws():
    r2, sd = math.sqrt(2), bm.SD_BI
    b = 0.7
    a = math.sqrt(math.gamma(1 / b) / math.gamma(3 / b))
    c = b / (2 * a * math.gamma(1 / b))
    k = 2 / math.pi  # t3 scaled to unit variance
    phi = lambda z: np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    x = np.linspace(-6, 6, 40001)
    u = x * sd
    g = np.linspace(0, 60, 80001)
    return {
        "Gauss": symmetric(phi, lambda x: -x * phi(x), 12),
        "Laplace": symmetric(
            lambda x: np.exp(-r2 * abs(x)) / r2, lambda x: -np.sign(x) * np.exp(-r2 * abs(x)), 30
        ),
        "GG(0.7)": symmetric(
            lambda x: c * np.exp(-abs(x / a) ** b),
            lambda x: -c * b / a * np.sign(x) * abs(x / a) ** (b - 1) * np.exp(-abs(x / a) ** b),
            120,
        ),
        "t3": symmetric(lambda x: k * (1 + x * x) ** -2, lambda x: -4 * k * x * (1 + x * x) ** -3, 3000),
        "Bimodal": (
            x,
            sd * (phi(u - 1.5) + phi(u + 1.5)) / 2,
            -sd * sd * ((u - 1.5) * phi(u - 1.5) + (u + 1.5) * phi(u + 1.5)) / 2,
        ),
        "Gamma(4)": ((g - 4) / 2, g**3 * np.exp(-g) / 3, 2 * (3 * g**2 - g**3) * np.exp(-g) / 3),
    }


def efficiencies(x, f, d, half_lines=True):
    w = np.gradient(x)
    w[[0, -1]] /= 2
    mass = (f * w).sum()
    m = f * w / mass
    cdf = np.cumsum(m)
    med = np.interp(0.5, cdf, x)
    half = lambda t: np.interp(med + t, x, cdf) - np.interp(med - t, x, cdf) - 0.5
    s = 1.4826 * brentq(half, 1e-9, x[-1] - x[0])
    centre = med
    for _ in range(200):  # bisquare M-functional
        r = bm.w_bi((x - centre) / s) * m
        centre = (r * x).sum() / r.sum()
    u = (x - centre) / s
    t = bm.tau(u)
    dens_score = -d * w * s / mass
    pos = f > 0
    info = ((d[pos] * s) ** 2 / f[pos] * w[pos]).sum() / mass

    def share(P):
        Pc = P - m @ P
        F = (Pc * m[:, None]).T @ Pc
        b = P.T @ dens_score
        return float(b @ np.linalg.solve(F + 1e-12 * np.trace(F) * np.eye(len(b)), b)) / info

    size, sign = np.abs(t), np.sign(t)
    power = lambda v, p: np.where(v > 0, np.where(v > 0, v, 1.0) ** p, 0.0)
    up, down = np.maximum(t, 0), np.maximum(-t, 0)
    basis = lambda a: share(np.column_stack([sign * size ** bm.p_i(i, a) for i in (1, 2, 3)] + [t * t]))
    half6 = lambda a, c: share(
        np.column_stack(
            [power(up, bm.p_i(i, a)) for i in (1, 2, 3)] + [power(down, bm.p_i(i, c)) for i in (1, 2, 3)]
        )
    )
    J = np.array([basis(a) for a in FINE])
    H = np.array([[half6(a, c) for c in GRID] for a in GRID]) if half_lines else np.full((1, 1), np.nan)
    var = m @ (x - m @ x) ** 2 / s**2
    return dict(
        ols=1 / (var * info),
        M=share(t[:, None]),
        one=J[-1],
        zero=J[0],
        best=J.max(),
        alpha=FINE[J.argmax()],
        curve=J,
        NwT6=share(transformed(u, 6)[0]),
        NwW6=share(weighted(u, 6)[0]),
        half_same=H.diagonal().max(),
        half=H.max(),
    )


def population(out):
    z = np.load(os.path.join(out, "cycle_errors.npz"))
    items = [(name, "", law) for name, law in table1_laws().items()]
    items += [(w[-2:], f"{q:g}", kde(z[w + "_0.4"], q)) for q in (1, 0.5, 0.33) for w in w3.WELLS]
    print("Efficiency J/I (1 = Fisher bound); gain = J(best alpha)/J(1) - 1, cost = J(best alpha)/J(0) - 1")
    print(
        "bw = multiple of Silverman's bandwidth; HL6: common exponent parameter / separate ones on the grid"
    )
    print(
        f"{'law':9s}{'bw':>5s}{'OLS':>7s}{'M':>7s}{'a=0':>7s}{'a=1':>7s}{'best':>7s}{'alpha':>7s}{'gain':>8s}{'cost':>8s}{'NwT6':>7s}{'NwW6':>7s}{'HL6 com':>9s}{'HL6 sep':>9s}"
    )
    for name, q, law in items:
        e = efficiencies(*law)
        print(
            f"{name:9s}{q:>5s}"
            + "".join(f"{e[k]:7.3f}" for k in ("ols", "M", "zero", "one", "best"))
            + f"{e['alpha']:7.2f}{100 * (e['best'] / e['one'] - 1):7.2f}%{100 * (e['best'] / e['zero'] - 1):7.2f}%"
            + f"{e['NwT6']:7.3f}{e['NwW6']:7.3f}{e['half_same']:9.3f}{e['half']:9.3f}"
        )


def records(out, well, factor, B=200):
    z, q = np.load(os.path.join(out, "cycle_errors.npz")), float(factor)
    key = f"WELL-000{well}_0.4"
    rec = np.split(z[key], np.cumsum(z[key + "_len"])[:-1])
    rng = np.random.default_rng([20261234, int(well)])
    law = lambda idx: efficiencies(*kde(np.concatenate([rec[i] for i in idx]), q), half_lines=False)
    boot, honest = [], []
    for _ in range(B):
        e = law(rng.integers(0, len(rec), len(rec)))
        boot.append((e["best"] / e["one"], e["one"] / e["M"], e["best"] / e["NwT6"], e["best"] / e["NwW6"]))
        p = rng.permutation(len(rec))
        train, test = law(p[: len(rec) // 2]), law(p[len(rec) // 2 :])
        honest.append(test["curve"][train["curve"].argmax()] / test["one"])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    names = ("best/a=1", "a=1/M", "best/NwT6", "best/NwW6")
    print(
        f"{well} bw {q:g} records {len(rec)}  "
        + "  ".join(f"{k} [{a:.3f}, {b:.3f}]" for k, a, b in zip(names, lo, hi))
        + f"  honest gain: mean {100 * (np.mean(honest) - 1):+.2f}%, positive in {100 * np.mean(np.array(honest) > 1):.0f}% of splits"
    )


def optimism(out, law, n, R=2000):
    n = int(n)
    rng = np.random.default_rng([20261232, sum(map(ord, law)), n])
    if law == "Gauss":
        draw = lambda: rng.standard_normal(n)
    elif law == "Laplace":
        draw = lambda: rng.laplace(0, 2**-0.5, n)
    else:
        pool = np.load(os.path.join(out, "cycle_errors.npz"))[f"WELL-000{law}_0.4"]
        h = w3.bandwidth(pool)
        draw = lambda: pool[rng.integers(0, len(pool), n)] + h * rng.standard_normal(n)
    crit, sse = np.empty((R, len(GRID))), np.empty((R, len(GRID)))
    for k in range(R):
        X = np.column_stack([np.ones(n), rng.standard_normal((n, 4))])
        y = draw()
        inv = np.linalg.inv(X.T @ X)
        base = bm.irls(X, y, bm.irls(X, y, inv @ X.T @ y, bm.w_hub), bm.w_bi)
        r = y - X @ base
        s = bm.mad(r)
        for j, sp in enumerate(bm.SPECS_PATP):
            psi, J = bm.weights(*bm.tau_columns(r / s, sp, n**-0.2))
            crit[k, j] = s * s * np.trace(inv[1:, 1:]) / J
            sse[k, j] = ((base + s * inv @ (X.T @ psi) / J)[1:] ** 2).sum()
    i, j = np.arange(R), crit.argmin(1)
    promised = crit[i, j].mean() / crit[:, -1].mean()
    real, se = w3.t1.ratio_se(sse[i, j], sse[:, -1])
    ratio = crit[i, j].mean() / sse[i, j].mean()
    print(
        f"{law:8s}{n:6d}  selected / a=1: promised {promised:.3f}, realised {real:.3f} ({se:.3f});  criterion / MSE of the selected {ratio:.3f}"
    )


if __name__ == "__main__":
    {"population": population, "records": records, "optimism": optimism}[sys.argv[1]](*sys.argv[2:])
