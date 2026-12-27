"""Exploratory run (2026-12-28, NOT pre-registered): the arms of Table 1 with errors taken from real
oscillation cycles of oil wells (Petrobras 3W dataset 2.0.0, CC BY 4.0, class 4 "flow instability").

Errors: within every record the amplitude of a pressure cycle (peak minus following trough of the tree
pressure P-TPT; P-MON-CKP for WELL-00010) divided by the record mean, minus one. Records with fewer than
8 cycles are dropped. The peak threshold (prominence / 5-95 % range) is 0.2, 0.4 or 0.6: a sensitivity axis.

Designs:
  iid    errors drawn independently from the pool, four N(0,1) regressors: table1_mc.one_rep unchanged,
         so only the SHAPE of the noise is real (same logic as E6)
  block  whole records in random order without replacement, serial dependence kept; one regressor with four
         levels that is constant over blocks of 6 cycles (a set-point changed back and forth)
The true slope is zero in both, so slope MSE is the error of the estimator.

Extra arms next to those of table1_mc: Hub = Huber M-estimate; adaptH = the same data-driven basis with
Huber's psi as generating element and the Huber estimate as pilot; PMM2 = classical one-step PMM2 from OLS.
Every one-step denominator is the plug-in b'F^{-1}b of baselines_mc.weights.

Usage:
  wells3w_cycles.py pool <dir with 3W parquet files named <class>_<well>_<time>.parquet> <out_dir>
  wells3w_cycles.py run <out_dir> <well>
  wells3w_cycles.py collect <out_dir>
  wells3w_cycles.py letter <out_dir> <well>           iid errors under the protocol of Table 1, raw and smoothed pool
  wells3w_cycles.py pooltest <out_dir>                does a small pool fake a gain from the selected exponent?
  wells3w_cycles.py tables <out_dir> <tex_dir>        LaTeX tables for the online supplement
  wells3w_cycles.py denom <out_dir>                   why the denominator must be b'F^{-1}b
  wells3w_cycles.py ar <parquet dir> <out_dir>        negative control: AR coefficients of the 15 s series
  wells3w_cycles.py well14 <parquet dir> <out_dir>    real regression: cycle period on gas-lift rate
"""

import glob, math, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import baselines_mc as bm
from baselines_mc import GRID, SPECS_PATP, irls, mad, w_bi, w_hub, weights
from newey_weighted_mc import transformed, weighted
import table1_mc as t1

WELLS, PROMS = ("WELL-00002", "WELL-00004", "WELL-00005", "WELL-00010"), (0.2, 0.4, 0.6)
ARMS = ("OLS", "PMM2", "Hub", "M", "adapt", "adaptH", "a=1", "NwT6", "NwW6", "alpha")
TAU_BI, TAU_H = bm.tau, lambda u: np.clip(u, -bm.C_H, bm.C_H)


def columns(u, specs, delta, tau):
    """baselines_mc.tau_columns with the generating element passed as an argument."""

    def phi(v):
        t = tau(v)
        return np.column_stack([(np.sign(t) if sgn else 1.0) * np.abs(t) ** p for p, sgn in specs])

    return phi(u), (phi(u + delta) - phi(u - delta)) / (2 * delta)


def moments(x):
    c = x - x.mean()
    s = c.std()
    return (c**3).mean() / s**3, (c**4).mean() / s**4 - 3


def fit_all(X, y):
    """Coefficients of every arm; X has the intercept in column 0."""
    n = len(y)
    inv = np.linalg.inv(X.T @ X)
    ols = inv @ (X.T @ y)
    e = y - X @ ols
    m2, m3, m4 = [(e**k).mean() for k in (2, 3, 4)]
    out = {"OLS": ols, "PMM2": ols - m3 / (m4 - m2**2) * inv @ (X.T @ (e**2 - m2))}
    out["Hub"] = irls(X, y, ols, w_hub)
    out["M"] = irls(X, y, out["Hub"], w_bi)
    for name, base, tau in (("adapt", out["M"], TAU_BI), ("adaptH", out["Hub"], TAU_H)):
        r = y - X @ base
        s = mad(r)
        u = r / s
        best = None
        for a, sp in zip(GRID, SPECS_PATP):
            psi, J = weights(*columns(u, sp, n**-0.2, tau))
            est = base + s * inv @ (X.T @ psi) / J if J > 1e-10 else base
            if best is None or J > best[0]:
                best = (J, a, est)
            if name == "adapt" and a == 1.0:
                out["a=1"] = est
        out[name] = best[2]
        if name == "adapt":
            out["alpha"] = best[1]
            for nw, b in (("NwT6", transformed(u, 6)), ("NwW6", weighted(u, 6))):
                psi, J = weights(*b)
                out[nw] = base + s * inv @ (X.T @ psi) / J if J > 1e-10 else base
    return out


def cycles(path, prom):
    import pandas as pd
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import detrend, find_peaks

    ch = "P-MON-CKP" if "WELL-00010" in path else "P-TPT"
    x = pd.read_parquet(path, columns=[ch])[ch]
    if x.isna().mean() > 0.05:
        return None
    s = uniform_filter1d(detrend(x.interpolate(limit_direction="both").to_numpy(float)), 31)
    q = np.subtract(*np.quantile(s, [0.95, 0.05]))
    if q <= 0:
        return None
    pk, _ = find_peaks(s, prominence=prom * q, distance=60)
    if len(pk) < 9:
        return None
    A = np.array([s[a] - s[a:b].min() for a, b in zip(pk[:-1], pk[1:])])
    return A / A.mean() - 1


def pool(src, out):
    z = {}
    for w in WELLS:
        fs = sorted(glob.glob(os.path.join(src, f"4_{w}_*.parquet")))
        for pr in PROMS:
            with ThreadPoolExecutor(6) as ex:
                L = [v for v in ex.map(lambda p: cycles(p, pr), fs) if v is not None]
            z[f"{w}_{pr}"] = np.concatenate(L)
            z[f"{w}_{pr}_len"] = np.array([len(v) for v in L])
            a = sum((v[1:] * v[:-1]).sum() for v in L) / sum((v**2).sum() for v in L)
            g3, g4 = moments(z[f"{w}_{pr}"])
            print(
                f"{w} prominence {pr}: records {len(L)}, cycles {sum(map(len, L))}, skewness {g3:.2f}, excess kurtosis {g4:.2f}, lag-1 within records {a:.2f}"
            )
    np.savez_compressed(os.path.join(out, "cycle_errors.npz"), **z)


def block_sample(rec, n, rng):
    """Whole records in random order without replacement; the regressor has 4 levels, constant over 6 cycles."""
    y, x, m = [], [], 0
    for i in rng.permutation(len(rec)):
        y.append(rec[i])
        x.append(np.repeat(rng.integers(0, 4, len(rec[i]) // 6 + 1) - 1.5, 6)[: len(rec[i])])
        m += len(rec[i])
        if m >= n:
            break
    return np.column_stack([np.ones(n), np.concatenate(x)[:n]]), np.concatenate(y)[:n]


def run(out, w):
    z = np.load(os.path.join(out, "cycle_errors.npz"))
    wi = WELLS.index(w)
    for pr in PROMS:
        e, ln = z[f"{w}_{pr}"], z[f"{w}_{pr}_len"]
        rec = np.split(e, np.cumsum(ln)[:-1])
        for n, R in ((200, 1000), (400, 1000)):
            if len(e) < 1.3 * n:
                continue
            rng = np.random.default_rng([20261228, wi, int(pr * 10), n])
            S = np.empty((R, len(ARMS)))
            for k in range(R):
                f = fit_all(*block_sample(rec, n, rng))
                S[k] = [f[a][1] ** 2 if a != "alpha" else f[a] for a in ARMS]
            np.save(os.path.join(out, f"block_{w}_{pr}_{n}.npy"), S)
        if pr == 0.4:
            for n, R in ((400, 600), (2000, 300)):
                rng = np.random.default_rng([20261229, wi, n])
                S = np.empty((R, len(t1.COLS)))
                for k in range(R):
                    S[k] = t1.one_rep(
                        np.column_stack([np.ones(n), rng.standard_normal((n, 4))]),
                        e[rng.integers(0, len(e), n)],
                    )
                np.save(os.path.join(out, f"iid_{w}_{n}.npy"), S)


def ratio_ci(S, i, j):
    """Ratio of mean squared slopes of two arms and its 95 % bootstrap interval over replicates."""
    rng = np.random.default_rng(1)
    b = [S[k, i].mean() / S[k, j].mean() for k in (rng.integers(0, len(S), len(S)) for _ in range(1000))]
    return S[:, i].mean() / S[:, j].mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


def collect(out):
    A = {a: i for i, a in enumerate(ARMS)}
    C = {a: i for i, a in enumerate(t1.COLS)}
    others = ("M", "Hub", "a=1", "NwT6", "NwW6")
    print("BLOCK design, 1000 replicates: slope MSE / OLS slope MSE; alpha = mean selected exponent;")
    print("max = largest |slope| over the replicates / RMS slope of Hub, for Hub and for adapt")
    print(
        f"{'well':11s}{'prom':>5s}{'N':>5s}" + "".join(f"{a:>8s}" for a in ARMS[1:]) + "  max Hub  max adapt"
    )
    cells = []
    for w in WELLS:
        for pr in PROMS:
            for n in (200, 400):
                path = os.path.join(out, f"block_{w}_{pr}_{n}.npy")
                if not os.path.exists(path):
                    continue
                S = np.load(path)
                m = S.mean(0)
                cells.append((w, pr, n, S))
                worst = [math.sqrt(S[:, A[a]].max() / m[A["Hub"]]) for a in ("Hub", "adapt")]
                line = f"{w:11s}{pr:5.1f}{n:5d}" + "".join(f"{m[A[a]] / m[0]:8.2f}" for a in ARMS[1:-1])
                print(line + f"{m[A['alpha']]:8.2f}{worst[0]:9.1f}{worst[1]:11.1f}")
    print(
        "\nBLOCK design: paired ratio adapt / other, 95 % bootstrap interval over replicates (Monte Carlo error only)"
    )
    print(f"{'well':11s}{'prom':>5s}{'N':>5s}  " + "".join(f"{'/ ' + a:20s}" for a in others))
    tally = {a: [0, 0] for a in others}
    for w, pr, n, S in cells:
        line = f"{w:11s}{pr:5.1f}{n:5d}  "
        for a in others:
            r, lo, hi = ratio_ci(S, A["adapt"], A[a])
            tally[a][0] += hi < 1
            tally[a][1] += lo > 1
            line += f"{f'{r:.2f} [{lo:.2f}, {hi:.2f}]':20s}"
        print(line)
    print(
        f"cells of {len(cells)} with the interval below 1 / above 1:  "
        + "  ".join(f"{a} {v[0]}/{v[1]}" for a, v in tally.items())
    )
    print(
        "\nIID design (table1_mc.one_rep unchanged, prominence 0.4): slope MSE / OLS, then paired ratio adapt / other"
    )
    print(
        f"{'well':11s}{'N':>5s}"
        + "".join(f"{a:>8s}" for a in ("M", "adapt", "a=1.0", "NwT6", "NwW6", "alpha"))
        + "  "
        + "".join(f"{'/ ' + a:20s}" for a in ("M", "a=1.0", "NwT6", "NwW6"))
    )
    for w in WELLS:
        for n in (400, 2000):
            S = np.load(os.path.join(out, f"iid_{w}_{n}.npy"))
            m = S.mean(0)
            line = f"{w:11s}{n:5d}" + "".join(
                f"{m[C[a]] / m[0]:8.2f}" for a in ("M", "adapt", "a=1.0", "NwT6", "NwW6")
            )
            line += f"{m[C['alpha']]:8.2f}  "
            for a in ("M", "a=1.0", "NwT6", "NwW6"):
                line += "{:20s}".format("{:.2f} [{:.2f}, {:.2f}]".format(*ratio_ci(S, C["adapt"], C[a])))
            print(line)


def bandwidth(pool):
    iqr = np.subtract(*np.quantile(pool, [0.75, 0.25]))
    return 0.9 * min(pool.std(), iqr / 1.34) * len(pool) ** -0.2


def iid_runs(pool, h, n, R, rng):
    """table1_mc.one_rep on errors resampled from the pool, plus N(0, h^2) noise when h > 0."""
    S = np.empty((R, len(t1.COLS)))
    for k in range(R):
        e = pool[rng.integers(0, len(pool), n)]
        if h > 0:
            e = e + h * rng.standard_normal(n)
        S[k] = t1.one_rep(np.column_stack([np.ones(n), rng.standard_normal((n, 4))]), e)
    return S


def letter(out, w):
    pool = np.load(os.path.join(out, "cycle_errors.npz"))[f"{w}_0.4"]
    for n in (500, 2000):
        for kind in ("raw", "smooth"):
            rng = np.random.default_rng([20261230, WELLS.index(w), n, kind == "smooth"])
            S = iid_runs(pool, bandwidth(pool) if kind == "smooth" else 0.0, n, 2000, rng)
            np.save(os.path.join(out, f"letter_{kind}_{w}_{n}.npy"), S)


def pooltest(out):
    """The smoothed law of WELL-00005 is the truth; finite pools of its size are drawn from it."""
    pool = np.load(os.path.join(out, "cycle_errors.npz"))["WELL-00005_0.4"]
    h, m, C = bandwidth(pool), len(pool), {a: i for i, a in enumerate(t1.COLS)}

    def ratios(S):
        return [S[:, C["adapt"]].mean() / S[:, C[a]].mean() for a in ("M", "a=1.0", "NwT6", "NwW6")]

    def one(j):
        rng = np.random.default_rng([20261231, j])
        fresh = pool[rng.integers(0, m, m)] + h * rng.standard_normal(m)
        return ratios(iid_runs(fresh, 0.0, 2000, 200, rng))

    A = np.array([one(j) for j in range(12)])
    truth = ratios(iid_runs(pool, h, 2000, 1000, np.random.default_rng([20261231, 99])))
    print(
        f"Smoothed law of WELL-00005 as the truth, N = 2000; ratio of slope MSE, selected exponent / other arm"
    )
    print(f"{'other arm':22s}" + "".join(f"{a:>9s}" for a in ("M", "a=1", "NwT6", "NwW6")))
    print(f"{'errors from the law':22s}" + "".join(f"{v:9.3f}" for v in truth))
    print(f"{f'12 pools of {m}: mean':22s}" + "".join(f"{v:9.3f}" for v in A.mean(0)))
    print(f"{'  smallest':22s}" + "".join(f"{v:9.3f}" for v in A.min(0)))
    print(f"{'  largest':22s}" + "".join(f"{v:9.3f}" for v in A.max(0)))


def tables(out, tex):
    C, A = {a: i for i, a in enumerate(t1.COLS)}, {a: i for i, a in enumerate(ARMS)}
    src = "% generated by scripts/wells3w_cycles.py from results/" + os.path.basename(os.path.normpath(out))
    rows, pair, block = [], [], []
    for w in WELLS:
        for n in (500, 2000):
            for kind in ("raw", "smooth"):
                S = np.load(os.path.join(out, f"letter_{kind}_{w}_{n}.npy"))
                m = S.mean(0)
                r = m / m[0]
                b = t1.K0 + int(np.argmin(m[t1.K0 : t1.K0 + len(GRID)]))
                lab = f"{w[-2:]} & {n} & {kind}"
                rows.append(
                    f"{lab} & {r[1]:.3f} & {r[C['a=1.0']]:.3f} & {r[b]:.3f} ({GRID[b - t1.K0]:g}) & {r[C['adapt']]:.3f} ({m[C['alpha']]:.2f}) & {r[C['NwT6']]:.3f} & {r[C['NwW6']]:.3f}"
                    + r" \\"
                )
                q = [t1.ratio_se(S[:, C["adapt"]], S[:, j]) for j in (1, b, C["a=1.0"], C["NwT6"], C["NwW6"])]
                pair.append(lab + " & " + " & ".join(f"{v:.3f} ({s:.3f})" for v, s in q) + r" \\")
        for n in (200, 400):
            for pr in PROMS:
                S = np.load(os.path.join(out, f"block_{w}_{pr}_{n}.npy"))
                m = S.mean(0)
                block.append(
                    f"{w[-2:]} & {n} & {pr} & "
                    + " & ".join(
                        f"{m[A[a]] / m[0]:.2f}" for a in ("Hub", "M", "a=1", "adapt", "NwT6", "NwW6")
                    )
                    + r" \\"
                )

    def write(name, spec, head, body):
        lines = [
            src,
            rf"\begin{{tabular}}{{{spec}}}",
            r"\toprule",
            head + r" \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
        ]
        with open(os.path.join(tex, name), "w") as f:
            f.write("\n".join(lines) + "\n")

    write(
        "wells_iid.tex",
        "lllcccccc",
        r"Well & $N$ & Pool & M & $a=1$ & best $a$ & selected $\hat a$ & Newey transf. & Newey weighted",
        rows,
    )
    write(
        "wells_iid_paired.tex",
        "lllccccc",
        r"Well & $N$ & Pool & M & best fixed $a$ & $a=1$ & Newey transf. & Newey weighted",
        pair,
    )
    write(
        "wells_block.tex",
        "lllcccccc",
        r"Well & $N$ & Threshold & Huber & M & $a=1$ & selected & Newey transf. & Newey weighted",
        block,
    )


def denom(out):
    """Same samples, same basis at alpha = 0, two denominators of the one-step update."""
    z = np.load(os.path.join(out, "cycle_errors.npz"))
    print(
        "One step from Huber, tau = Huber psi, alpha = 0, block design, prominence 0.4, N = 200, 1000 replicates"
    )
    print(
        "denominator: J = b'F^{-1}b (used everywhere above) or D = symmetric difference of the fitted psi, half-width 0.5 MAD n^{-1/5}"
    )
    print(
        f"{'well':11s}{'MSE J / Hub':>13s}{'MSE D / Hub':>13s}{'max J':>8s}{'max D':>8s}{'D/J < 0.2':>11s}   (max = largest |slope| / RMS slope of Hub)"
    )
    for wi, w in enumerate(WELLS):
        e, ln = z[f"{w}_0.4"], z[f"{w}_0.4_len"]
        rec, n = np.split(e, np.cumsum(ln)[:-1]), 200
        rng = np.random.default_rng([20261228, wi, 4, n])
        S, q = np.empty((1000, 3)), np.empty(1000)
        for k in range(1000):
            X, y = block_sample(rec, n, rng)
            inv = np.linalg.inv(X.T @ X)
            hub = irls(X, y, inv @ (X.T @ y), w_hub)
            r = y - X @ hub
            s = mad(r)
            u, d = r / s, 0.5 * n**-0.2 / 1.4826
            Phi, dPhi = columns(u, SPECS_PATP[0], n**-0.2, TAU_H)
            Pc = Phi - Phi.mean(0)
            F = Pc.T @ Pc / n
            h = np.linalg.solve(F + 1e-10 * np.trace(F) * np.eye(4), dPhi.mean(0))
            J, D = float(h @ dPhi.mean(0)), float(np.mean(columns(u, SPECS_PATP[0], d, TAU_H)[1] @ h))
            g = s * inv @ (X.T @ (Pc @ h))
            S[k], q[k] = [hub[1] ** 2, (hub + g / J)[1] ** 2, (hub + g / D)[1] ** 2], D / J
        m, top = S.mean(0), np.sqrt(S.max(0) / S[:, 0].mean())
        print(
            f"{w:11s}{m[1] / m[0]:13.2f}{m[2] / m[0]:13.2f}{top[1]:8.1f}{top[2]:8.1f}{np.mean(q < 0.2):11.3f}"
        )


def ar(src, out):
    import pandas as pd

    def one(p):
        b = os.path.basename(p)
        ch = "P-MON-CKP" if "WELL-00010" in b else "P-TPT"
        v = pd.read_parquet(p, columns=[ch])[ch]
        if v.isna().mean() > 0.05:
            return None
        x = v.interpolate(limit_direction="both").resample("15s").mean().interpolate().to_numpy()
        n = len(x) // 2
        if min((np.diff(h) != 0).mean() for h in (x[:n], x[n:])) < 0.5:
            return None
        x = (x - x.mean()) / x.std()
        q = 5
        V = np.lib.stride_tricks.sliding_window_view
        try:
            F = [
                fit_all(np.column_stack([np.ones(len(M)), M[:, :-1]]), M[:, -1])
                for M in (V(h, q + 1) for h in (x[:n], x[n:]))
            ]
        except np.linalg.LinAlgError:
            return None
        K = np.cov(V(x, q).T)
        d = {a: (F[0][a] - F[1][a])[1:] for a in ARMS[:-1]}
        return [b.split("_")[1]] + [float(d[a] @ K @ d[a]) for a in ARMS[:-1]]

    with ThreadPoolExecutor(6) as ex:
        R = [r for r in ex.map(one, sorted(glob.glob(os.path.join(src, "4_*.parquet")))) if r]
    W = np.array([r[0] for r in R])
    Z = np.log(np.array([r[1:] for r in R]))
    rng = np.random.default_rng(2)
    print(
        "AR(5) of the 15 s pressure series: disagreement of coefficients between the two halves of a record, median ratio [95 % bootstrap by record]"
    )
    for w in ("all",) + tuple(sorted(set(W))):
        q = Z if w == "all" else Z[W == w]
        if len(q) < 20:
            continue
        g = lambda i, j: (
            lambda d: f"{np.exp(np.median(d)):.2f} [{', '.join('%.2f' % np.exp(t) for t in np.quantile([np.median(rng.choice(d, len(d))) for _ in range(500)], [.025, .975]))}]"
        )(q[:, i] - q[:, j])
        print(
            f"{w:11s}n={len(q):3d}  Hub/OLS {g(2, 0)}  M/OLS {g(3, 0)}  adapt/OLS {g(4, 0)}  adaptH/OLS {g(5, 0)}  adapt/M {g(4, 3)}"
        )


def well14(src, out):
    import pandas as pd
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import detrend, find_peaks

    rows = []
    for p in sorted(glob.glob(os.path.join(src, "3_WELL-00014_*.parquet"))):
        d = pd.read_parquet(p, columns=["P-TPT", "QGL", "ABER-CKP"]).interpolate(limit_direction="both")
        x = detrend(uniform_filter1d(d["P-TPT"].to_numpy(float), 121))
        pk, _ = find_peaks(-x, prominence=0.5 * np.subtract(*np.quantile(x, [0.95, 0.05])), distance=900)
        rows += [
            (os.path.basename(p), (b - a) / 60, d.QGL.iloc[a:b].mean(), d["ABER-CKP"].iloc[a:b].mean())
            for a, b in zip(pk[:-1], pk[1:])
        ]
    C = pd.DataFrame(rows, columns=["file", "period_min", "qgl", "ckp"])
    C.to_csv(os.path.join(out, "well14_cycles.csv"), index=False)
    rng = np.random.default_rng(14)
    ix = [np.array(v) for v in C.groupby("file").indices.values()]
    y = C.period_min.to_numpy()
    print(
        f"WELL-00014, class 3: {len(C)} cycles in {len(ix)} records; gas-lift rate {C.qgl.min():.2f}..{C.qgl.max():.2f} m3/s; slope of period (min per m3/s), bootstrap by record"
    )
    for nm, c in (("QGL", ["qgl"]), ("QGL + CKP", ["qgl", "ckp"])):
        X = np.column_stack([np.ones(len(C)), C[c] - C[c].mean()])
        f = fit_all(X, y)
        e = y - X @ f["OLS"]
        a = sum((e[i][1:] * e[i][:-1]).sum() for i in ix) / sum((e[i][:-1] ** 2).sum() for i in ix)
        B = []
        for _ in range(500):
            j = np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))])
            g = fit_all(X[j], y[j])
            B.append([g[k][1] for k in ARMS[:-1]])
        B = np.array(B)
        print(
            f"  {nm:10s} residual skewness {moments(e)[0]:.2f}, excess kurtosis {moments(e)[1]:.2f}, lag-1 {a:.2f}"
        )
        [
            print(
                f"    {k:7s}{f[k][1]:8.1f}  sd {B[:, i].std():5.1f}  95 % [{np.quantile(B[:, i], .025):.1f}, {np.quantile(B[:, i], .975):.1f}]"
            )
            for i, k in enumerate(ARMS[:-1])
            if k in ("OLS", "Hub", "M", "adapt", "adaptH")
        ]


if __name__ == "__main__":
    {
        "pool": pool,
        "run": run,
        "collect": collect,
        "denom": denom,
        "letter": letter,
        "pooltest": pooltest,
        "tables": tables,
        "ar": ar,
        "well14": well14,
    }[sys.argv[1]](*sys.argv[2:])
