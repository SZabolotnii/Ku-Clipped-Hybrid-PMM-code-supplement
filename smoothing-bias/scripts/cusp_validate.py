"""Locked peak-screened rules on new streams and, separately, the discovery samples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import baselines_mc as bm
import sensitivity_mc as sens
import table1_mc as e7
import cusp_mc as mc
import cusp_selector as cs

EXTRA = (.6, .85, 1.25, 1.5)
GATED = ("GateCV", "GateOld", "GateFree")
NAMES = mc.NAMES + tuple(f"GG({v})" for v in EXTRA)


def validation():
    yield from mc.blocks("fresh")
    for li in range(4):
        yield 32000, li, 500
    for n in (2000, 8000):
        for li in range(9, 13):
            yield n, li, 1000


def peak(u):
    z = (u/(2*len(u)**(-.2)))**2
    k = np.maximum(1-z, 0.)**2*(1-7*z)
    norm = np.linalg.norm(k)
    return k.sum()/norm if norm else 0.


def eligible(n, P):
    ok = np.flatnonzero(cs.C*n**(-.2) >= 2*np.sqrt(P/n))
    return ok if ok.size else np.array([0])


def screened(z, n, P, picks, scores):
    if z <= np.sqrt(np.log(n)):
        return (picks[0],)*3
    ok = eligible(n, P)
    cv = scores[2, ok]
    i, j = np.unravel_index(cv.argmin(), cv.shape)
    return (ok[i]*cs.N_A+j, picks[ok[-1]], picks[cs.RULES.index("cv")])


def pilot(X, y, cutoff):
    inv = np.linalg.inv(X.T @ X)
    ols = inv @ (X.T @ y)
    hub = bm.irls(X, y, ols, bm.w_hub)
    fit = bm.irls(X, y, hub, lambda t: np.maximum(1-(t/cutoff)**2, 0.)**2)
    r = y-X @ fit
    s = bm.mad(r)
    if not s > 0:
        raise FloatingPointError("nonpositive MAD")
    return inv, fit, r/s, s


def fit_screened(X, y, cutoff=4.685):
    """Return the selected slopes and (a, c) for each screened rule."""
    _, fit, u, _ = pilot(X, y, cutoff)
    base, f, idx, scores = cs.fit(X, y, cutoff)
    np.testing.assert_allclose(fit[1:], base[1], atol=1e-10, rtol=1e-8)
    ids = screened(peak(u), *X.shape, idx, scores)
    return {rule:(f[k], cs.GRID[k%cs.N_A], cs.C[k//cs.N_A]) for rule, k in zip(GATED, ids)}


def benchmarks(X, inv, fit, u, s):
    out = []
    for basis in (e7.transformed(u, 6), e7.weighted(u, 6)):
        psi, den = bm.weights(*basis)
        beta = fit+s*inv @ (X.T @ psi)/den if den>1e-10 else fit
        out.append(np.sum(beta[1:]**2))
    return out


def job(args):
    out, group, n, li, reps = args
    name = f"{group}_{li}_{n}"
    fresh = group == "fresh"
    cutoff = 4.685*(sens.cells()[li][-1] if group == "e5" else 1.)
    extra = e7.gen_gauss(EXTRA[li-9]) if group=="fresh" and li>=9 else None
    rng = np.random.default_rng([20261230, li, n])
    checks = 0
    if fresh:
        base = np.empty((reps, 3))
        sse = np.empty((reps, len(cs.C)*cs.N_A))
        old = np.empty((reps, len(cs.RULES)), dtype=np.int16)
        bench = np.empty((reps, 2))
    else:
        with np.load(out.parent/"replay"/f"{name}.npz") as data:
            rng.bit_generator.state = json.loads(str(data["state"]))
            base, sse, old = data["base"], data["sse"], data["picks"]
        assert len(base) == reps
    picks = np.empty((reps, len(GATED)), dtype=np.int16)
    z = np.empty(reps)
    for k in range(reps):
        if extra:
            x = rng.standard_normal((n, bm.P-1)).astype(np.float32).astype(float)
            X = np.column_stack([np.ones(n), x])
            y = extra(n, rng).astype(np.float32).astype(float)
        else:
            X, y = mc.draw(rng, group, n, li)
        inv, fit, u, s = pilot(X, y, cutoff)
        z[k] = peak(u)
        score = None
        if fresh or z[k] > np.sqrt(np.log(n)):
            v, f, pick, score = cs.fit(X, y, cutoff)
            if fresh:
                base[k], sse[k], old[k] = (v*v).sum(1), (f*f).sum(1), pick
                bench[k] = benchmarks(X, inv, fit, u, s)
            else:
                np.testing.assert_array_equal(pick, old[k])
                np.testing.assert_allclose((f*f).sum(1), sse[k], atol=1e-10, rtol=1e-8)
            checks += 1
        if not np.isclose(base[k, 1], fit[1:] @ fit[1:], rtol=1e-8, atol=1e-10):
            raise AssertionError((name, k, "pilot mismatch"))
        picks[k] = screened(z[k], n, bm.P, old[k], score)
    more = dict(base=base, sse=sse, picks=old, bench=bench) if fresh else {}
    with (out/f"{name}.npz").open("xb") as fh:
        np.savez_compressed(fh, z=z, gated=picks, rules=GATED, **more)
    return name, checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new output folder next to replay/")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    scripts = (Path(__file__), Path(mc.__file__), Path(cs.__file__), Path(bm.__file__),
               Path(e7.__file__), Path(sens.__file__))
    info = dict(seed=20261230, python=sys.version, numpy=np.__version__,
                sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in scripts})
    (a.out/"run.json").write_text(json.dumps(info, indent=2)+"\n")
    t0 = monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for group in ("fresh", "e7", "large", "e5"):
            rows = validation() if group=="fresh" else mc.blocks(group)
            jobs = [(a.out, group, *row) for row in rows]
            for name, checks in pool.map(job, jobs):
                print(f"{monotonic()-t0:.1f}s {name} {checks} full fits", flush=True)


if __name__ == "__main__":
    main()
