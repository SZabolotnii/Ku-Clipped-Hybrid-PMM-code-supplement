"""Reproduce E7, E5 and the large-n bisquare stream; optionally evaluate fresh E7."""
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
import cusp_selector as cs

TRACK = Path(bm.__file__).resolve().parents[1]
HIST = TRACK/"results"/"letter_2026-11-13"
NAMES = ("Gaussian", "Laplace", "GG(0.7)", "t3", "Bimodal", "Gamma(4)",
         "Gaussian+5%", "Gamma(4)+5%", "Bimodal+5%")
LARGE = [(n, li, reps) for n, reps in [(2000, 1000), (8000, 600), (32000, 300)]
         for li in (0, 1, 3, 2)]


def blocks(group):
    if group == "e5":
        return [(2000, i, 2000) for i in range(len(sens.cells()))]
    if group == "large":
        return LARGE
    return [(n, i, reps) for n, reps in [(500, 2000), (2000, 2000), (8000, 1000)]
            for i in range(len(NAMES))]


def draw(rng, group, n, li):
    x = rng.standard_normal((n, bm.P-1))
    if group == "e5":
        _, ci, frac, loc, one_sided, _ = sens.cells()[li]
        y = sens.draw(sens.CORES[ci][1], n, rng, frac, loc, one_sided)
    else:
        y = e7.LAWS[li][1](n, rng)
    if group == "large":
        rng.permutation(n)   # consumed by the historical two-fold comparison
    elif group != "e5":
        x, y = x.astype(np.float32).astype(float), y.astype(np.float32).astype(float)
    return np.column_stack([np.ones(n), x]), y


def jobs(group, out, fresh):
    rng = np.random.default_rng(20261115)
    for n, li, reps in blocks(group):
        if group == "large":
            state = rng.bit_generator.state
            for _ in range(reps):
                draw(rng, group, n, li)
        else:
            seed = [20261121, li] if group == "e5" else [fresh if group=="fresh" else 20261120, li, n]
            state = np.random.default_rng(seed).bit_generator.state
        yield group, n, li, reps, state, out


def historical(group, n, li, reps):
    if group == "e7":
        return np.load(HIST/"e7_per_rep"/f"t1_{li}_{n}_{reps}.npy")
    if group == "e5":
        return np.load(HIST/"e5_per_rep"/f"e5_{li}_{n}_{reps}.npy")
    return None


def run(job):
    group, n, li, reps, state, out = job
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    cutoff = 4.685*(sens.cells()[li][-1] if group == "e5" else 1.)
    ref = historical(group, n, li, reps)
    base = np.empty((reps, 3))
    sse = np.empty((reps, len(cs.C)*cs.N_A))
    picks = np.empty((reps, len(cs.RULES)), dtype=np.int16)
    scores = np.zeros((3, len(cs.C), cs.N_A))
    for k in range(reps):
        X, y = draw(rng, group, n, li)
        v, f, pick, score = cs.fit(X, y, cutoff)
        base[k] = np.sum(v*v, axis=1)
        sse[k] = np.sum(f*f, axis=1)
        picks[k] = pick
        scores += score/reps
    err = np.nan
    if ref is not None:
        old = np.column_stack((base[:, :2], sse[:, :cs.N_A], sse[np.arange(reps), picks[:, 0]],
                               cs.GRID[picks[:, 0]]))
        err = float(np.max(np.abs(old - ref[:, :old.shape[1]])))
        np.testing.assert_allclose(old, ref[:, :old.shape[1]], rtol=1e-7, atol=1e-10)
        np.testing.assert_array_equal(old[:, -1], ref[:, 11])
    name = f"{group}_{li}_{n}"
    with (out/f"{name}.npz").open("xb") as file:
        np.savez_compressed(file, base=base, sse=sse, picks=picks, scores=scores,
                            state=json.dumps(state), maxerr=err, rules=cs.RULES, c=cs.C, a=cs.GRID)
    return name, err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", nargs="+", choices=["e7","e5","large","fresh"], default=["e7","large","e5"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fresh-seed", type=int, default=20261230)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    scripts = [Path(__file__), Path(cs.__file__), Path(e7.__file__), Path(bm.__file__), Path(sens.__file__)]
    manifest = dict(groups=args.groups, fresh_seed=args.fresh_seed, python=sys.version, numpy=np.__version__,
                    sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in scripts})
    (out/"run.json").write_text(json.dumps(manifest, indent=2)+"\n")
    t0 = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in args.groups:
            for name, err in pool.map(run, jobs(group, out, args.fresh_seed)):
                print(f"{monotonic()-t0:.1f}s {name} max discrepancy {err:.3g}", flush=True)


if __name__ == "__main__":
    main()
