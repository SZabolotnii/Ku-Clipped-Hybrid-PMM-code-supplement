"""E6 control: does the gain on the barometer residuals come from an atom at zero?

The pool of e6_rflymad.py is a residual from a centred moving median over 101 samples. A median
over an odd window is one of the observations, so the residual is exactly zero whenever the
observation is its own window median. The pool therefore has an atom at zero that the noise itself
need not have, and condition (B3) of the Letter (a bounded density) fails.

Not registered in advance: written on 2026-12-28 after the atom was found, and after a first look
at the same comparison with other seeds. The criterion is that of E6: adaptive / M paired
ratio + 2 SE < 1 at some N >= 2000.

Arms of the pool (estimators and design as in E6, table1_mc.one_rep unchanged):
  raw         the E6 pool as it was used
  nozero      the pool without the exact zeros
  nozero_s    nozero plus normal noise of Silverman's bandwidth (a smoothed law)
All arms share the regressors and the uniform and normal draws of a replicate.

Usage:
  e6_zero_atom.py run <e6_pool.npy> <out_dir> <R> <N list> [workers]
  e6_zero_atom.py collect <out_dir>
The pool is derived from RflyMAD (non-commercial licence) and is not redistributed.
"""
import glob
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool

import numpy as np

from baselines_mc import GRID, P
from table1_mc import COLS, K0, one_rep, ratio_se

ARMS = ("raw", "nozero", "nozero_s")
SEED = 20261228
STEP = 50


def pools(path):
    raw = np.load(path)
    nz = raw[raw != 0.0]
    iqr = np.subtract(*np.quantile(nz, [0.75, 0.25]))
    h = 0.9 * min(nz.std(), iqr / 1.34) * len(nz) ** -0.2
    return {"raw": (raw, 0.0), "nozero": (nz, 0.0), "nozero_s": (nz, h)}


def chunk(job):
    path, arm, n, k0, k1 = job
    pool, h = pools(path)[arm]
    out = np.empty((k1 - k0, len(COLS)))
    for k in range(k0, k1):
        rng = np.random.default_rng([SEED, n, k])
        x = rng.standard_normal((n, P - 1))
        e = pool[(rng.random(n) * len(pool)).astype(int)] + h * rng.standard_normal(n)
        out[k - k0] = one_rep(np.column_stack([np.ones(n), x]), e)
    return out


def run(path, out_dir, R, ns, workers):
    os.makedirs(out_dir, exist_ok=True)
    ps = pools(path)
    raw, nz = ps["raw"][0], ps["nozero"][0]
    with open(os.path.join(out_dir, "e6_zero_atom_pool.txt"), "w") as f:
        f.write(f"residuals {len(raw)}, exact zeros {len(raw) - len(nz)} "
                f"(share {1 - len(nz) / len(raw):.4f})\n")
        f.write(f"smoothing bandwidth of nozero_s: {ps['nozero_s'][1]:.4f}\n")
        f.write("density near zero, share of |e| < w over 2w:\n")
        for w in (0.02, 0.05, 0.1, 0.2):
            f.write(f"  w = {w:4.2f}: raw {np.mean(np.abs(raw) < w) / (2 * w):.3f}, "
                    f"nozero {np.mean(np.abs(nz) < w) / (2 * w):.3f}\n")
    with Pool(workers) as pl:
        for n in ns:
            for arm in ARMS:
                jobs = [(path, arm, n, k, min(k + STEP, R)) for k in range(0, R, STEP)]
                res = np.concatenate(pl.map(chunk, jobs, chunksize=1))
                np.save(os.path.join(out_dir, f"za_{arm}_{n}_{R}.npy"), res)
            print("E6 zero atom", n, "done", flush=True)


def load(out_dir):
    """[(N, R, arm, per-replicate results)], ordered by N and arm."""
    rows = []
    for p in glob.glob(os.path.join(out_dir, "za_*.npy")):
        arm, n, R = os.path.basename(p)[3:-4].rsplit("_", 2)
        rows.append((int(n), int(R), arm, np.load(p)))
    return sorted(rows, key=lambda r: (r[0], ARMS.index(r[2])))


def collect(out_dir):
    fixed = slice(K0, K0 + len(GRID))
    ia, it, iw = (COLS.index(c) for c in ("adapt", "NwT6", "NwW6"))
    met = {a: False for a in ARMS}
    print("E6 control: slope MSE / OLS slope MSE, and paired ratios of the adaptive estimator (SE)\n")
    print(f"{'N':>5s} {'pool':>9s}{'M':>7s}{'a=1':>7s}{'best':>14s}{'adapt':>14s}"
          f"{'/ M':>16s}{'/ a=1':>16s}{'/ NwT6':>16s}{'/ NwW6':>16s}")
    for n, _, arm, res in load(out_dir):
        m = res.mean(0)
        r = m / m[0]
        kb = int(np.argmin(m[fixed]))
        one = K0 + len(GRID) - 1
        pr = [ratio_se(res[:, ia], res[:, j]) for j in (1, one, it, iw)]
        print(f"{n:5d} {arm:>9s}{r[1]:7.3f}{r[one]:7.3f}{r[K0 + kb]:7.3f} [{GRID[kb]:.3f}]"
              f"{r[ia]:7.3f}  [{m[COLS.index('alpha')]:.2f}]"
              + "".join(f"{v:9.4f} ({s:.4f})"[-16:].rjust(17) for v, s in pr))
        if n >= 2000 and pr[0][0] + 2 * pr[0][1] < 1:
            met[arm] = True
    print("\nE6 criterion (adaptive / M + 2 SE < 1 at some N >= 2000):")
    for a in ARMS:
        print(f"  {a:>9s}: {'met' if met[a] else 'not met'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), [int(v) for v in sys.argv[5].split(",")],
            int(sys.argv[6]) if len(sys.argv) > 6 else os.cpu_count())
    elif sys.argv[1] == "collect":
        collect(sys.argv[2])
