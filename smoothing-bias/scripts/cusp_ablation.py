"""Independent paired factorial comparison of screened width and exponent rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

import cusp_selector as cs
import cusp_validate as val
import table1_mc as e7

GRID = [(n, li, 5000) for n in (32000, 8000, 2000, 500) for li in (0, 2)] + [
       (n, li, 2500) for n in (8000, 2000) for li in (1, 11)]
RULES = ["old","cv"] + [w+"_"+a for w in ("base","min","joint") for a in ("old","plug","cv")]


def select(z, n, P, picks, scores):
    indices = [picks[0],picks[cs.RULES.index("cv")]]
    if z<=np.sqrt(np.log(n)):
        return indices+[picks[0]]*9
    joint, low, _ = val.screened(z,n,P,picks,scores)
    for w in (0,low//cs.N_A,joint//cs.N_A):
        indices.extend(w*cs.N_A + scores[:,w].argmin(1))
    assert indices[5]==low and indices[-1]==joint
    return indices


def run(job):
    n,li,j,m,state = job
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    law = e7.LAWS[li][1] if li<9 else e7.gen_gauss(1.25)
    sse = np.empty((m,24))
    ids = np.empty((m,len(RULES)),dtype=np.int16)
    z = np.empty(m)
    ols = np.empty(m)
    for i in range(m):
        x = rng.standard_normal((n,4)).astype(np.float32).astype(float)
        X = np.column_stack([np.ones(n),x])
        y = law(n,rng).astype(np.float32).astype(float)
        base,f,pick,score = cs.fit(X,y)
        _,fit,u,_ = val.pilot(X,y,4.685)
        if np.max(abs(fit[1:]-base[1])) > 1e-10:
            raise AssertionError("pilot mismatch")
        z[i] = val.peak(u)
        ols[i] = base[0] @ base[0]
        sse[i] = (f*f).sum(1)
        ids[i] = select(z[i],n,5,pick,score)
    return (n,li,j), (ols,sse,ids,z)


def jobs():
    for n,li,reps in GRID:
        rng = np.random.default_rng([20261231,li,n])
        law = e7.LAWS[li][1] if li<9 else e7.gen_gauss(1.25)
        for j in range(0,reps,500):
            yield n,li,j,500,rng.bit_generator.state
            if j+500<reps:
                for _ in range(500):
                    rng.standard_normal((n,4))
                    law(n,rng)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    paths = [Path(mod.__file__) for mod in [cs,val,e7,val.bm]]+[Path(__file__)]
    info = dict(seed=20261231, python=sys.version, numpy=np.__version__,
                sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in paths})
    (a.out/"run.json").write_text(json.dumps(info,indent=2)+"\n")
    t0 = monotonic()
    parts = {(n,li):{} for n,li,_ in GRID}
    sizes = {(n,li):r for n,li,r in GRID}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks = [pool.submit(run,j) for j in jobs()]
        for task in as_completed(tasks):
            (n,li,offset), block = task.result()
            here = parts[n,li]
            here[offset] = block
            if len(here)*500==sizes[n,li]:
                arr = [np.concatenate(v) for v in zip(*(here[j] for j in sorted(here)))]
                with (a.out/f"check_{li}_{n}.npz").open("xb") as fh:
                    np.savez_compressed(fh,ols=arr[0],sse=arr[1],ids=arr[2],z=arr[3],rules=RULES)
                print(f"{monotonic()-t0:.1f}s n={n} law={li} ready",flush=True)


if __name__=="__main__":
    main()
