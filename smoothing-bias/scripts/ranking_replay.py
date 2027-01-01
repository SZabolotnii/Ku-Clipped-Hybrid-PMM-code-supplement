"""Two diagnostic fits on the factorial stream. See PLAN.md before use.

The MAD fit must match all stored base-width losses and the screen. The
known-scale calculation uses the original draws before float32 rounding.
This reanalysis adds no independent samples to the simulation count.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import monotonic
import argparse
import csv
import json
import math
import sys

import numpy as np
from scipy.stats import norm

import cusp_ablation as ab
import cusp_validate as val
import cusp_selector as cs
import baselines_mc as bm
import table1_mc as e7

B = 4.685
HIST = Path(bm.__file__).resolve().parents[1]/"results"/"cusp_2026-12-30"/"ablation"


def irls(X,y,beta,fn):
    """Same algorithm as baselines_mc.irls, with a nonconvergence indicator."""
    s = bm.mad(y-X @ beta)
    for j in range(50):
        w = fn((y-X @ beta)/s)
        z = X*w[:, None]
        new = np.linalg.solve(X.T @ z,z.T @ y)
        if np.max(np.abs(new-beta))<1e-8:
            return new,0
        beta = new
    return beta,1


def fit(X,inv,beta,s,u,d,eta,regularized):
    n = len(u)
    phi,m,m2,diffs = cs.moments(u,B,[d,eta])
    mbar = m.mean(0)
    F = cs.covariance(mbar,m2.mean(0))
    rhs = diffs.mean(0)
    if regularized:
        w,naive = cs.weights(F,rhs,n)
    else:
        raw = np.linalg.solve(F,rhs.transpose(1,2,0)).transpose(2,0,1)
        J = (raw*rhs).sum(-1)
        if np.any(J<=0):
            raise ArithmeticError("nonpositive information")
        w,naive = raw/J[...,None],1/J
    transform = (inv @ (X.T @ (phi.T-mbar)))[1:]
    steps = np.einsum("pai,cai->cap",transform[:,cs.INDEX],w)
    losses = ((beta[1:]+s*steps)**2).sum(-1)
    if not np.all(np.isfinite(losses)):
        raise ArithmeticError("nonfinite loss")
    if regularized:
        return losses,naive.argmin(1),np.max(np.abs(transform[:,0]))*np.sqrt(n)
    corrected = cs.risk(w,F,rhs[1])[0]
    return losses[0],np.stack((naive[0],corrected))*s*s


def replay(job):
    n,li,j,m,state = job
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    law = e7.LAWS[li][1] if li<9 else e7.gen_gauss(1.25)
    c = math.sqrt(math.gamma(3/.7)/math.gamma(1/.7))
    scale = 1.75/c if li==2 else 1.
    with np.load(HIST/f"check_{li}_{n}.npz") as f:
        old,ref,zref,ids = (f[k][j:j+m] for k in ("ols","sse","z","ids"))
    eta_losses,eta_idx,diagnostic = np.zeros((m,8)),np.zeros(m,np.int16),np.zeros((m,5))
    known = li in (0,2)
    fixed,criteria = np.zeros((m,8)),np.zeros((m,2,8))
    for i in range(m):
        x0 = rng.standard_normal((n,4))
        y0 = law(n,rng)
        X = np.column_stack([np.ones(n),x0.astype(np.float32).astype(float)])
        y = y0.astype(np.float32).astype(float)
        inv = np.linalg.inv(X.T @ X)
        ols = inv @ (X.T @ y)
        hub,hcap = irls(X,y,ols,bm.w_hub)
        beta,bcap = irls(X,y,hub,bm.w_bi)
        r = y-X @ beta
        s = bm.mad(r)
        u = r/s
        z = val.peak(u)
        loss,idx,res = fit(X,inv,beta,s,u,n**(-.2),.15*n**(-.25),True)
        e1 = abs(ols[1:] @ ols[1:]-old[i])
        e2 = np.max(abs(loss[0]-ref[i,:8]))
        e3 = abs(z-zref[i])
        if max(e1,e2,e3)>1e-9 or idx[0]!=ids[i,0] or ((z>np.sqrt(np.log(n))) != (zref[i]>np.sqrt(np.log(n)))):
            raise ArithmeticError((li,n,j+i,idx[0],ids[i,0],e1,e2,e3))
        # Norm of the unscaled centered slope equation, and the OLS-rescaled version.
        centered = (X[:,1:]-X[:,1:].mean(0)).T @ bm.tau(u)/np.sqrt(n)
        diagnostic[i] = hcap,bcap,np.max(abs(centered)),res,max(e1,e2,e3)
        eta_losses[i],eta_idx[i] = loss[1],idx[1]
        if known:
            X[:,1:] = x0
            inv = np.linalg.inv(X.T @ X)
            ols = inv @ (X.T @ y0)
            v = (y0-X @ ols)/scale
            a = (v/B)**2
            derivative = (np.maximum(1-a,0.)*(1-5*a)).mean()
            if derivative <= 0:
                raise ArithmeticError("nonpositive pilot derivative")
            beta = ols+scale*(inv @ (X.T @ bm.tau(v)))/derivative
            u = (y0-X @ beta)/scale
            fixed[i],criteria[i] = fit(X,inv,beta,scale,u,.125,1/128,False)
    d = dict(eta_losses=eta_losses,eta_idx=eta_idx,diagnostic=diagnostic)
    if known:
        d.update(fixed=fixed,criteria=criteria)
    return (n,li,j),d


def contrast(x,y):
    r = x.mean()/y.mean()
    se = (x-r*y).std(ddof=1)/(np.sqrt(len(x))*y.mean())
    t = norm.ppf(.975)*se
    return dict(ratio=r,se=se,lo=r-t,hi=r+t)


def write(path,rows):
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(out):
    refrows,knownrows,diag,by_basis = [],[],[],[]
    for n,li,R in ab.GRID:
        with np.load(HIST/f"check_{li}_{n}.npz") as f:
            x,ids,z = f["sse"],f["ids"],f["z"]
            assert list(f["rules"])==ab.RULES
        main = dict(law=val.NAMES[li],n=n,R=R)
        ii = np.arange(R)
        with np.load(out/"replay"/f"more_{li}_{n}.npz") as f:
            v = f["diagnostic"]
            diag.append(dict(**main,hub_cap=int(v[:,0].sum()),bi_cap=int(v[:,1].sum()),
                             residual_med=np.median(v[:,2]),residual_q95=np.quantile(v[:,2],.95),
                             residual_max=v[:,2].max(),rescaled_q95=np.quantile(v[:,3],.95),
                             max_check=v[:,4].max()))
            eta = f["eta_losses"][ii,f["eta_idx"]]
            old = x[ii,ids[:,0]]
            gated = x[ii,ids[:,ab.RULES.index("min_old")]]
            change = z>np.sqrt(np.log(n))
            for name,a in (("direct",eta),("triggered",np.where(change,eta,old))):
                refrows.append(dict(**main,rule=name,against="min_old",triggers=change.sum(),
                                    **contrast(a,gated)))
            if li not in (0,2):
                continue
            a = f["fixed"]
            pick = f["criteria"].argmin(2)
            naive,corr = a[ii,pick[:,0]],a[ii,pick[:,1]]
            for key,u,w in [("fixed",a[:,4],a[:,2]),("selected",naive,corr)]:
                knownrows.append(dict(**main,comparison=key,**contrast(u,w),
                                      naive_58=np.mean(pick[:,0]==4),
                                      corr_14=np.mean(pick[:,1]==2)))
            nums = f["criteria"].mean(0)
            for k,alpha in enumerate(cs.GRID):
                by_basis.append(dict(**main,basis=alpha,n_mse_over_4=a[:,k].mean()*n/4,
                    se=a[:,k].std(ddof=1)*n/(4*np.sqrt(R)),mean_naive=nums[0,k],
                    mean_corrected=nums[1,k],prob_naive=np.mean(pick[:,0]==k),
                    prob_corrected=np.mean(pick[:,1]==k)))
    write(out/"reference.csv",refrows)
    write(out/"pilot.csv",diag)
    write(out/"known.csv",knownrows)
    write(out/"known_bases.csv",by_basis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summary(args.out)
        return
    target = args.out/"replay"
    hist = json.loads((HIST/"run.json").read_text())
    if hist["seed"]!=20261231 or hist["numpy"]!=np.__version__:
        raise RuntimeError("check generator and NumPy version")
    for name,digest in hist["sha256"].items():
        if sha256((Path(bm.__file__).parent/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(name)
    target.mkdir(parents=True,exist_ok=False)
    info = dict(history=hist,numpy=np.__version__,python=sys.version,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (target/"run.json").write_text(json.dumps(info,indent=2)+"\n")
    t0 = monotonic()
    parts = {(n,li):{} for n,li,_ in ab.GRID}
    sizes = {(n,li):r for n,li,r in ab.GRID}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(replay,b) for b in ab.jobs()]
        for fut in as_completed(tasks):
            (n,li,offset),block = fut.result()
            here = parts[n,li]
            here[offset] = block
            if len(here)*500==sizes[n,li]:
                arrays = {k:np.concatenate([here[i][k] for i in sorted(here)]) for k in block}
                with (target/f"more_{li}_{n}.npz").open("xb") as f:
                    np.savez_compressed(f,**arrays)
                print(f"{n=} {li=} after {monotonic()-t0:.1f} seconds",flush=True)
    summary(args.out)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
