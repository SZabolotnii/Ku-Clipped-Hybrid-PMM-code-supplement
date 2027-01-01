"""Build cellwise paired results from stored arrays, checking historical matches."""
from pathlib import Path
import csv
import json
import sys
from hashlib import sha256

import numpy as np
import cusp_mc as mc
import cusp_selector as cs
import cusp_validate as val
import sensitivity_mc as sens

RULES = cs.RULES+val.GATED


def write(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(a,b):
    r = a.mean()/b.mean()
    se = (a-r*b).std(ddof=1)/b.mean()/np.sqrt(len(a))
    return r, se


def rows(group):
    return val.validation() if group=="fresh" else mc.blocks(group)


def cell(out, group, n, li, reps):
    key = f"{group}_{li}_{n}"
    with np.load(out/"validation"/(key+".npz")) as gated:
        z, gid = gated["z"], gated["gated"]
        assert tuple(gated["rules"])==val.GATED
        if group=="fresh":
            base, sse, old, bench = (gated[v] for v in ("base","sse","picks","bench"))
    if group!="fresh":
        with np.load(out/"replay"/(key+".npz")) as sim:
            base, sse, old = sim["base"], sim["sse"], sim["picks"]
            assert tuple(sim["rules"])==cs.RULES
            assert np.array_equal(sim["c"],cs.C) and np.array_equal(sim["a"],cs.GRID)
        ref = mc.historical(group,n,li,reps)
        bench = ref[:,12:14] if ref is not None else None
    assert len(base)==len(sse)==len(z)==reps
    assert np.isfinite(sse).all() and np.isfinite(z).all() and np.isfinite(base).all()
    triggered = z>np.sqrt(np.log(n))
    ids = np.column_stack([old, gid])
    assert np.all((ids>=0)&(ids<sse.shape[1]))
    assert (gid[~triggered]==old[~triggered,:1]).all()
    assert np.isin(gid[triggered,0]//cs.N_A, val.eligible(n,5)).all()
    label = val.NAMES[li] if group!="e5" else sens.label(sens.cells()[li]).strip()
    info = dict(cell=key,group=group,law=label,n=n,R=reps)
    losses = dict(zip(RULES,sse[np.arange(reps)[:,None], ids].T))
    losses.update(OLS=base[:,0],M=base[:,1],Huber=base[:,2],integer=sse[:,cs.N_A-1])
    if bench is not None:
        losses.update(T6=bench[:,0], W6=bench[:,1])
    if group=="e7" and n<=2000:
        asm = np.genfromtxt(mc.HIST/"e7_per_rep"/f"asm_{li}_{n}_{reps}.txt",skip_header=1)[:,0]
        if len(asm)!=reps:
            raise AssertionError(key)
        losses["asm"] = asm
    return info, sse, ids, triggered, losses


def verify_replay(out):
    log = []
    for group in ("e7","e5"):
        maxerr, count = 0., 0
        for n, li, reps in rows(group):
            ref = mc.historical(group,n,li,reps)
            with np.load(out/"replay"/f"{group}_{li}_{n}.npz") as a:
                pick, x = a["picks"][:,0], a["sse"]
                test = np.column_stack((a["base"][:,:2], x[:,:8], x[np.arange(reps),pick],
                                        cs.GRID[pick]))
            np.testing.assert_array_equal(test[:,11],ref[:,11])
            np.testing.assert_allclose(test,ref[:,:12],rtol=1e-7,atol=1e-10)
            maxerr = max(maxerr, float(np.max(abs(test-ref[:,:12]))))
            count += reps
        log.append(f"[PASS] {group}: {count} original choices matched, max abs diff {maxerr:.5g}.")
    for filename, w in [(mc.TRACK/"results/generating_2026-11-12/mc_adaptive_largeN_bisquare.txt",0),
                        (mc.HIST/"selector/mc_adaptive_largeN_bisquare_delta0.2.txt",2)]:
        records = [s.split("|") for s in filename.read_text().splitlines()
                   if "|" in s and "mean alpha" not in s]
        assert len(records)==len(mc.LARGE)
        count = 0
        for record,(n,li,reps) in zip(records,mc.LARGE):
            with np.load(out/"replay"/f"large_{li}_{n}.npz") as a:
                ids = a["picks"][:,w]
                x = a["sse"]
                ols, pilot = a["base"].mean(0)[:2]
                values = [pilot/ols, *list(x[:,8*w:8*w+8].mean(0)/ols),
                          x[np.arange(reps),ids].mean()/ols]
                printed = [record[0].split()[-2],*record[1].split(),record[2].split()[0]]
                assert [f"{v:.3f}" for v in values]==printed, (li,n,w,values,printed)
                assert f"{cs.GRID[ids%8].mean():.2f}"==record[3].split()[0]
                count += len(values)+1
        log.append(f"[PASS] large c={cs.C[w]}: {count} printed values matched.")
    for folder in ("replay","validation"):
        data = json.loads((out/folder/"run.json").read_text())
        for fn, digest in data["sha256"].items():
            f = Path(__file__).parent/fn
            if not f.exists():
                f = mc.TRACK/"scripts"/fn
            assert sha256(f.read_bytes()).hexdigest()==digest, str(f)
        log.append(f"[PASS] {folder}: script checksums matched.")
    return log


def collect(out, dest):
    log = verify_replay(out)
    summary, pairs, fixed, selections, primary = [], [], [], [], []
    for group in ("fresh", "e7", "large", "e5"):
        count = nr = 0
        for n,li,reps in rows(group):
            meta,x,ids,screen,losses = cell(out,group,n,li,reps)
            count += 1
            nr += reps
            means = x.mean(0)
            oracle = means.argmin()
            for k, v in enumerate(means):
                fixed.append(dict(**meta,a=cs.GRID[k%8],c=cs.C[k//8],
                                  sse=v,over_OLS=v/losses["OLS"].mean(),best=int(k==oracle)))
            for j, rule in enumerate(RULES):
                y = losses[rule]
                sel = ids[:,j]
                r,se = paired(y, losses["old"])
                info = dict(**meta,rule=rule,sse=y.mean(),over_OLS=y.mean()/losses["OLS"].mean(),
                            over_old=r,mcse=se,lo=r-1.96*se,hi=r+1.96*se,over_best=y.mean()/means[oracle],
                            best_a=cs.GRID[oracle%8],best_c=cs.C[oracle//8],
                            mean_a=cs.GRID[sel%8].mean(),freq_c1=(sel<8).mean(),
                            freq_half=((sel>=8)&(sel<16)).mean(),freq_small=(sel>=16).mean(),
                            trigger=screen.mean(),changed=int(np.sum(sel!=ids[:,0])))
                summary.append(info)
                for k, freq in enumerate(np.bincount(sel,minlength=x.shape[1])):
                    selections.append(dict(**meta,rule=rule,a=cs.GRID[k%8],c=cs.C[k//8],count=freq))
                if group=="fresh" and rule=="GateCV" and (li==0 or li==2 and n>=2000):
                    threshold = 1.01 if li==0 else 1.
                    primary.append(dict(**info,threshold=threshold,passed=int(info["hi"]<threshold)))
                for comparator, comp in losses.items():
                    if comparator==rule:
                        continue
                    ok = np.isfinite(comp)
                    rr,ss = paired(y[ok],comp[ok])
                    pairs.append(dict(**meta,rule=rule,comparator=comparator,n_pairs=int(ok.sum()),
                                      ratio=rr,mcse=ss,lo=rr-1.96*ss,hi=rr+1.96*ss))
        log.append(f"[PASS] {group}: {count} cells, {nr} replications, all rules finite.")
    assert len(primary)==7
    log.append(f"[RESULT] primary bounds met {sum(r['passed'] for r in primary)}/7 (pointwise).")
    dest.mkdir(exist_ok=False)
    for fn, data in [("summary",summary),("paired",pairs),("primary",primary),("fixed",fixed),
                     ("choices",selections)]:
        write(dest/(fn+".csv"), data)
    (dest/"checks.txt").write_text("\n".join(log)+"\n")
    print("\n".join(log))


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]))
