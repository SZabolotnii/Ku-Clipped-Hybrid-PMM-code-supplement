"""Paired factorial contrasts with familywise adjustment for the ten locked contrasts."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta, norm

import cusp_ablation as ab
from cusp_summary import paired, write
from cusp_validate import NAMES
import cusp_mc as mc


def collect(path):
    root = path/"ablation"
    info = json.loads((root/"run.json").read_text())
    assert info["seed"]==20261231
    for fn, digest in info["sha256"].items():
        target = Path(__file__).parent/fn
        if not target.exists():
            target = mc.TRACK/"scripts"/fn
        assert sha256(target.read_bytes()).hexdigest()==digest
    main, desc = [], []
    for n, li, reps in ab.GRID:
        with np.load(root/f"check_{li}_{n}.npz") as data:
            x, ids, ols, z = (data[k] for k in ("sse","ids","ols","z"))
            assert list(data["rules"])==ab.RULES
        assert x.shape==(reps,24) and np.isfinite(x).all()
        assert np.isfinite(z).all() and np.isfinite(ols).all()
        on = z>np.sqrt(np.log(n))
        assert np.all(ids[~on,2:]==ids[~on,:1])
        assert np.all(ids[:,2]==ids[:,0])
        for offset in [2,5,8]:
            assert np.all(ids[:,offset:offset+3]//8==ids[:,[offset]]//8)
        v = x[np.arange(reps)[:,None],ids]
        for j,r in enumerate(ab.RULES):
            for k,q in enumerate(ab.RULES):
                if j==k:
                    continue
                count = int((ids[:,j]!=ids[:,k]).sum())
                upper = 1. if count==reps else beta.ppf(.95,count+1,reps-count)
                ratio, se = paired(v[:,j],v[:,k])
                locked = ((r,q)==("min_old","old") and (li==0 or (li==2 and n>=2000))
                          or (r,q)==("joint_cv","min_old") and li==2 and n>=2000)
                zcrit = norm.ppf(.9975 if locked else .975)
                row = dict(law=NAMES[li],n=n,R=reps,rule=r,comparator=q,ratio=ratio,mcse=se,
                           lo=ratio-zcrit*se,hi=ratio+zcrit*se,adjusted=int(locked),
                           changes=count,prob_upper=upper,triggers=int(on.sum()),
                           over_OLS=v[:,j].mean()/ols.mean(),mean_a=ab.cs.GRID[ids[:,j]%8].mean(),
                           freq_c1=(ids[:,j]<8).mean(),freq_half=((ids[:,j]>=8)&(ids[:,j]<16)).mean(),
                           freq_small=(ids[:,j]>=16).mean())
                desc.append(row)
                if locked:
                    main.append(row)
    assert len(main)==10
    write(path/"ablation_all.csv",desc)
    write(path/"ablation_primary.csv",main)
    for r in main:
        print(r["law"],r["n"],r["rule"],r["comparator"],
              *(round(r[k],6) for k in ("ratio","lo","hi")),r["changes"])


if __name__=="__main__":
    collect(Path(sys.argv[1]))
