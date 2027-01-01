"""Independent streams after retrospective exploration, at f667144. Run from repo root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import norm
import cusp_selector as cs
import cusp_validate as val
import cusp_mc as mc
out=Path(__file__).resolve().parent
cases=[(0,2000),(2,2000),(7,2000),(8,2000),(1,8000),(2,8000)]
R=2000
def run(job):
    i,n,b=job
    rng=np.random.default_rng([76584321,i,n,b])
    rows=[]
    for k in range(250):
        X,y=mc.draw(rng,'fresh',n,i)
        base,slopes,pick,scores=cs.fit(X,y)
        _,pilot,u,_=val.pilot(X,y,4.685)
        assert np.allclose(pilot[1:],base[1],rtol=1e-9,atol=1e-12)
        z=val.peak(u)
        joint,short,_=val.screened(z,n,5,pick,scores)
        triggered=z>np.sqrt(np.log(n))
        j=8*(short//8)
        assert j==(8 if triggered else 0)
        binary=j+(0 if triggered else 7)
        losses=(slopes*slopes).sum(axis=1)
        rows.append([mc.NAMES[i],n,250*b+k,z,short,binary,*losses[[short,binary,j,j+7,pick[0],joint]],*(base*base).sum(axis=1)])
    print(i,n,b,flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        blocks=list(pool.map(run,[(i,n,b) for i,n in cases for b in range(R//250)]))
    df=pd.DataFrame(sum(blocks,[]),columns='law n rep z short_id switch_id Short Switch a0 a1 Base Joint OLS Pilot Huber'.split())
    assert len(df)==R*len(cases) and np.isfinite(df.iloc[:,1:]).all().all()
    df.to_csv(out/'paired.csv.gz',index=False)
    results=[]
    for (law,n),g in df.groupby(['law','n'],sort=False):
        for ref in ['Switch','a1','a0','Base','Joint','Pilot','Huber','OLS']:
            x,y=g.Short,g[ref]
            r=x.mean()/y.mean()
            se=(x-r*y).std()/np.sqrt(R)/y.mean()
            # Primary family: six short vs switch comparisons. Other results descriptive.
            h=norm.ppf(1-.025/(len(cases) if ref=='Switch' else 1))*se
            results.append([law,n,ref,R,(g.short_id!=g.switch_id).sum(),(g.short_id>=8).mean(),100*(r-1),100*se,100*(r-1-h),100*(r-1+h)])
    d=pd.DataFrame(results,columns='law n reference R labels_changed_vs_switch trigger_rate delta_pct MCSE_pp lo hi'.split())
    d.to_csv(out/'holdout.csv',index=False)
    print(d[d.reference=='Switch'].round(4).to_string(index=False))
