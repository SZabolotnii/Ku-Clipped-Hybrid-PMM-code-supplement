"""Recalculate the manuscript contrasts from stored individual losses.

No simulations, network or modifications. The certificate has separate
verification programs. This check is intentionally independent of the
functions that construct the contrasts and generate the LaTeX tables.
"""
import argparse
import csv
import gzip
from collections import Counter
from decimal import Decimal
from decimal import localcontext
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import NormalDist

import numpy as np
from scipy.integrate import quad
from scipy.special import beta
from scipy.special import betaincinv
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEW = ROOT/"results"/"ranking_2026-12-30"
TIE = ROOT/"results"/"tie_2026-12-30"
CHECKED = 0


def match(actual,expected):
    global CHECKED
    if not math.isclose(float(actual),float(expected),rel_tol=3e-12,abs_tol=2e-14):
        raise AssertionError((actual,expected))
    CHECKED += 1


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def indexed(file,*columns):
    rows = read(file)
    d = {tuple(r[k] for k in columns):r for r in rows}
    assert len(d)==len(rows)
    return d


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def digest(root,folder):
    manifest = folder/"SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    lines = manifest.read_text().splitlines()
    for line in lines:
        expected,name = line.split("  ",1)
        if sha(root/name)!=expected:
            raise ValueError(name)
    print(len(lines),"file digests verified for",folder.name)


def stats(a,b):
    # Center the influence values explicitly.
    r = np.sum(a)/np.sum(b)
    influence = (a-r*b)/np.mean(b)
    e = np.linalg.norm(influence-influence.mean())/math.sqrt(len(a)*(len(a)-1))
    return r,e


def verify_ratio(row,a,b,first=False,adjusted=False):
    match(row["R"],len(a))
    r,se = stats(a,b)
    match(row["over_old" if first else "ratio"],r)
    match(row["mcse" if "mcse" in row else "se"],se)
    z = 1.96 if first else NormalDist().inv_cdf(.9975 if adjusted else .975)
    match(row["lo"],r-z*se)
    match(row["hi"],r+z*se)


def earlier(old):
    summary = indexed(old/"tables/summary.csv","cell","rule")
    pairs = indexed(old/"tables/paired.csv","cell","rule","comparator")
    primary = indexed(old/"tables/primary.csv","cell")
    selection = {"GateOld":1,"GateCV":0}
    count = Counter()
    for (key,rule),r in summary.items():
        if rule!="old":
            continue
        group,i,n = key.split("_")
        with np.load(old/"validation"/(key+".npz")) as f:
            z,g = f["z"],f["gated"]
            assert list(f["rules"])[:2]==["GateCV","GateOld"]
            if group=="fresh":
                y,p,b,other = (f[v] for v in ("sse","picks","base","bench"))
        if group!="fresh":
            with np.load(old/"replay"/(key+".npz")) as f:
                y,p,b = (f[v] for v in ("sse","picks","base"))
                assert f["rules"][7]=="cv"
        n = int(n)
        R = int(r["R"])
        count[group] += R
        ii = np.arange(R)
        assert y.shape==(R,24) and np.all(np.isfinite(y))
        assert np.all(np.isfinite(z)) and len(z)==R
        trigger = z>np.sqrt(np.log(n))
        ok = np.array([1.,.5,.2])*n**(-.2)>=2*np.sqrt(5/n)
        eligible = np.where(ok)[0]
        low = max(eligible,default=0)
        np.testing.assert_array_equal(g[:,1],np.where(trigger,p[:,low],p[:,0]))
        assert np.all(g[~trigger,0]==p[~trigger,0]) and np.all(ok[g[trigger,0]//8])
        base = y[ii,p[:,0]]
        for rule,index in selection.items():
            v = y[ii,g[:,index]]
            row = summary[key,rule]
            verify_ratio(row,v,base,first=True)
            match(row["trigger"],trigger.mean())
            match(row["over_OLS"],v.sum()/b[:,0].sum())
            if group=="fresh" and rule=="GateOld":
                for j,comp in enumerate(("T6","W6")):
                    tgt = pairs[key,rule,comp]
                    r0,e0 = stats(v,other[:,j])
                    match(tgt["ratio"],r0)
                    match(tgt["mcse"],e0)
            if rule=="GateCV" and (key,) in primary:
                pr = primary[key,]
                verify_ratio(pr,v,base,first=True)
                assert float(pr["hi"])<float(pr["threshold"]) and pr["passed"]=="1"
        if group=="e5":
            verify_ratio(summary[key,"cv"],y[ii,p[:,7]],base,first=True)
    assert count=={"fresh":55000,"e7":45000,"e5":90000,"large":7600}
    assert len(primary)==7
    print("Development and validation counts",dict(count))


def replay(old):
    allrows = indexed(old/"ablation_all.csv","law","n","rule","comparator")
    locked = indexed(old/"ablation_primary.csv","law","n","rule","comparator")
    assert {k:v for k,v in allrows.items() if v["adjusted"]=="1"}==locked
    assert len(locked)==10
    reference = indexed(NEW/"reference.csv","law","n","rule")
    pilot = indexed(NEW/"pilot.csv","law","n")
    known = indexed(NEW/"known.csv","law","n","comparison")
    bases = indexed(NEW/"known_bases.csv","law","n","basis")
    total = 0
    for (law,n),row in pilot.items():
        i = {"Gaussian":0,"Laplace":1,"GG(0.7)":2,"GG(1.25)":11}[law]
        R = int(row["R"])
        total += R
        ii = np.arange(R)
        with np.load(old/"ablation"/f"check_{i}_{n}.npz") as f:
            scores,ids,z = (f[k] for k in ("sse","ids","z"))
            columns = list(f["rules"])
        assert scores.shape==(R,24) and np.all(np.isfinite(scores))
        trigger = z>math.sqrt(math.log(int(n)))
        val = {name:scores[ii,ids[:,j]] for j,name in enumerate(columns)}
        assert np.all(ids[~trigger,2:]==ids[~trigger,:1])
        # The two paths use identical widths in each pair of rules. At any
        # common width the exponent must also agree for a common criterion.
        labels = {name:ids[:,j] for j,name in enumerate(columns)}
        sh,bl,ic,jt = (labels[k] for k in ("min_old","min_cv","joint_old","joint_cv"))
        np.testing.assert_array_equal(sh//8,bl//8)
        np.testing.assert_array_equal(ic//8,jt//8)
        changed = sh//8!=jt//8
        np.testing.assert_array_equal(sh!=ic,changed)
        np.testing.assert_array_equal(bl!=jt,changed)
        for a in columns:
            for b in columns:
                if a==b:
                    continue
                key = (law,n,a,b)
                rr = allrows[key]
                verify_ratio(rr,val[a],val[b],adjusted=key in locked)
                changes = np.sum(ids[:,columns.index(a)]!=ids[:,columns.index(b)])
                match(rr["changes"],changes)
                match(rr["triggers"],trigger.sum())
                match(rr["prob_upper"],1 if changes==R else betaincinv(changes+1,R-changes,.95))
        with np.load(NEW/"replay"/f"more_{i}_{n}.npz") as f:
            d = f["diagnostic"]
            assert d.shape==(R,5) and np.max(d[:,-1])<=1e-9
            match(row["hub_cap"],d[:,0].sum())
            match(row["bi_cap"],d[:,1].sum())
            match(row["residual_med"],np.median(d[:,2]))
            match(row["residual_q95"],np.quantile(d[:,2],.95))
            match(row["residual_max"],np.max(d[:,2]))
            match(row["max_check"],np.max(d[:,-1]))
            direct = f["eta_losses"][ii,f["eta_idx"]]
            verify_ratio(reference[law,n,"direct"],direct,val["min_old"])
            verify_ratio(reference[law,n,"triggered"],np.where(trigger,direct,val["old"]),val["min_old"])
            if i not in (0,2):
                continue
            fixed,criteria = f["fixed"],f["criteria"]
            assert fixed.shape==(R,8) and criteria.shape==(R,2,8)
            pick = np.argmin(criteria,axis=2)
            verify_ratio(known[law,n,"fixed"],fixed[:,4],fixed[:,2])
            verify_ratio(known[law,n,"selected"],fixed[ii,pick[:,0]],fixed[ii,pick[:,1]])
            match(known[law,n,"fixed"]["naive_58"],np.mean(pick[:,0]==4))
            match(known[law,n,"fixed"]["corr_14"],np.mean(pick[:,1]==2))
            for j,alpha in enumerate([0.,.125,.25,.375,.625,.75,.875,1.]):
                br = bases[law,n,str(alpha)]
                match(br["n_mse_over_4"],fixed[:,j].mean()*int(n)/4)
                match(br["mean_corrected"],criteria[:,1,j].mean())
                match(br["mean_naive"],criteria[:,0,j].mean())
    assert len(pilot)==12 and total==50000
    print("Factorial comparisons and replays",total,"samples,",len(allrows),"contrasts")


def certificate():
    data = read(NEW/"intervals.csv")
    assert len(data)==33 and data[-1]["quantity"]=="ratio"
    lo,hi = (Decimal(data[-1][k]) for k in ("lower","upper"))
    assert Decimal("1.1114") < lo < hi < Decimal("1.1115")
    for name,winner in zip(("ideal","naive","variance","reference"),("0","5/8","1/4","1/4")):
        cells = {r["a"]:(Decimal(r["lower"]),Decimal(r["upper"])) for r in data if r["quantity"]==name}
        assert len(cells)==8 and all(0<a<b for a,b in cells.values())
        assert all(cells[winner][1]<v[0] for k,v in cells.items() if k!=winner)
    print("Interval ordering and strict ratio bounds checked")


def tie_check(old):
    """Check normalized moments and an independent square-kernel integral."""
    def inside(x):
        return ((1+x)**(1/3)+(1-x)**(1/3))**2/4

    def outside(t):
        # x=t^-3. Factor the difference of two cube roots before squaring.
        a,b = (1+t**3)**(1/3),(1-t**3)**(1/3)
        return 3/(a*a+a*b+b*b)**2

    numeric = 2*sum(quad(f,0,1,epsabs=1e-13,epsrel=1e-13)[0] for f in (inside,outside))
    formula = 3*beta(1/3,1/3)/(5*2**(1/3))
    assert abs(numeric-formula)<1e-11
    constants = indexed(TIE/"run/limits.csv","order")
    ratios = indexed(TIE/"run/comparison.csv","order","d")
    assert set(constants)=={("128",),("160",)} and len(ratios)==6
    with localcontext() as ctx:
        ctx.prec=60
        gap = Decimal(0)
        for rows in (constants,ratios):
            for key,v in rows.items():
                other = rows[("160",)+key[1:]]
                for k,x in v.items():
                    if k in ("order","d"):
                        continue
                    assert Decimal(x)>0
                    gap = max(gap,abs(Decimal(x)/Decimal(other[k])-1))
                    if rows is ratios and Decimal(v["d"])==Decimal("1e-24"):
                        assert abs(Decimal(x)-1)<Decimal("0.001")
        assert gap<Decimal("1e-15")
        previous = read(old/"reversal.csv")[-1]
        for row in constants.values():
            assert abs(Decimal(row["t"])-Decimal(previous["t"]))<Decimal("1e-30")
            assert abs(float(row["kernel_square"])-numeric)<1e-11
            assert abs((float(row["v"])/float(row["u"]))**.75-float(row["critical_factor"]))<1e-11
    print("Tie comparison, 2 quadrature orders. Kernel integral",format(numeric,".13g"))


def printed_claims(inputs,claims):
    """Recompute each located quantity from CSV strings, independently of the exporter."""
    sums = {}
    for claim in claims:
        source = claim["evidence"]
        rows = inputs[source["artifact"]]
        line = int(source["locator"].split()[1])
        assert 2<=line<=len(rows)+1
        row = rows[line-2]
        op = claim["context"]
        assert source["locator"].endswith("), "+op)
        dec = lambda field: Decimal(row[field])
        if op in row:
            value = dec(op)
        elif op in ("100*prob_upper","100*trigger","100*mcse"):
            value = 100*dec(op[4:])
        elif m := re.fullmatch(r"(-?)100\*\((ratio|lo|hi)-1\)",op):
            value = (-100 if m[1] else 100)*(dec(m[2])-1)
        elif op.endswith("over 15 E5 cells"):
            core = int(row["cell"].split("_")[1])//15
            group = [Decimal(r["over_old"]) for r in rows if r["group"]=="e5" and
                     int(r["cell"].split("_")[1])//15==core and r["rule"]==row["rule"]]
            assert len(group)==15
            value = (min if op.startswith("min") else max)(group)
            assert value==dec("over_old")
        elif op.startswith("sum R,"):
            kind = op.split(", ")[-1].split()[0]
            if kind=="FactorReps":
                samples = [r for r in rows if r["rule"]=="min_old" and r["comparator"]=="old"]
            elif kind=="ValidationReps":
                samples = [r for r in rows if r["group"]=="fresh" and r["rule"]=="GateOld"]
            else:
                assert kind=="DevelopmentReps"
                samples = [r for r in rows if r["group"]!="fresh" and r["rule"]=="old"]
            assert len({(r.get("cell",r["law"]),r["n"]) for r in samples})==len(samples)
            sums[kind] = value = sum(Decimal(r["R"]) for r in samples)
        elif op=="sum DevelopmentReps, ValidationReps and FactorReps":
            assert len(sums)==3
            value = sum(sums.values())
        elif op=="count fresh GateOld cells":
            value = Decimal(len({r["cell"] for r in rows if r["group"]=="fresh"}))
        elif op=="lower rounded down":
            value = dec("lower").quantize(Decimal(".0001"),rounding="ROUND_FLOOR")
        elif op=="upper rounded up":
            value = dec("upper").quantize(Decimal(".0001"),rounding="ROUND_CEILING")
        else:
            assert op=="truncate 100*(lower-1) down to 2 places"
            value = ((dec("lower")-1)*100).quantize(Decimal(".01"),rounding="ROUND_FLOOR")
        actual = Decimal(claim["raw"])
        assert actual==Decimal(str(claim["value"]))
        # Decimal rounding at exact half-units permits either floating-point tie direction.
        assert abs(actual-value)<=Decimal(".5").scaleb(actual.as_tuple().exponent),(claim,value)
    counts = Counter(c["context_class"] for c in claims)
    print("Recalculated from CSV locators",dict(counts))


def switch():
    """Recompute the comparison with the simple switch from paired losses."""
    folder = ROOT/"results"/"pilot-audit"
    with gzip.open(folder/"paired.csv.gz","rt") as f:
        losses = list(csv.DictReader(f))
    rows = [r for r in read(folder/"holdout.csv") if r["reference"]=="Switch"]
    assert len(rows)==6 and len(losses)==12000
    h = NormalDist().inv_cdf(1-.025/6)
    for r in rows:
        cell = [d for d in losses if d["law"]==r["law"] and d["n"]==r["n"]]
        assert len({d["rep"] for d in cell})==len(cell)==int(r["R"])
        for d in cell:
            fired = float(d["z"])>math.sqrt(math.log(int(d["n"])))
            assert int(d["short_id"])//8==fired and int(d["switch_id"])==(8 if fired else 7)
            assert d["Switch"]==d["a0" if fired else "a1"]
        x,y = (np.array([float(d[k]) for d in cell]) for k in ("Short","Switch"))
        ratio = x.mean()/y.mean()
        se = np.linalg.norm(x-ratio*y)/math.sqrt(len(x)*(len(x)-1))/y.mean()
        for key,value in [("delta_pct",ratio-1),("MCSE_pp",se),
                          ("lo",ratio-1-h*se),("hi",ratio-1+h*se)]:
            global CHECKED
            assert math.isclose(float(r[key]),100*value,rel_tol=1e-9,abs_tol=1e-11),(r,key)
            CHECKED += 1
        match(r["labels_changed_vs_switch"],sum(d["short_id"]!=d["switch_id"] for d in cell))
    print("Simple switch: 12000 paired samples, six contrasts recomputed")


def ledger(track):
    doc = yaml.safe_load((HERE/"claims.yaml").read_text())
    inputs = {}
    for path,h in doc["inputs"].items():
        root = track if "/cusp_" in path else ROOT
        assert sha(root/path)==h
        inputs[path] = read(root/path)
    claims = doc["claims"]
    assert len({c["id"] for c in claims})==len(claims)
    printed_claims(inputs,claims)
    for claim in claims:
        loc = claim["location"]
        text = (HERE/loc["file"]).read_text().splitlines()[loc["line"]-1]
        assert claim["raw"] in text.replace(r"\,",""),(claim,text)
        assert claim["evidence"]["artifact"] in doc["inputs"] and claim["status"]=="resolved"
    for f in (HERE/"tables").glob("*.tex"):
        if f.name!="values.tex":
            assert r"\loc{Gaussian}{Гаус}" in f.read_text()
    print(len(claims),"ledger entries checked at printed source lines")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track",type=Path,default=ROOT)
    args = parser.parse_args()
    old = args.track/"results"/"cusp_2026-12-30"
    digest(args.track,old)
    digest(ROOT,NEW)
    digest(ROOT,TIE)
    tie_check(old)
    switch()
    ledger(args.track)
    certificate()
    earlier(old)
    replay(old)
    print("Verified",CHECKED,"numeric comparisons")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
