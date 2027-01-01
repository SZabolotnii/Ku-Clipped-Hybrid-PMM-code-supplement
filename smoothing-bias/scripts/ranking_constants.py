"""Check the closed cusp coefficient and the fourth-order difference.

Two separate numerical routes are available in cusp_bias: the primitive
integral with a convergent tail series, and direct density-side quadrature.
Write a new CSV. Requires mpmath and the research scripts on the import path.
"""
import csv
from pathlib import Path
import sys
import mpmath as mp
import cusp_bias as cb


def formula(p,g):
    if p==1:
        return mp.mpf(0)
    return (2*mp.gamma(1+p)*mp.gamma(1+g)*mp.cos(mp.pi*p/2)*mp.sin(mp.pi*g/2)
            /(mp.gamma(2+p+g)*mp.sin(mp.pi*(p+g)/2)))


def critical(p):
    return (mp.mpf(8)/3)*p*(p-1)*(p-2)/6*mp.log(2)


def run():
    M = mp.mpf
    mp.mp.dps = 58
    tests = []
    for p in map(M,["1/5","1/3","1/2","7/8","999/1000","1","1001/1000","5/4","17/10"]):
        for share in map(M,[".25",".6",".95",".9999"]):
            g = (2-p)*share
            value,other = formula(p,g),cb.const(p,g)
            assert abs(value-other)<M("1e-32")*max(1,abs(value)),(p,g,value,other)
            tests.append(["integral",p,g,0,value,other,abs(value-other)/max(1,abs(value))])
        if p!=1:
            g = 2-p-M("1e-24")
            expected = 2*p*(p-1)*(p-2)/6
            assert abs((2-p-g)*formula(p,g)-expected)<M("1e-20")
    for p,g in [(M("1/3"),M(".7")),(M("1/3"),M(1)),(M("1/3"),2-M("1/3")),
                (M("5/4"),M(".5")),(M("5/4"),M(".75"))]:
        v = p+g
        L4 = critical(p) if v==2 else (4-2**v)/3*formula(p,g)
        c = g/(2*mp.gamma(1/g))
        for exponent in (16,28,40):
            d = M(2)**(-exponent)
            bd = cb.gg(p,g,d)[0]
            b2 = cb.gg(p,g,2*d)[0]
            observed = -(4*bd-b2)/(3*d**v*c)
            tests.append(["stencil",p,g,d,L4,observed,abs(observed/L4-1)])
        assert tests[-1][-1]<M("1e-4"),(p,g,tests[-1])
    return tests


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rows = run()
    with Path(sys.argv[1]).open("x",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["check","p","gamma","d","formula","independent","scaled_error"])
        for name,*values in rows:
            w.writerow([name]+[mp.nstr(x,44) for x in values])
    print(len(rows),"evaluations")
    print("max scaled discrepancy, integral:",mp.nstr(max(x[-1] for x in rows if x[0]=="integral"),7))
    print("max relative discrepancy, last step:",mp.nstr(max(x[-1] for x in rows if x[3]==mp.mpf(2)**-40),7))
