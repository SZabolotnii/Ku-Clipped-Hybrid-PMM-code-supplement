"""Independent check by integrating derivatives and shifted scores directly.

Requires mpmath. This is a numerical cross-check, not the interval proof.
The script reads no data from ranking_certificate.py.
"""
from pathlib import Path
import csv
import sys
import mpmath as mp


def compute(order):
    b = mp.mpf("4.685")
    d, ref = mp.mpf(1)/8, mp.mpf(1)/128
    levels = ["0", "1/8", "1/4", "3/8", "5/8", "3/4", "7/8", "1"]
    def triple(key):
        a = mp.mpf(key)
        return mp.mpf(1), (1+a)/2+a*a, (1+8*a*a)/3
    sets = {key:triple(key) for key in levels}
    p = sorted(set().union(*sets.values()))
    sums = {u+v for spec in sets.values() for u in spec for v in spec}
    mass, deriv, r, e = ({s:mp.mpf(0) for s in powers} for powers in (sums,p,p,p))
    nodes, weights = mp.gauss_quadrature(order,"legendre")
    us = [((1+t)/2,w/2) for t,w in zip(nodes,weights)]
    def quadrature(edges):
        for left,right in zip(edges,edges[1:]):
            half = (right-left)/2
            for u,w in us:
                offset = half*u**32
                for x in (left+offset,right-offset):
                    yield x,w*32*half*u**31*mp.exp(-(mp.mpf("1.75")*x)**mp.mpf(".7"))
    def tau(x):
        return x*max(1-(x/b)**2,mp.mpf(0))**2
    for x,w in quadrature([0,b]):
        t, z = tau(x), (x/b)**2
        assert t > 0
        for s in sums:
            mass[s] += w*t**s
        for s in p:
            deriv[s] += w*s*t**(s-1)*(1-z)*(1-5*z)
    for h,out in [(d,r),(ref,e)]:
        for x,w in quadrature([0,h,b-h,b,b+h]):
            right,left = tau(x+h),tau(x-h)
            for s in p:
                out[s] += w*(right**s-mp.sign(left)*abs(left)**s)/(2*h)
    result = {}
    for key,spec in sets.items():
        mat = mp.matrix([[mass[u+v] for v in spec] for u in spec])
        true,wide,small = [mp.matrix([v[s] for s in spec]) for v in [deriv,r,e]]
        def minimized(rhs):
            z = mp.cholesky_solve(mat,rhs)
            return 1/mp.fdot(z,rhs),z/mp.fdot(z,rhs)
        ideal,_ = minimized(true)
        naive,w = minimized(wide)
        def adjusted(rhs):
            g = mp.matrix(w)
            g[0] += (1-mp.fdot(g,rhs))/rhs[0]
            return mp.fdot(g,mat*g)
        for name,x in zip(("ideal","naive","variance","reference"),(ideal,naive,adjusted(true),adjusted(small))):
            result[(key,name)] = x
    result["5/8 vs 1/4","ratio"] = result["5/8","variance"]/result["1/4","variance"]
    return result


def check(path):
    mp.mp.dps = 200
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    a,b = compute(192),compute(256)
    if len(a)!=len(b) or len(a)!=len(rows) or len(a)!=33:
        raise ValueError("incorrect number of quantities")
    gap = max(abs(a[k]-b[k]) for k in a)
    if gap > mp.mpf("1e-32"):
        raise ArithmeticError(mp.nstr(gap,15))
    for row in rows:
        k = row["a"],row["quantity"]
        val = b.pop(k)
        if not mp.mpf(row["lower"])<val<mp.mpf(row["upper"]):
            raise ArithmeticError((k,mp.nstr(val,30),row))
    print("All 33 interior. Maximum change at 192 vs 256 nodes:",mp.nstr(gap,8))
    print("Variance ratio:",mp.nstr(a["5/8 vs 1/4","ratio"],30))


if __name__=="__main__":
    check(sys.argv[1])
