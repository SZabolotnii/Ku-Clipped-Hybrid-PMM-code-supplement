"""Numerical stress test of the existence proof in T10. Not a proof by computation.

Use 52 decimal digits, unnormalised positive-half integrals (common factors cancel)
and two Gauss orders. The normal projection is evaluated from exact absolute moments.
"""
from pathlib import Path
import sys
import csv
import mpmath as m

m.mp.dps = 52
M = m.mpf
EPS = M("0.0001")
B = M(5000)
A = (M(1), M(1)/2, M(1)/3)
H = (M(1), M(2), M(3))
P = A+(M(2), M(0))


def moment(p):
    return m.power(2,p/2)*m.gamma((1+p)/2)/m.sqrt(m.pi)


R = m.lu_solve(m.matrix([[moment(p+q) for q in A] for p in A]),
               m.matrix([moment(p+2) for p in A]))


def coefs(t):
    return [1-EPS*t*R[0], -EPS*t*R[1], -EPS*(1+t*R[2]), EPS*t, EPS**M("1.25")]


def poly(x):
    # x >= 0
    return (x, m.sqrt(x), x**A[2], x*x, M(1))


def basis(x):
    u = x*(1-(x/B)**2)**2
    return (u, m.sqrt(u), u**A[2], u*u, u**3)


def potential(powers, x, c):
    return x*m.fdot(powers, [v/(p+1) for v,p in zip(c,P)])


def mesh(order):
    xs, ws = m.gauss_quadrature(order,"legendre")
    return [((x+1)/2,w/2) for x,w in zip(xs,ws)]


def nodes(grid,d):
    # Split both sides of the density cusp. Above 24 the Gaussian term
    # overwhelms polynomial factors; include the rest of the finite support.
    ranges = [(M(0), M(1),6)]
    if d:
        ranges = [(M(0), d/2,6), (d,d/2,6), (d,2*d,6)]
        a = 2*d
        while a<1:
            b = min(4*a, M(1))
            ranges.append((a,b,1))
            a = b
    ranges.extend([(1,4,1),(4,9,1),(9,16,1),(16,24,1),(24,40,1),(40,100,1),(100,B,1)])
    for a,b,p in ranges:
        for u,w in grid:
            yield a+(b-a)*u**p, w*abs(b-a)*p*u**(p-1)


def split(F,b):
    for idx in [(0,1,2),(0,3,4)]:
        G = m.matrix([[F[i,j] for j in idx] for i in idx])
        v = m.matrix([b[i] for i in idx])
        h = m.lu_solve(G,v)
        yield G,v,h,m.fdot(v,h)


def run(order):
    grid = mesh(order)
    values = [(x,w,basis(x),poly(x)) for x,w in nodes(grid,M(0))]
    def solve(t):
        c = coefs(t)
        F,v = m.zeros(5,5),m.zeros(5,1)
        for x,w,phi,z in values:
            wt = w*m.exp(-potential(z,x,c))
            score = m.fdot(c,z)
            for i in range(5):
                a = wt*phi[i]
                v[i] += a*score
                for j in range(5):
                    F[i,j] += a*phi[j]
        return list(split(F,v))
    def diff(t):
        a,b = solve(t)
        return a[-1]-b[-1]
    t = m.findroot(diff,(M(".7"),M(".9")),tol=M("1e-41"))
    c = coefs(t)
    # x=z^6 gives a polynomial of degree 12 for the score.
    # Its interior minimum on z>=0 is at the unique positive zero of
    # 12*c3*z^10+6*c0*z^4+3*c1*z+2*c2 (strictly increasing).
    assert min(c[0],c[1],c[3],c[4])>0 and c[2]<0
    z = m.findroot(lambda z:12*c[3]*z**10+6*c[0]*z**4+3*c[1]*z+2*c[2],(.03,.25))
    ymin = m.fdot(c,poly(z**6))
    assert z>0 and ymin>0
    a,b = solve(t)
    assert a[2][2]<0 and abs(1-a[-1]/b[-1])<M("1e-35")
    def f(x):
        x = abs(x)
        return m.exp(-potential(poly(x),x,c))
    for exp in (2,4,6,8,10,12):
        d = M(10)**(-exp)
        bd = m.zeros(5,1)
        for x,w in nodes(grid,d):
            amp = w*(f(x-d)-f(x+d))/(2*d)
            for i,v in enumerate(basis(x)):
                bd[i] += amp*v
        def outcome(obj,idx):
            G,v,_,J = obj
            q = m.matrix([bd[i] for i in idx])
            w = m.lu_solve(G,q)
            jd = m.fdot(w,q)
            g = w/jd
            g[0] += (1-m.fdot(v,g))/v[0]
            return J/jd-1, J*m.fdot(g,G*g)-1
        ac,av = outcome(a,(0,1,2))
        bc,bv = outcome(b,(0,3,4))
        yield dict(order=order,t=t,minscore=ymin,weight=a[2][2]/a[3],d=d,
                   ideal_relative_gap=1-b[-1]/a[-1],naive_gap=(ac-bc)/(1+bc),
                   variance_gap=(av-bv)/(1+bv),excess_A=av,excess_H=bv)


if __name__=="__main__":
    rows = [r for order in (44,64) for r in run(order)]
    with Path(sys.argv[1]).open("x",newline="") as fh:
        writer = csv.DictWriter(fh,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:m.nstr(v,35) for k,v in r.items()})
            print(*(m.nstr(r[k],9) for k in ("order","t","d","naive_gap","variance_gap")))
    for a,b in zip(rows[:6],rows[6:]):
        for key in ("naive_gap","variance_gap"):
            assert abs(a[key]/b[key]-1)<M("1e-5")
    assert all(r["naive_gap"]<0<r["variance_gap"] for r in rows[-2:])
    print("PASS: both quadratures agree within 1e-5 relative; strict reversal at the two smallest widths.")
