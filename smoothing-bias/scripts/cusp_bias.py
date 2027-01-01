"""High-precision checks of T10 via the density difference (opposite side of the integral).

Theorems use a difference of the basis, whereas these computations integrate
phi times ((f(x-d)-f(x+d))/(2*d) + f'(x)). No empirical derivative is used.
"""
from pathlib import Path
import csv
import sys

import mpmath as mp

mp.mp.dps = 48
M = mp.mpf
B = M("4.685")
P = M(1)/3


def power(x, p, cutoff):
    return (x * max(0, 1-(x/cutoff)**2)**2)**p


def const(p, g):
    def H(t):
        return ((t+1)**(p+1)-abs(t-1)**(p+1))/(2*(p+1))-t**p
    inner = mp.quad(lambda t:t**(g-1)*H(t), [0, 1, 2])
    tail = sum(mp.binomial(p, 2*j)*2**(p+g-2*j)/((2*j+1)*(2*j-p-g))
               for j in range(1, 71))
    return -2*g*(inner+tail)


def gg(p, g, d, k=M(1), cutoff=B):
    norm = k*g/(2*mp.gamma(1/g))
    def integrand(x):
        a = mp.exp(-abs(k*(x-d))**g)
        b = mp.exp(-(k*(x+d))**g)
        fp = -g*k**g*x**(g-1)*mp.exp(-(k*x)**g)
        return power(x, p, cutoff)*((a-b)/(2*d)+fp)
    edges = [0, d, 2*d, mp.sqrt(d), M(".2"), 1, cutoff]
    bias = 2*norm*mp.quad(integrand, edges)
    c = norm*k**g
    if p+g < 2:
        target = -c*const(p, g)
    elif p+g == 2:
        target = -2*c*p*(p-1)*(p-2)/6
    elif g == 2:
        # Integrate by parts on f'' dphi / 6.
        target = -norm/3*mp.quad(lambda x:power(x,p,cutoff)*mp.exp(-(k*x)**2)
                                  *(12*k**4*x-8*k**6*x**3), [0, 1, cutoff])
    else:
        target = mp.nan
    return bias, target


def edge(d):
    # A normalised exp(-|x|) density plus a positive local dip at +B.
    # The cutoff is 1+O(z^2) near zero, so the same constant applies.
    q, a = M(1)/3, M(".5")
    def bump(z):
        return abs(z)**q * max(0, 1-(z/a)**2)**4
    def deriv(z):
        z2 = max(0, 1-(z/a)**2)
        return q*z**(q-1)*z2**4-8*z**(q+1)*z2**3/a**2
    def part(z):
        return power(B-z,P,B)*((bump(z+d)-bump(z-d))/(2*d)-deriv(z))
    area = 2*mp.quad(bump, [0, a])
    bias = mp.quad(part, [0,d,2*d,mp.sqrt(d),a-d,a,a+d])
    target = -(4/B)**P*const(2*P,q)/2
    return (gg(P,M(1),d)[0]+bias)/(1+area), target/(1+area)


def run():
    assert abs(const(P,M(1))-2/((P+1)*(P+2))) < M("1e-25")
    for name, p, g, k, cutoff in [
        ("Gaussian",P,M(2),M(1),B),
        ("GG07",P,M(".7"),M(1),B),
        ("Laplace",P,M(1),M(1),B),
        ("critical",P,2-P,M(1),B),
        ("convex",M("1.25"),M(".5"),M(".65"),M("3.2")),
        ("scale",M(".55"),M(".8"),M("1.7"),M("6.5")),
        ("edge",P,M(1),M(1),B)]:
        previous = None
        critical = name=="critical"
        v = M(1) if name=="edge" else min(M(2),p+g)
        for exponent in range(6, 39, 4):
            d = M(2)**(-exponent)
            bias, target = edge(d) if name=="edge" else gg(p,g,d,k,cutoff)
            empirical = bias/d**v
            loc = mp.nan
            if previous:
                loc = mp.log(abs(previous/bias))/mp.log(16)
            if critical:
                empirical = (empirical-previous/(16*d)**2)/mp.log(16) if previous else mp.nan
            previous = bias
            row = dict(law=name,p=p,gamma=g,k=k,B=cutoff,d=d,bias=bias,
                       exponent=v,local_order=loc,coefficient=empirical,target=target,
                       ratio=empirical/target)
            yield {key:float(x) if key!="law" else x for key,x in row.items()}


if __name__ == "__main__":
    rows = list(run())
    with Path(sys.argv[1]).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    terminal = [r for r in rows if r["d"] == 2**(-38)]
    assert len(terminal) == 7
    for row in terminal:
        print(row["law"], "normalised coefficient / theoretical", row["ratio"])
    assert all(abs(r["ratio"]-1) < .02 for r in terminal)
    print("PASS: all terminal relative errors below 2%; critical case uses log increments.")
