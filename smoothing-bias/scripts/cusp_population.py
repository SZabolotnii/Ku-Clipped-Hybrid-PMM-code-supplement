"""Population rankings and exact penalty checks, integrating density differences."""
import csv
from functools import lru_cache
from math import exp, gamma, sqrt
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaincinv
from baselines_mc import GRID, SPECS_PATP, C_B
from cusp_selector import C


def population(shape):
    c = sqrt(gamma(3/shape)/gamma(1/shape))
    k = 1.4826*gammaincinv(1/shape, .5)**(1/shape)
    s = k/c
    norm = shape*k/(2*gamma(1/shape))

    def f(x):
        return norm*exp(-abs(k*x)**shape)

    def integrate(fun, d):
        return 2*quad(fun, 0, C_B, points=[d] if d else None, epsabs=3e-13,
                      epsrel=3e-13, limit=600)[0]

    def basis(x, p):
        return (x*(1-(x/C_B)**2)**2)**p

    @lru_cache(None)
    def covariance(p):
        return integrate(lambda x:basis(x, p)*f(x), 0)

    @lru_cache(None)
    def slope(p, d):
        if d==0:
            return integrate(lambda x:basis(x,p)*f(x)*shape*k**shape*x**(shape-1), 0)
        return integrate(lambda x:basis(x,p)*(f(x-d)-f(x+d))/(2*d), d)

    for a, spec in zip(GRID, SPECS_PATP):
        # The even column is orthogonal to the odd ones and has zero slope.
        ps = [p for p, _ in spec[:-1]]
        F = np.array([[covariance(i+j) for j in ps] for i in ps])
        def vec(d):
            return np.array([slope(p, d) for p in ps])
        b = vec(0.)
        pi = np.array([1/b[0], 0., 0.])
        h = np.linalg.solve(F,b)
        J = h @ b
        w0 = h/J
        L = np.linalg.inv(F)/J + np.outer(pi-2*w0, w0)
        proj = np.eye(3)-np.outer(pi,b)
        for n in (500, 2000, 8000, 32000):
            eta = .15*n**(-.25)
            ref = vec(eta)
            for mult in C:
                d = mult*n**(-.2)
                bd = vec(d)
                hd = np.linalg.solve(F,bd)
                Jd = hd @ bd
                w = hd/Jd
                rho = 1-w @ b
                g = w+rho*pi
                r = w+(1-w @ ref)*np.array([1/ref[0],0.,0.])
                loss = g @ F @ g
                v = proj @ (w-w0)
                cross = 1/Jd+2*rho*bd[0]/(b[0]*Jd)+rho*rho*F[0,0]/b[0]**2
                err = max(abs(1/J+v @ F @ v-loss), abs(cross-loss), abs(g @ b-1))
                if err>=2e-8:
                    raise AssertionError((n, shape, a, mult, err))
                j = int(np.argmin(ps))
                yield dict(law={2:"Gaussian",1:"Laplace",.7:"GG(0.7)"}[shape],
                           n=n, a=a, c=mult, d=d, eta=eta, ideal=s*s/J,
                           naive=s*s/Jd, V=s*s*loss, corrected=s*s*(r @ F @ r),
                           rho=rho, loss=s*s*(v @ F @ v), discrepancy=err,
                           p=ps[j], wj=w0[j], Lnorm2=L[:,j] @ F @ L[:,j],
                           condition=np.linalg.cond(F))


def write(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    data = [row for q in (2., 1., .7) for row in population(q)]
    write(out/"population.csv", data)
    best = []
    for law in ("Gaussian","Laplace","GG(0.7)"):
        for n in (500, 2000, 8000, 32000):
            for mode in ("fixed","joint"):
                rows = [r for r in data if r["law"]==law and r["n"]==n
                        and (mode=="joint" or r["c"]==1)]
                res = dict(law=law,n=n,mode=mode)
                opt = min(r["V"] for r in rows)
                for key in ("ideal","naive","V","corrected"):
                    winner = min(rows, key=lambda r:r[key])
                    res[key+"_a"] = winner["a"]
                    if key!="ideal":
                        res[key+"_c"] = winner["c"]
                        res[key+"_ratio"] = winner["V"]/opt
                best.append(res)
    write(out/"rankings.csv", best)
    print("max error of variance identities", max(r["discrepancy"] for r in data))
    print("GG(0.7) n, old, corrected proxy, V minimiser at c=1")
    for r in best:
        if r["law"]=="GG(0.7)" and r["mode"]=="fixed":
            print(r["n"], r["naive_a"], r["corrected_a"], r["V_a"])
            if r["n"]==32000:
                assert r["naive_a"]==.625 and r["V_a"]==.25
                assert abs(r["naive_ratio"]-1.111)<.0005
    print("PASS: population discrepancy below 2e-8 and historical ranking recovered.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
