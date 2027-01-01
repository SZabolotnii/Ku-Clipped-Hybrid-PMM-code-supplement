"""Check the small-step expansions at a tie, independently of cusp_reversal.

Direct integration of derivatives of the clipped scores on the positive
half-line. This is a numerical stress test, not interval arithmetic.
All reported variances are for a fully normalized density with s=1.
Requires mpmath. Run to a new output directory with Python without -O.
"""
from pathlib import Path
import csv
import sys

import mpmath as m

M = m.mpf
B = 5000
CUT = 32
A, H = (0,1,2),(0,3,4)


def polynomial(x):
    # All three odd columns of each basis evaluated at a signed scalar.
    return x, m.sign(x)*m.sqrt(abs(x)), m.sign(x)*m.cbrt(abs(x)), x*abs(x), x**3


def score(x):
    return polynomial(x*(1-(x/B)**2)**2)


def analytic(x):
    z = (x/B)**2
    h = (1-z)*(1-5*z)
    y = x*(1-z)**2
    return h, h/(2*m.sqrt(y)), h/(3*m.cbrt(y)**2), 2*h*y, 3*h*y**2


def geometry():
    powers = [M(1), M(1)/2, M(1)/3]
    def moment(a):
        return 2**(a/2)*m.gamma((1+a)/2)/m.sqrt(m.pi)
    coef = m.cholesky_solve(m.matrix([[moment(a+b) for b in powers] for a in powers]),
                            m.matrix([moment(a+2) for a in powers]))
    eps = M("1e-4")
    def exponent(x):
        base = -x*x/2+eps*3*x*m.cbrt(x)/4-eps**M("1.25")*x
        r = x**3/3-coef[0]*x*x/2-coef[1]*2*x*m.sqrt(x)/3-coef[2]*3*x*m.cbrt(x)/4
        return base,-eps*r
    return exponent,coef,eps


def nodes(grid,h=None):
    if h is None:
        for t,w in grid:
            yield t**6,6*t**5*w
    else:
        # Integrate both sides of x=h and the interval next to zero.
        for start,delta in [(0,h/2),(h,-h/2),(h,h)]:
            for t,w in grid:
                yield start+delta*t**6,6*abs(delta)*w*t**5
        a = 2*h
        while a<1:
            b = min(3*a,M(1))
            for t,w in grid:
                yield a+(b-a)*t,w*(b-a)
            a = b
    for a,b in [(1,2),(2,4),(4,8),(8,12),(12,16),(16,20),(20,24),(24,28),(28,CUT)]:
        for t,w in grid:
            yield a+(b-a)*t,w*(b-a)


def info(F,b):
    raw = m.cholesky_solve(F,b)
    j = m.fdot(b,raw)
    return 1/j,raw/j


def moments(mesh,t):
    q,dp = m.zeros(5,1),m.zeros(5,1)
    G,R = m.zeros(5),m.zeros(5)
    z,dz = M(0),M(0)
    for a,b,w,phi,deriv in mesh:
        mass = m.exp(a+t*b)*w
        z += mass
        dz += mass*b
        for i in range(5):
            u = mass*deriv[i]
            q[i] += u
            dp[i] += u*b
            for j in range(i+1):
                val = mass*phi[i]*phi[j]
                G[i,j] += val
                R[i,j] += val*b
    def block(idx):
        F = m.matrix([[G[max(i,j),min(i,j)]/z for j in idx] for i in idx])
        sens = m.matrix([q[i]/z for i in idx])
        dF = m.matrix([[R[max(i,j),min(i,j)]/z for j in idx] for i in idx])-F*(dz/z)
        db = m.matrix([dp[i]/z for i in idx])-sens*(dz/z)
        N,w0 = info(F,sens)
        slope = m.fdot(w0,dF*w0)-2*N*m.fdot(db,w0)
        return F,sens,N,w0,slope
    return z,block(A),block(H)


def sensitivities(grid,exponent,points,h):
    vals = [[M(0)]*6 for _ in points]
    for x,w in nodes(grid,h):
        a,b = exponent(x)
        right,left = score(x+h),score(x-h)
        kernel = [(v-u)/(2*h) for v,u in zip(right,left)]
        kernel.append(kernel[2]**2)
        for r,(t,z) in enumerate(points):
            mass = w*m.exp(a+b*t)/z
            for i,y in enumerate(kernel):
                vals[r][i] += mass*y
    return vals


def corrected(w,block,ref):
    F,b = block[:2]
    g = m.matrix(w)
    g[0] += (1-m.fdot(w,ref))/ref[0]
    return m.fdot(g,F*g)


def risk(idx,block,wide,refs):
    F,b,n0,w0 = block[:4]
    nd,w = info(F,m.matrix([wide[i] for i in idx]))
    actual = corrected(w,block,b)
    diff = w-w0
    diff[0] -= m.fdot(diff,b)/b[0]
    # Use both the second moment and the squared norm even for tiny gaps.
    assert abs(actual-n0-m.fdot(diff,F*diff))<M("1e-130")
    return [nd,actual]+[corrected(w,block,m.matrix([v[i] for i in idx])) for v in refs]


def check(order):
    xg,wg = m.gauss_quadrature(order,"legendre")
    grid = [((x+1)/2,w/2) for x,w in zip(xg,wg)]
    exponent,coeff,eps = geometry()
    mesh = [(*exponent(x),w,score(x),analytic(x)) for x,w in nodes(grid)]
    t = M(".8")
    for _ in range(12):
        z,A0,H0 = moments(mesh,t)
        gap = A0[2]-H0[2]
        slope = A0[4]-H0[4]
        assert slope>0
        if abs(gap)<M("1e-125"):
            break
        t -= gap/slope
    assert M(".8")<t<M(".82") and abs(gap)<M("1e-125")
    # Independent centred check on the derivative used to move off the tie.
    def ideal(t0):
        _,a,h = moments(mesh,t0)
        return a[2]-h[2]
    step = M("1e-25")
    assert abs((ideal(t+step)-ideal(t-step))/(2*step*slope)-1)<M("1e-44")
    F,b,N,w = A0[:4]
    f0 = 1/(2*z)
    p = M(1)/3
    c = f0*eps**M("1.25")
    D = m.matrix([0,0,-c*9/14])
    pi = m.matrix([1/b[0],0,0])
    u = 2*N*m.fdot(w,D)
    direction = N*m.cholesky_solve(F,D)+(pi-2*w)*m.fdot(w,D)
    v = m.fdot(direction,F*direction)
    beta_integral = 3*m.beta(p,p)/(5*m.cbrt(2))
    sigma = -2*N*w[2]*m.sqrt(f0*beta_integral)
    assert min(u,v,sigma)>0
    # For x>=32 the terms of order x and x^2 in the location score
    # dominate the potentially negative x^(1/3) term by inspection.
    assert coeff[1]<0 and 1-eps*M(".82")*abs(coeff[0])>M(".99")
    assert eps*(1+M(".82")*abs(coeff[2]))<M(".01")
    base,grad = exponent(M(CUT))
    assert max(base+grad*M(".8"),base+grad*M(".82"))< -490
    constants = dict(order=order,t=t,Gprime=slope,u=u,v=v,sigma=sigma,
                     kernel_square=beta_integral,critical_factor=(v/u)**M(".75"))
    print("order",order,"root",m.nstr(t,35),"u, v, sigma",*(m.nstr(a,12) for a in (u,v,sigma)),flush=True)
    rows = []
    for j in (12,18,24):
        d = M(10)**(-j)
        scale = d**(1+p)
        tm = t+u*scale/(2*slope)
        zm,Am,Hm = moments(mesh,tm)
        assert tm<M(".82")
        points = [(t,z),(tm,zm)]
        wide = sensitivities(grid,exponent,points,d)
        ref = M(".15")*d**M("1.25")
        small = sensitivities(grid,exponent,points,ref)
        fine = sensitivities(grid,exponent,points[:1],d**M("2.25"))[0]
        def differences(a,h,w0,refs):
            ra,rh = risk(A,a,w0,refs),risk(H,h,w0,refs)
            return [x-y for x,y in zip(ra,rh)]
        nd,vd,co,cf = differences(A0,H0,wide[0],[small[0],fine])
        nm,vm,cm = differences(Am,Hm,wide[1],[small[1]])
        kernel = ref**(1-2*p)*(small[0][5]-small[0][2]**2)
        row = dict(order=order,d=d,N_fixed=-nd/(u*scale),V_fixed=vd/(v*scale**2),
                   Q_ref_fixed=-co/(u*ref**(1+p)),Q_fine_fixed=cf/(v*scale**2),
                   G_moving=2*(Am[2]-Hm[2])/(u*scale),N_moving=-2*nm/(u*scale),
                   V_moving=2*vm/(u*scale),Q_ref_moving=2*cm/(u*scale),
                   D_variance=kernel/(f0*beta_integral))
        rows.append(row)
        print(j,*(m.nstr(x,8) for x in list(row.values())[2:]),flush=True)
    return constants,rows


def save(out,name,rows):
    with (out/name).open("x",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:m.nstr(x,38) for k,x in r.items()})


def main(out):
    if not __debug__:
        raise RuntimeError("assertions required")
    if out.exists():
        raise FileExistsError(out)
    m.mp.dps = 152
    c1,a = check(128)
    c2,b = check(160)
    gap = max(abs(s[k]/t[k]-1) for s,t in zip([c1]+a,[c2]+b) for k in s if k!="order")
    print("relative order discrepancy",m.nstr(gap,10))
    assert gap<M("1e-15")
    assert all(x>0 for s in a+b for x in list(s.values())[2:])
    assert all(abs(x-1)<M(".01") for s in (a[-1],b[-1]) for x in list(s.values())[2:])
    out.mkdir(parents=True)
    save(out,"limits.csv",[c1,c2])
    save(out,"comparison.csv",a+b)


if __name__=="__main__":
    main(Path(sys.argv[1]))
