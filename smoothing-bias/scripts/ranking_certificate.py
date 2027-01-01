"""Integer interval certificate for the fixed-width ranking in the full paper.

No third-party packages. The precision parameters and analytic error bound are
part of the proof. All endpoints are multiples of 2**(-BITS); floats are never
used to make a decision. Run with Python 3.10+ (without -O).
"""
import csv
from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path
import sys

BITS = 256
U = 1 << BITS
DEPTH = 100
B = Q(937, 200)
D, ETA = Q(1, 8), Q(1, 128)
ALPHAS = [Q(i,8) for i in range(9) if i != 4]


def column_ids(a):
    scaled = [192*v for v in (Q(1),Q(1,2)+a/2+a*a,Q(1,3)+Q(8,3)*a*a)]
    assert len(set(scaled))==3 and all(v.denominator==1 and 64<=v<=576 for v in scaled)
    return tuple(map(int,scaled))


POWERS = [column_ids(a) for a in ALPHAS]
ALL = sorted(set().union(*POWERS))
PAIRS = sorted({(i,j) for spec in POWERS for i in spec for j in spec if i<=j})
LEFT = [8,70,195,381,630,939,1309,1739,2228,2775,3379,4039,4754,5522,6342,7213,
        8132,9098,10109,11163,12258,13392,14563,15769,17007,18275,19571,20892,
        22235,23599,24980,26375,27783,29201,30625,32053]
NODES = [Q(i,65536) for i in LEFT+[65536-i for i in reversed(LEFT)]]


def weights():
    """Integrals on [0,1] of the rational Lagrange basis."""
    # Compute the full node polynomial in increasing coefficient order.
    poly = [Q(1)]
    for x in NODES:
        poly = [a-x*b for a,b in zip([0]+poly,poly+[0])]
    out = []
    for x in NODES:
        r = [poly[-1]]
        for coef in poly[-2:0:-1]:
            r.append(coef+x*r[-1])
        r.reverse()
        out.append(sum(a/(j+1) for j,a in enumerate(r))/sum(a*x**j for j,a in enumerate(r)))
    assert len(out)==72 and all(0<x<1 for x in NODES)
    assert sum(map(abs,out))<=2
    for j in range(72):
        assert sum(w*x**j for x,w in zip(NODES,out))==Q(1,j+1)
    return out


def root(a, n):
    """Floor of a positive integer root by upper Newton iterates."""
    if not a:
        return 0
    b = 1 << ((a.bit_length()+n-1)//n)
    while True:
        t = ((n-1)*b+a//b**(n-1))//n
        if t>=b:
            assert b**n<=a<(b+1)**n
            return b
        b = t


class I:
    __slots__ = ("lo","hi")

    def __init__(self,lo,hi):
        self.lo,self.hi = lo,hi

    @staticmethod
    def from_q(x):
        v = Q(x)*U
        return I(v.numerator//v.denominator,-(-v.numerator//v.denominator))

    def __add__(self,y):
        return I(self.lo+y.lo,self.hi+y.hi)

    def __sub__(self,y):
        return I(self.lo-y.hi,self.hi-y.lo)

    def __mul__(self,y):
        if self.lo>=0 and y.lo>=0:
            return I((self.lo*y.lo)>>BITS,-((-self.hi*y.hi)>>BITS))
        prods = [self.lo*y.lo,self.lo*y.hi,self.hi*y.lo,self.hi*y.hi]
        return I(min(prods)>>BITS,-((-max(prods))>>BITS))

    def __truediv__(self,y):
        assert y.lo>0
        return self*I(U*U//y.hi,-(-U*U//y.lo))

    def rad(self,n):
        assert self.lo>=0
        if n==2:
            return I(isqrt(self.lo*U),isqrt(self.hi*U)+1)
        return I(root(self.lo << ((n-1)*BITS),n),root(self.hi << ((n-1)*BITS),n)+1)

    def abs(self):
        if self.lo>=0:
            return self
        return I(max(0,-self.hi),max(-self.lo,self.hi))

    def decimal(self,places=14):
        k = 10**places
        def fmt(n):
            return ("-" if n<0 else "")+f"{abs(n)//k}.{abs(n)%k:0{places}d}"
        return fmt(self.lo*k//U),fmt(-(-self.hi*k//U))


ONE,ZERO = I(U,U), I(0,0)
CUT, SCALE = I.from_q(B),I.from_q(Q(7,4))
DEL, REF = I.from_q(D),I.from_q(ETA)
GAM = I.from_q(Q(7,10))


def kernel(x):
    """Return v=(7*|x|/4)^(7/10), exp(-v)."""
    r = (x.abs()*SCALE).rad(2).rad(5)
    r2 = r*r
    v = r2*r2*r2*r
    # exp(v/64), 40th Taylor polynomial by positive Horner steps.
    assert v.lo>=0 and v.hi<=8*U
    lo,hi = U,U
    for j in range(40,0,-1):
        den = (64*j)<<BITS
        lo,hi = U+v.lo*lo//den,U-(-v.hi*hi//den)
    # For z<=1/8 the omitted series is bounded by 2 / (8^41 41!).
    hi += 1
    y = I(U*U//hi,-(-U*U//lo))
    for _ in range(6):
        y = y*y
    return v,y


def powers(x):
    y = x/CUT
    a = ONE-y*y
    assert a.lo>0
    t = x*a*a
    r = t.rad(3)
    for _ in range(6):
        r = r.rad(2)
    cache = {1:r,192:t}
    def get(p):
        if p not in cache:
            v = get(p//2)
            cache[p] = v*v if p%2==0 else v*v*r
        return cache[p]
    return {p:get(p) for p in ALL}


def panels():
    edges = [Q(0),ETA,D,B]
    for a,b in zip(edges,edges[1:]):
        for j in range(1,DEPTH+1):
            l = (b-a)/2**(j+1)
            for start in (a+l,b-2*l):
                for lo in (start,start+l/2):
                    yield lo,l/2


def integrate():
    assert 2*U < 8**41*factorial(41)
    ww = weights()
    m = {ij:ZERO for ij in PAIRS}
    q = {p:ZERO for p in ALL}
    r = dict(q)
    e = dict(q)
    length = Q(0)
    for left,width in panels():
        length += width
        # Distance to the closest possible branch point in units of H.
        assert min(abs(left+width/2-t) for t in (Q(0),ETA,D,B))>=5*width/2
        for node,weight in zip(NODES,ww):
            x = I.from_q(left+node*width)
            w = I.from_q(weight*width)
            t = powers(x)
            v,f = kernel(x)
            wf = w*f
            wq = wf*GAM*v/x
            wr = w*(kernel(x-DEL)[1]-kernel(x+DEL)[1])*I.from_q(4)
            we = w*(kernel(x-REF)[1]-kernel(x+REF)[1])*I.from_q(64)
            for p,tp in t.items():
                q[p] = q[p]+tp*wq
                r[p] = r[p]+tp*wr
                e[p] = e[p]+tp*we
            for i,j in PAIRS:
                m[i,j] = m[i,j]+t[i]*t[j]*wf
    assert length==B*(1-Q(1,2**DEPTH))
    assert 2*B<10 and 10**6*5**12<2**50 and 128*250**3<2**50
    assert 5**6<2**15 and 128*5**3<2**15
    # Each analytic integrand is bounded by 2^50 on the four-radius disc.
    # Degree 71, Taylor tail <= 4/3 * 2^50 * 4^-72.  Omitted endpoints <= 2^15.
    bound = B*(3*Q(4,3)*2**50*Q(1,4**72)+Q(2**15,2**DEPTH))
    radius = I.from_q(bound).hi
    for vector in (m,q,r,e):
        for i in vector:
            vector[i] = vector[i]+I(-radius,radius)
    return m,q,r,e


def dot(x,y):
    return sum((a*b for a,b in zip(x,y)),ZERO)


def det(A):
    (a,b,c),(d,e,f),(g,h,i) = A
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)


def solve(A,b):
    den = det(A)
    assert A[0][0].lo>0 and (A[0][0]*A[1][1]-A[0][1]*A[1][0]).lo>0 and den.lo>0
    return [det([[b[i] if k==j else row[k] for k in range(3)] for i,row in enumerate(A)])/den
            for j in range(3)]


def evaluate(m,q,r,e):
    rows = []
    for ids in POWERS:
        M = [[m[min(i,j),max(i,j)] for j in ids] for i in ids]
        b,bd,bref = [[v[i] for i in ids] for v in (q,r,e)]
        u = solve(M,bd)
        j = dot(u,bd)
        w = [z/j for z in u]
        def risk(ref):
            g = list(w)
            g[0] = g[0]+(ONE-dot(w,ref))/ref[0]
            return dot(g,[dot(row,g) for row in M])
        rows.append((ONE/dot(solve(M,b),b),ONE/j,risk(b),risk(bref)))
    return rows


def certify(output):
    rows = evaluate(*integrate())
    names = ["ideal","naive","variance","reference"]
    best = {}
    for col,name in enumerate(names):
        i = min(range(8),key=lambda k:rows[k][col].hi)
        assert all(rows[i][col].hi < row[col].lo for k,row in enumerate(rows) if k!=i)
        best[name]=i
        print(name,ALPHAS[i],rows[i][col].decimal())
    assert [ALPHAS[best[n]] for n in names]==[0,Q(5,8),Q(1,4),Q(1,4)]
    ratio = rows[best["naive"]][2]/rows[best["variance"]][2]
    print("variance ratio",ratio.decimal())
    assert ratio.lo*10000>11114*U and ratio.hi*10000<11115*U
    with Path(output).open("x",newline="") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(["a","quantity","lower","upper"])
        for a,row in zip(ALPHAS,rows):
            for name,value in zip(names,row):
                writer.writerow([str(a),name,*value.decimal()])
        writer.writerow(["5/8 vs 1/4","ratio",*ratio.decimal()])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    certify(sys.argv[1])
