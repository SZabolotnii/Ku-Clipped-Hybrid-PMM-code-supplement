"""Single-width implementation of the peak-screened two-stage rule from T10.

The public function takes an n-by-p design WITHOUT an intercept and returns
a slope vector plus diagnostics. Only the eight candidates at one chosen
width are evaluated. No denominator flooring or silent removal of bad rows.
"""
import numpy as np

import baselines_mc as bm
from cusp_validate import peak, eligible, pilot
from cusp_selector import C


def gate_old(x, y, cutoff=4.685):
    """Choose bandwidth first, then use the E7 exponent criterion (bisquare).

    Assumes iid observations and a continuous error law independent of the
    regressors. Constants were studied for four slopes, n >= 500. Returns
    slopes only: the pilot location is not a mean under general asymmetry.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim!=2 or y.ndim!=1 or len(x)!=len(y) or not x.shape[1]:
        raise ValueError("expected x[n,p] and y[n], p >= 1")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(cutoff) and cutoff>0):
        raise ValueError("finite data and a positive finite cutoff required")
    n = len(y)
    X = np.column_stack((np.ones(n),x))
    P = X.shape[1]
    if n<=P or np.linalg.matrix_rank(X)<P:
        raise ValueError("the design with intercept must have full rank and n > p+1")
    if np.ptp(y)==0:
        raise ValueError("constant response")
    inv, start, u, s = pilot(X, y, cutoff)
    z = peak(u)
    trigger = z>np.sqrt(np.log(n))
    c = C[eligible(n,P)[-1]] if trigger else 1.
    d = c*n**(-.2)
    def phi(v, spec):
        t = v*np.maximum(1-(v/cutoff)**2,0.)**2
        return np.column_stack([(np.sign(t) if odd else 1.)*np.abs(t)**p for p,odd in spec])
    steps = []
    info = []
    for sp in bm.SPECS_PATP:
        f = phi(u,sp)
        f -= f.mean(0)
        F = f.T @ f/n
        b = (phi(u+d,sp)-phi(u-d,sp)).mean(0)/(2*d)
        ridge = 1e-10*min(1.,(32000/n)**2)*np.trace(F)
        h = np.linalg.solve(F+ridge*np.eye(4),b)
        J = h@b
        if not np.isfinite(J) or J<=1e-10:
            raise FloatingPointError("degenerate candidate information")
        steps.append((start+s*inv@(X.T@(f@h))/J)[1:])
        info.append(J)
    k = int(np.argmax(info))
    return dict(slopes=steps[k], a=bm.GRID[k], c=float(c), delta=float(d), scale=float(s),
                z=float(z), triggered=bool(trigger))
