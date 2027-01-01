"""Pilot-corrected selection of (exponent, difference width) on the bisquare grid.

weights and validation moments use the same pilot. Input rows must be i.i.d.
All slopes are returned, so a choice can be evaluated without rerunning the fit.
"""
import numpy as np
import baselines_mc as bm

GRID = np.array(bm.GRID)
C = np.array([1., .5, .2])
N_A = len(GRID)
K = 5
RULES = ("old", "half", "small", "naive", "plug1", "plug", "cv1", "cv", "safe")
# Evaluate the two changing columns of every basis once, sharing tau and tau^2.
POWERS = np.array([p for sp in bm.SPECS_PATP for p, _ in sp[1:3]])
INDEX = np.array([[0, 2*i+1, 2*i+2, 2*N_A+1] for i in range(N_A)])


def columns(x, cutoff):
    t = x * np.maximum(1 - (x / cutoff)**2, 0.)**2
    a = np.abs(t)
    with np.errstate(divide="ignore"):
        z = np.exp(POWERS[:, None] * np.log(a))
    z *= np.sign(t)
    return np.vstack((t, z, t*t))


def moments(u, cutoff, widths, k=K):
    """Fold raw moments and differences. Each block has the same size."""
    n = len(u)
    if n % k:
        raise ValueError("equal folds required")
    phi = columns(u, cutoff)
    parts = phi.reshape(len(phi), k, -1).transpose(1, 0, 2)
    means = parts.mean(2)
    second = parts @ parts.swapaxes(1, 2) / (n//k)

    def diff(d):
        pair = columns(u+d, cutoff) - columns(u-d, cutoff)
        return pair.reshape(len(phi), k, -1).mean(2).T / (2*d)

    b = np.stack([diff(d) for d in widths], axis=1)
    return phi, means, second, b[:, :, INDEX]


def covariance(m, second):
    mat = second - m[..., :, None]*m[..., None, :]
    return mat[..., INDEX[:, :, None], INDEX[:, None, :]]


def weights(F, b, n):
    # Same ridge as E7 through 32000; let it vanish in the asymptotic argument.
    ridge = 1e-10 * min(1., (32000/n)**2) * F.trace(axis1=-2, axis2=-1)
    reg = F + ridge[..., None, None]*np.eye(F.shape[-1])
    h = np.linalg.solve(reg, b.swapaxes(-3, -2).swapaxes(-2, -1))
    h = h.swapaxes(-2, -1).swapaxes(-3, -2)
    J = (h*b).sum(-1)
    if np.any(J <= 1e-10) or not np.isfinite(J).all():
        raise FloatingPointError("degenerate information")
    return h / J[..., None], 1/J


def risk(w, F, b_ref):
    """Variance divided by common scale squared. b_ref and F on evaluation rows."""
    if np.any(np.abs(b_ref[..., 0]) <= 1e-10):
        raise FloatingPointError("pilot derivative too small")
    rho = 1 - (w * b_ref[..., None, :, :]).sum(-1)
    g = w.copy()
    g[..., 0] += rho / b_ref[..., None, :, 0]
    return np.einsum("...cai,...aij,...caj->...ca", g, F, g)


def select(old, plug, folds):
    anchor = old[0].argmin()
    by_fold = folds.reshape(len(folds), -1)
    cv = by_fold.mean(0)
    top = cv.argmin()
    gain = by_fold[:, anchor] - by_fold[:, top]
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    safe = top if gain.mean() > 2*se else anchor
    return np.array([anchor, N_A+old[1].argmin(), 2*N_A+old[2].argmin(),
                     old.argmin(), plug[0].argmin(), plug.argmin(),
                     cv[:N_A].argmin(), top, safe], dtype=np.int16)


def fit(X, y, cutoff=4.685):
    """X includes intercept. Return all slope vectors, selected indices and criteria.

    Stop with an explicit error on a failed pilot, singular design or unusable
    candidate instead of silently deleting a replication.
    """
    n = len(y)
    inv = np.linalg.inv(X.T @ X)
    ols = inv @ (X.T @ y)
    hub = bm.irls(X, y, ols, bm.w_hub)
    def bisquare(x):
        return np.where(np.abs(x) < cutoff, (1 - (x / cutoff)**2)**2, 0.)
    pilot = bm.irls(X, y, hub, bisquare)
    r = y-X @ pilot
    s = bm.mad(r)
    if not s > 0:
        raise FloatingPointError("nonpositive MAD")
    widths = np.r_[C*n**(-.2), .15*n**(-.25)]
    phi, m, m2, b = moments(r/s, cutoff, widths)
    mbar, m2bar, bbar = m.mean(0), m2.mean(0), b.mean(0)
    F = covariance(mbar, m2bar)
    w, old = weights(F, bbar[:-1], n)
    plug = risk(w, F, bbar[-1])

    def train(v):
        return (v.sum(0)-v)/(K-1)
    train_F = covariance(train(m), train(m2))
    train_w, _ = weights(train_F, train(b[:, :-1]), n)
    folds = risk(train_w, covariance(m, m2), b[:, -1])
    picks = select(old, plug, folds)
    transform = (inv @ (X.T @ (phi.T - mbar)))[1:]
    steps = np.einsum("pai,cai->cap", transform[:, INDEX], w)
    slopes = (pilot[1:] + s*steps).reshape(-1, X.shape[1]-1)
    scores = s*s*np.array([old, plug, folds.mean(0)])
    if not np.isfinite(scores).all() or not np.isfinite(slopes).all():
        raise FloatingPointError("nonfinite fit")
    return np.array([ols[1:], pilot[1:], hub[1:]]), slopes, picks, scores
