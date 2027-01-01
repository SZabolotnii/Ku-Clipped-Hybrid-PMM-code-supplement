"""Direct checks of the vectorised estimators, scalar identities and replay data."""
import numpy as np
import pytest

import baselines_mc as bm
import table1_mc as e7
import cusp_selector as cs
import cusp_validate as gate
import cusp_mc as mc
import cusp_ablation as ab
from cusp_summary import verify_replay

OUT = mc.TRACK/"results"/"cusp_2026-12-30"


def direct(X,y):
    n = len(y)
    inv = np.linalg.inv(X.T @ X)
    ols = inv @ (X.T @ y)
    start = bm.irls(X,y,ols,bm.w_hub)
    pilot = bm.irls(X,y,start,bm.w_bi)
    r = y-X @ pilot
    s = bm.mad(r)
    u = r/s
    scores, slopes = [], []
    for c in cs.C:
        for sp in bm.SPECS_PATP:
            phi, dp = bm.tau_columns(u,sp,c*n**(-.2))
            ref = bm.tau_columns(u,sp,.15*n**(-.25))[1]
            psi,J = bm.weights(phi,dp)
            slopes.append((pilot+s*inv@(X.T@psi)/J)[1:])
            def loss(train,valid):
                F = np.cov(phi[train].T,ddof=0)
                b = dp[train].mean(0)
                w = np.linalg.solve(F+np.eye(4)*np.trace(F)*1e-10,b)
                w = w/(w@b)
                v = ref[valid].mean(0)
                rho = 1-v@w
                corrected = phi[valid]@w + rho*phi[valid,0]/v[0]
                return corrected.var()
            allrows = np.arange(n)
            fold = [loss(np.setdiff1d(allrows,test),test) for test in np.split(allrows,5)]
            scores.append([1/J,loss(allrows,allrows),np.mean(fold)])
    return np.array(slopes),s*s*np.array(scores).T.reshape(3,3,8)


@pytest.mark.parametrize("li",[0,1,2,5,7])
def test_brute_force(li):
    rng = np.random.default_rng([20261229,li])
    X,y = mc.draw(rng,"e7",500,li)
    y = 3.5 + X[:,1:]@np.array([.2,-3.,.7,.05])+2.7*y
    slopes, scores = direct(X,y)
    _, est, pick, actual = cs.fit(X,y)
    np.testing.assert_allclose(est,slopes,rtol=2e-8,atol=1e-9)
    np.testing.assert_allclose(actual,scores,rtol=2e-8,atol=1e-9)
    assert pick[-2]==scores[2].argmin()
    assert pick[5]==scores[1].argmin()
    assert pick[0]==scores[0,0].argmin()
    for _,(coef,a,c) in gate.fit_screened(X,y).items():
        index = list(cs.C).index(c)*8+list(cs.GRID).index(a)
        np.testing.assert_allclose(coef,slopes[index],rtol=2e-8,atol=1e-9)


def test_correction_including_cross_term():
    rng = np.random.default_rng(611)
    for _ in range(250):
        z = rng.normal(size=(9,4))
        F = z.T@z
        b = rng.normal(size=4)
        b[0] = rng.uniform(.1,3)
        bd = b+rng.normal(size=4)
        h = np.linalg.solve(F,bd)
        w = h/(h@bd)
        rho = 1-w@b
        g = w+rho*np.eye(4)[0]/b[0]
        h0 = np.linalg.solve(F,b)
        w0 = h0/(h0@b)
        observed = cs.risk(w[None,None,:],F[None],b[None]).item()
        assert abs(g@b-1)<2e-13
        assert abs(observed-1/(h0@b)-(g-w0)@F@(g-w0)) < 1e-9
        assert abs(observed-1/(h@bd)-2*rho*(F@w)[0]/b[0]-rho**2*F[0,0]/b[0]**2)<1e-9
        assert cs.risk(w[None,None,:],F[None],bd[None]).item()==pytest.approx(1/(h@bd))


def test_singular_cases_and_gate():
    assert gate.peak(np.full(10,10.))==0
    assert [gate.eligible(n,5).tolist() for n in [500,2000,8000,32000]]==[[0],[0,1],[0,1],[0,1,2]]
    with pytest.raises(ValueError):
        cs.moments(np.arange(11.),4.685,[.1])
    with pytest.raises(FloatingPointError):
        cs.risk(np.zeros((1,1,4)),np.eye(4)[None],np.zeros((1,4)))
    with pytest.raises(np.linalg.LinAlgError):
        cs.fit(np.ones((500,5)),np.arange(500.))


def test_full_replay():
    assert len(verify_replay(OUT))==6


@pytest.mark.parametrize("n,li",[(500,0),(2000,2),(8000,11),(32000,2)])
def test_ablation_boundaries(n,li):
    # Regenerate the serial stream across a parallel chunk boundary.
    rng = np.random.default_rng([20261231,li,n])
    law = e7.LAWS[li][1] if li<9 else e7.gen_gauss(1.25)
    with np.load(OUT/"ablation"/f"check_{li}_{n}.npz") as data:
        for i in range(501):
            x = rng.standard_normal((n,4))
            e = law(n,rng)
            if i not in (0,499,500):
                continue
            X = np.column_stack([np.ones(n),x.astype(np.float32).astype(float)])
            y = e.astype(np.float32).astype(float)
            base,f,pick,score = cs.fit(X,y)
            z = gate.peak(gate.pilot(X,y,4.685)[2])
            np.testing.assert_allclose(data["sse"][i],np.sum(f*f,axis=1),rtol=1e-7,atol=1e-10)
            np.testing.assert_array_equal(data["ids"][i],ab.select(z,n,5,pick,score))

@pytest.mark.parametrize("n,li",[(501,0),(500,2),(2000,2),(8000,2),(32000,2),(2000,5)])
def test_single_width_interface(n,li):
    from cusp_fit import gate_old
    rng = np.random.default_rng([20261231,li,n])
    X,y = mc.draw(rng,"fresh",n,li)
    result = gate_old(X[:,1:],y)
    if n%5==0:
        v,a,c = gate.fit_screened(X,y)["GateOld"]
        assert (a,c)==(result["a"],result["c"])
        np.testing.assert_allclose(v,result["slopes"],atol=1e-9,rtol=1e-8)
    else:
        assert result["slopes"].shape==(4,) and result["c"]==1.
    with pytest.raises(ValueError):
        gate_old(X,y)   # duplicate intercept
    with pytest.raises(ValueError):
        gate_old(X[:,1:],y[:-1])
