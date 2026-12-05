"""calib.mcs: the scattering factor and the one-trace scattering evidence of stage 2.

* the increment factor G0 reproduces calib.muon.mcs_cov (float64, exact up to round-off);
* (slow) the reduced evidence (Stage2.ev_setup + ev_eval) equals the full system's profiled chi2 + log det of the whole
  nuisance curvature (Stage2.accumulate with the scattering at l, no track passes, the same tracks and l prior), and
  ev_d012's derivatives match finite differences of ev_eval.
"""
import os
import sys

import numpy as np
import jax
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'closure', 'cosmic'))


def test_factor_basis_matches_mcs_cov():
    from calib import muon as MUON, mcs
    from calib.stage1 import smoothing_operator
    import scipy.linalg as SL
    for n, L, smooth in [(40, 300., True), (25, 120., False)]:
        step = L / n; s0 = (np.arange(n) + 0.5) * step
        m = dict(n=n, se=np.concatenate([s0, [0., s0[-1] + step / 2]]))
        if smooth:
            m['As'], tf = smoothing_operator(np.linspace(0., 1., n + 1), n); m['sf'] = tf * L
            T = SL.block_diag(m['As'], np.eye(2)); s_eval = np.concatenate([m['sf'], m['se'][n:]])
        else:
            T = np.eye(n + 2); s_eval = m['se']
        G0, mid = mcs.basis(m)
        for l in (np.log(1.2), np.log(4.)):
            C = T @ MUON.mcs_cov(l, s_eval) @ T.T
            C2 = (G0 * MUON.theta2_along(l, mid, np).repeat(2)) @ G0.T
            assert np.abs(C2 - C).max() < 1e-10 * np.abs(C).max()


@pytest.fixture(scope='module', autouse=True)
def _full_precision():
    with jax.default_matmul_precision('highest'):           # as the closure scripts (common.full_precision)
        yield


@pytest.fixture(scope='module')
def ev_problem():
    """Four ideal muons in a degree-4 field of ~1 cm rms, tracks near their optimum, the evidence reduced (ev_setup)."""
    import common as C
    import gen_ideal
    from calib.potential import PotModel
    from calib.charge import recomb_params
    from calib.stage2 import Stage2

    M = PotModel(4, C.BOX, E0=C.E0, T=C.T_K); rng = np.random.RandomState(0)
    G = M.lo + rng.uniform(size=(2000, 3)) * M.L
    c = rng.standard_normal(M.K); c *= 1.0 / np.sqrt((M.D(c, G) ** 2).sum(1).mean())
    rp = recomb_params(C.wire_cfg(), 'modified_box')
    MU = []
    for i in range(4):
        sm = gen_ideal.make(i, 7, lambda r: M.D(c, r), lambda r: np.full(len(r), C.E0), spec=C.SPECTRUM, kappa=C.KAPPA, rp=rp,
                            hit_cm=8.0, smooth=True)
        sm['crt'] = sm['rt_end'] + 4 * rng.standard_normal((2, 3)); MU.append(sm)
    S = Stage2(M, MU, rp, spectrum=C.SPECTRUM, kappa=C.KAPPA, no_recomb=True, log=lambda *a: None)
    _, _, _, TR = S.accumulate(c, S.init_tracks(), 3)
    TR = [t[:4] + (np.zeros_like(t[4]),) for t in TR]          # zero offsets: both paths trace the same points
    S.set_l_prior([m['amu'] for m in S.mu], 0.)                # l free (sd L_FREE_SD), as the evidence takes it
    Lt = S.set_scoord(TR); sf1 = [m['sf'].copy() for m in S.mu]  # true path coordinate: idempotent at fixed tracks
    assert np.allclose(S.set_scoord(TR), Lt) and all(np.allclose(m['sf'], v) for m, v in zip(S.mu, sf1))
    S.ev_setup(c, TR)
    return S, c, TR


@pytest.mark.slow
def test_laplace_momentum_matches_dense_posterior(ev_problem):
    """The Laplace posterior of each muon's log momentum (Stage2.ev_newton: mode and curvature) against the posterior
    exp(-g/2) of the same evidence and prior on a dense grid: mean, sd and coverage of the true momentum."""
    S = ev_problem[0]
    n = len(S.mu); pmu, psd = np.log(S.spectrum['median']), S.spectrum['sd']
    lo, hi = np.full(n, np.log(0.5)), np.full(n, np.log(50.))
    lm, g2, _, _ = S.ev_newton(np.full(n, pmu), lo, hi, pmu, psd)
    assert np.all(g2 > 0)
    sd_lap = np.sqrt(2 / g2)
    ls = np.linspace(np.log(0.5), np.log(50.), 241)
    g = S.ev_eval(ls) + ((ls[None] - pmu) / psd) ** 2                     # (N, grid)
    w = np.exp(-0.5 * (g - g.min(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    mean = (w * ls).sum(1); sd = np.sqrt((w * (ls - mean[:, None]) ** 2).sum(1))
    print('laplace', lm, sd_lap, 'dense', mean, sd, 'true', np.log([m['p'] for m in S.mu]))
    assert np.all(np.abs(lm - mean) < 0.3 * sd)
    assert np.all((sd_lap > 0.75 * sd) & (sd_lap < 1.33 * sd))
    assert np.all(np.abs(np.log([m['p'] for m in S.mu]) - lm) < 4 * sd_lap)


@pytest.mark.slow
def test_reduced_evidence_matches_full_system(ev_problem):
    from calib import mcs as MCS
    S, c, TR = ev_problem
    ls = np.log(np.array([1.5, 3., 8.]))
    E = S.ev_eval(ls)
    dof = np.array([S.dof(m) for m in S.mu], float)
    for j, l in enumerate(ls):
        S.set_lm(l); S.accumulate(c, TR, 0)
        full = S.pm * dof + S.ldf
        assert np.allclose(E[:, j], full, rtol=0, atol=2e-3 * np.abs(full).max() + 0.5), (E[:, j], full)
    l0 = np.full(len(S.mu), np.log(3.)); h = 0.02
    f, d1, d2 = S._ev_map(MCS.ev_d012, l0)
    Eh = S.ev_eval(np.stack([l0 - h, l0, l0 + h]))
    assert np.allclose(f, Eh[:, 1], rtol=1e-5, atol=0.05)
    assert np.allclose(d1, (Eh[:, 2] - Eh[:, 0]) / (2 * h), rtol=0.02, atol=0.5)
    # f'' by autodiff is that of the piecewise-linear CSDA tables (calib.muon: jnp.interp), which drop the d2T/dl2 term;
    # it multiplies df/dtheta2, zero at the evidence's mode, where the Laplace curvature is taken: check it there
    lm, g2, _, _ = S.ev_newton(l0, np.full(len(S.mu), np.log(0.5)), np.full(len(S.mu), np.log(50.)), 0., 1e3)
    h = 0.05; Eh = S.ev_eval(np.stack([lm - h, lm, lm + h]))
    assert np.allclose(g2, (Eh[:, 2] - 2 * Eh[:, 1] + Eh[:, 0]) / h ** 2, rtol=0.1, atol=5.), (g2, (Eh[:, 2] - 2 * Eh[:, 1] + Eh[:, 0]) / h ** 2)
