"""calib library: drift_velocity, the track-band Gauss-Newton (calib/banded_gn.py) and the stage-2
Newton step (Jacobi-scaled, curvature floored, trust region on the charge globals).

CPU. The banded check uses test_fit_hooks' fit problem: a small single-volume detector, N = 64
segments, theta = (uniform SCE displacement (3), track ends (6)), against the dense
forward_segments with autodiff.
"""
import types

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from calib import banded_gn as BG
from calib.drift import drift_velocity
from calib.stage2 import Stage2, inv_scaled, scaled_eig, EIG_FLOOR

from test_fit_hooks import N, fit_problem  # noqa: F401  (fixture)


# ---------------------------------------------------------------------------
# drift_velocity
# ---------------------------------------------------------------------------

# LArSoft DetectorPropertiesStandard::DriftVelocity (lardataalg, develop), Walkowiak branch,
# transcribed in float64: (T K, E V/cm) -> cm/us. Below xFit (94.9 V/cm at 87 K, 83.9 V/cm at
# 89 K) the linear branch E * uFit.
REF = {(87.0, 10.): 0.00518098, (87.0, 25.): 0.01295245, (87.0, 50.): 0.02590490, (87.0, 80.): 0.04144785,
       (87.0, 150.): 0.07511181, (87.0, 300.): 0.12218456, (87.0, 500.): 0.16056289, (87.0, 600.): 0.17440009,
       (89.0, 10.): 0.00519579, (89.0, 25.): 0.01298948, (89.0, 50.): 0.02597897, (89.0, 80.): 0.04156635,
       (89.0, 150.): 0.07321531, (89.0, 300.): 0.11795198, (89.0, 500.): 0.15442571, (89.0, 600.): 0.16757621}


@pytest.mark.parametrize('T', [87.0, 89.0])
def test_drift_velocity_matches_larsoft(T):
    E = np.array([e for t, e in REF if t == T])
    v = np.asarray(drift_velocity(jnp.asarray(E, jnp.float32), T))
    np.testing.assert_allclose(v, [REF[(T, e)] for e in E], rtol=2e-6)


def test_drift_velocity_edges_and_gradient():
    assert float(drift_velocity(500.0, 89.0)) == pytest.approx(0.154426, abs=1e-6)   # the closure's 1.54426 mm/us
    np.testing.assert_array_equal(np.asarray(drift_velocity(jnp.array([0.0, -10.0]), 89.0)), 0.0)
    E = jnp.array([0.0, 50.0, 500.0])
    g = np.asarray(jax.vmap(jax.grad(lambda e: drift_velocity(e, 89.0)))(E))
    assert np.all(np.isfinite(g)) and g[0] == 0.0 and np.all(g[1:] > 0)
    h = 0.1
    fd = (float(drift_velocity(500.0 + h, 89.0)) - float(drift_velocity(500.0 - h, 89.0))) / (2 * h)
    assert g[2] == pytest.approx(fd, rel=1e-2)


# ---------------------------------------------------------------------------
# banded_gn: loss and normal equations == dense K-weighted residual + autodiff
# ---------------------------------------------------------------------------

def _kern(w_taps, t_taps):
    """Separable symmetric K from 1D symmetric tap lists centred on 0."""
    out = []
    for taps in (w_taps, t_taps):
        R = (len(taps) - 1) // 2
        out.append((jnp.arange(-R, R + 1, dtype=jnp.int32), jnp.asarray(taps, jnp.float32)))
    return tuple(out)


def _apply_K(x, kern):
    """(K x)(w, t) = sum kw[a] kt[b] x(w + ow[a], t + ot[b]), zero outside the plane."""
    (ow, kw), (ot, kt) = kern
    ow, kw, ot, kt = (np.asarray(a) for a in (ow, kw, ot, kt))
    R = int(max(np.abs(ow).max(), np.abs(ot).max()))
    nw, nt = x.shape[-2:]
    xp = jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(R, R), (R, R)])
    out = jnp.zeros_like(x)
    for a, ca in zip(ow, kw):
        for b, cb in zip(ot, kt):
            out = out + ca * cb * xp[..., R + a:R + a + nw, R + b:R + b + nt]
    return out


KERNS = {
    'time_only': [_kern([1.0], [-0.2, 0.5, 1.6, 0.5, -0.2])] * 3,       # banded-tile path
    'separable': [_kern([0.25, 1.0, 0.25], [0.3, 1.0, 0.3])] * 3,       # scan path
}


@pytest.mark.parametrize('kname,tile,dch', [('time_only', True, 64), ('time_only', False, 4),
                                            ('separable', True, 4)])
def test_banded_normal_equations_match_dense(fit_problem, monkeypatch, kname, tile, dch):  # noqa: F811
    monkeypatch.setattr(BG, 'TILE', tile)
    sim, p0, theta0, dense, local = fit_problem
    kern = KERNS[kname]
    rng = np.random.default_rng(5)
    th_true = theta0 + jnp.asarray(np.r_[rng.normal(size=3) * 0.05, rng.normal(size=6) * 1.5], jnp.float32)
    obs = tuple(o + jnp.asarray(rng.normal(size=o.shape) * 0.05 * float(jnp.abs(o).max()), jnp.float32)
                for o in dense(th_true))
    KO = tuple(_apply_K(o, k) for o, k in zip(obs, kern))
    nrm = (1.0, 2.0, 0.5)

    # dense reference: L = sum_pl (<S,KS> - 2<S,KO>) / n^2, G = J^T K J / n^2, g = J^T (KS - KO) / n^2
    S = dense(theta0)
    J = jax.jacfwd(dense)(theta0)                                       # per plane (nw, nt, P)
    P = theta0.shape[0]
    Ld = sum(float(jnp.sum(s * (_apply_K(s, k) - 2 * ko))) / n ** 2
             for s, k, ko, n in zip(S, kern, KO, nrm))
    Gd = sum(jnp.einsum('wtp,wtq->pq', j, jnp.moveaxis(_apply_K(jnp.moveaxis(j, -1, 0), k), 0, -1)) / n ** 2
             for j, k, n in zip(J, kern, nrm))
    gd = sum(jnp.einsum('wtp,wt->p', j, _apply_K(s, k) - ko) / n ** 2
             for j, s, k, ko, n in zip(J, S, kern, KO, nrm))

    cap = N * max(m.kW * m.kH for m in sim.patch_meta)                  # every patch cell its own pixel: never overflows
    G, g, Lb, U = BG.normal_equations(sim, p0, local, theta0, jnp.eye(P, dtype=jnp.float32),
                                      KO, nrm, kern, cap, dch=dch)
    assert 0 < int(U) <= cap
    assert G.shape == (P, P) and g.shape == (P,)
    np.testing.assert_allclose(G, Gd, rtol=1e-4, atol=1e-4 * float(jnp.abs(Gd).max()))
    np.testing.assert_allclose(g, gd, rtol=1e-4, atol=1e-4 * float(jnp.abs(gd).max()))
    ref = sum(float(jnp.sum(s * _apply_K(s, k))) / n ** 2 for s, k, n in zip(S, kern, nrm))
    assert float(np.sum(np.asarray(Lb, np.float64))) == pytest.approx(Ld, abs=1e-5 * ref)

    Lb2, U2 = BG.loss(sim, p0, local, theta0, KO, nrm, kern, cap)
    assert int(U2) == int(U)
    assert float(np.sum(np.asarray(Lb2, np.float64))) == pytest.approx(Ld, abs=1e-5 * ref)


# ---------------------------------------------------------------------------
# Stage2.newton_step: modified Newton (Jacobi-scaled, eigenvalues floored) + trust region
# ---------------------------------------------------------------------------

def _stepper(K, gnames, glob_step):
    """The attributes Stage2.newton_step reads, without building a Stage2 (no muons needed)."""
    return types.SimpleNamespace(K=K, gnames=list(gnames), glob_step=glob_step, log=lambda *a: None,
                                 charge=types.SimpleNamespace(own=('gain', 'alpha', 'beta')))


def _spd(n, rng, scales):
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = Q @ np.diag(rng.uniform(1, 10, n)) @ Q.T
    return A * np.outer(scales, scales)                                 # badly scaled, well conditioned after Jacobi


def test_newton_step_is_the_newton_step_inside_the_region():
    rng = np.random.default_rng(0)
    sc = np.r_[1e-7 * np.ones(4), [3e4, 1.0]]                           # field coefficients vs globals: diag over 1e23
    A = _spd(6, rng, sc); x = np.r_[rng.standard_normal(4) * 1e6, 1e-3, 1e-2]; b = A @ x
    st = _stepper(4, ['lifetime_us', 'gain'], glob_step=0.1)
    np.testing.assert_allclose(Stage2.newton_step(st, A, b), x, rtol=1e-6)
    np.testing.assert_allclose(inv_scaled(A) @ b, x, rtol=1e-6)


def test_newton_step_trust_region_on_the_charge_globals():
    rng = np.random.default_rng(1)
    A = _spd(6, rng, np.ones(6)); x = np.r_[rng.standard_normal(3), 2.0, 0.5, -1.5]
    b = A @ x
    st = _stepper(3, ['lifetime_us', 'gain', 'beta'], glob_step=0.1)
    dc = Stage2.newton_step(st, A, b)
    ic = [4, 5]                                                        # gain, beta: the charge model's own
    assert np.abs(dc[ic]).max() == pytest.approx(0.1, rel=0.05)
    assert dc @ b > 0                                                  # still a descent direction
    st.glob_step = 0.0                                                 # off: the plain Newton step
    np.testing.assert_allclose(Stage2.newton_step(st, A, b), x, rtol=1e-8)


def test_newton_step_floors_negative_curvature():
    """An indefinite curvature (float32 accumulation in poorly constrained directions): the negative
    scaled eigenvalue is raised to EIG_FLOOR, so the step along it keeps the gradient's sign (an
    inverted Newton step would ascend there) and is b's component / EIG_FLOOR; the others are Newton."""
    rng = np.random.default_rng(2)
    Q = np.linalg.qr(rng.standard_normal((5, 5)))[0]
    A = Q @ np.diag([-1e-3, 1., 2., 3., 4.]) @ Q.T
    b = Q @ np.array([1., 1., 1., 1., 1.])
    dc = Stage2.newton_step(_stepper(5, [], 0.1), A, b)
    assert np.all(np.isfinite(dc)) and dc @ b > 0
    d, w, V = scaled_eig(A)                                            # the scaled problem the step is solved in
    assert w[0] < 0 < w[1]
    y, bs = V.T @ (dc / d), V.T @ (d * b)                              # step and gradient in the scaled eigenbasis
    assert y[0] * bs[0] > 0                                            # descent along the negative direction
    np.testing.assert_allclose(y[0], bs[0] / EIG_FLOOR, rtol=1e-6)
    np.testing.assert_allclose(y[1:], bs[1:] / w[1:], rtol=1e-6)


# ---------------------------------------------------------------------------
# stage-2 charge model: recombination parameters and the track-field angle
# ---------------------------------------------------------------------------

def _raw_cfg():
    import os, yaml
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'config', 'cubic_wireplane_config.yaml')) as f:
        return yaml.safe_load(f)


def test_recomb_params_from_create_sim_params():
    """calib.stage2.recomb_params = tools.config.create_sim_params's, as float32; a missing parameter raises."""
    from calib.stage2 import recomb_params
    from tools.config import create_sim_params
    cfg = _raw_cfg()
    for model in ('modified_box', 'emb'):
        rp, ref = recomb_params(cfg, model), create_sim_params(cfg, model).recomb_params
        assert type(rp) is type(ref) and all(np.float32(a) == b and isinstance(b, np.float32) for a, b in zip(ref, rp))
    del cfg['simulation']['charge_recombination']['recomb_parameters']['beta_90']
    with pytest.raises(KeyError):
        recomb_params(cfg, 'emb')


def test_charge_emb_angle_gradient_finite_along_the_field():
    """Charge.M with EMB: the track-field angle has finite gradients for a track along E (arccos' derivative is
    infinite there), and the value at a generic direction is the arccos angle's."""
    from calib.stage2 import Charge, recomb_params
    from tools.recombination import compute_quanta, XI_FN
    rp = recomb_params(_raw_cfg(), 'emb')
    ch = Charge(['gain', 'alpha'], rp, 'emb')
    a, phi, gl = jnp.float32(0.), jnp.zeros(2, jnp.float32), jnp.float32(1.)
    E = jnp.array([500., 0., 0.], jnp.float32)
    for u in (jnp.array([1., 0., 0.], jnp.float32), jnp.array([0.6, 0.8, 0.], jnp.float32)):
        g = jax.grad(lambda E_, u_: ch.M(a, E_, u_, phi, gl), (0, 1))(E, u)
        assert all(np.all(np.isfinite(np.asarray(x))) for x in g)
    u = jnp.array([0.6, 0.8, 0.], jnp.float32)
    ang = np.arccos(0.6)
    d = ch.dedx0 * jnp.maximum(1 + jnp.sqrt(ch.kappa / gl) * ch.zq, 0.05)
    Q, _ = compute_quanta(d, jnp.ones_like(d), jnp.full_like(d, ang), jnp.float32(500.), rp, XI_FN['emb'])
    np.testing.assert_allclose(float(ch.M(a, E, u, phi, gl)), float(jnp.mean(Q) * rp.w_value * 1e-6), rtol=1e-5)
