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


def test_newton_step_skips_floored_curvature():
    """An indefinite curvature (float32 accumulation in poorly constrained directions): along a
    scaled eigenvalue below EIG_FLOOR the data and prior determine nothing, so the step has no
    component there (neither an inverted Newton step, which would ascend, nor b / EIG_FLOOR, which
    would grow the undetermined coefficients); the others are Newton, and the step still descends."""
    rng = np.random.default_rng(2)
    Q = np.linalg.qr(rng.standard_normal((5, 5)))[0]
    A = Q @ np.diag([-1e-3, 1., 2., 3., 4.]) @ Q.T
    b = Q @ np.array([1., 1., 1., 1., 1.])
    dc = Stage2.newton_step(_stepper(5, [], 0.1), A, b)
    assert np.all(np.isfinite(dc)) and dc @ b > 0
    d, w, V = scaled_eig(A)                                            # the scaled problem the step is solved in
    assert w[0] < 0 < w[1]
    y, bs = V.T @ (dc / d), V.T @ (d * b)                              # step and gradient in the scaled eigenbasis
    assert abs(y[0]) < 1e-9 * np.abs(y[1:]).max()                      # not stepped along the floored direction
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
    """calib.charge.recomb_params = tools.config.create_sim_params's, as float32; a missing parameter raises."""
    from calib.charge import recomb_params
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
    from calib import muon as MUON
    from calib.charge import recomb_params
    from calib.stage2 import Charge
    from tools.recombination import compute_quanta, XI_FN
    rp = recomb_params(_raw_cfg(), 'emb')
    ch = Charge(['gain', 'alpha'], rp, kappa=0.048)
    assert ch.model == 'emb'
    a, phi, gl = jnp.float32(0.), jnp.zeros(2, jnp.float32), jnp.float32(1.)
    E = jnp.array([500., 0., 0.], jnp.float32)
    for u in (jnp.array([1., 0., 0.], jnp.float32), jnp.array([0.6, 0.8, 0.], jnp.float32)):
        g = jax.grad(lambda E_, u_: ch.M(a, E_, u_, phi, gl), (0, 1))(E, u)
        assert all(np.all(np.isfinite(np.asarray(x))) for x in g)
    u = jnp.array([0.6, 0.8, 0.], jnp.float32)
    ang = np.arccos(0.6)
    d = ch.dedx0 * MUON.landau_factor(ch.zq, ch.kappa, gl, xp=jnp)
    Q, _ = compute_quanta(d, jnp.ones_like(d), jnp.full_like(d, ang), jnp.float32(500.), rp, XI_FN['emb'])
    np.testing.assert_allclose(float(ch.M(a, E, u, phi, gl)), float(jnp.mean(Q) * rp.w_value * 1e-6), rtol=1e-5)


def test_collected_is_modified_box_and_deposit_for_charge_inverts_it():
    """calib.charge.collected (the simulator's compute_quanta) = de x the Modified Box survival ln(alpha + xi) / xi,
    xi = beta dE/dx / (density E), with the config's parameters; deposit_for_charge(collected(de)) = de; collected_slope =
    its derivative; EMB without the angle raises."""
    from calib.charge import recomb_params, collected, collected_slope, deposit_for_charge
    cfg = _raw_cfg(); rp = recomb_params(cfg, 'modified_box')
    de = np.array([0.02, 0.05, 0.2, 1.0]); dx = np.array([0.03, 0.03, 0.1, 0.3]); E = np.array([300., 500., 500., 900.])
    xi = float(rp.beta) * (de / dx) / (float(rp.density) * E / 1000.)
    ref = de * np.log(float(rp.alpha) + xi) / xi
    Q = np.asarray(collected(de, dx, E, rp), np.float64)
    np.testing.assert_allclose(Q, ref, rtol=2e-5)
    np.testing.assert_allclose(deposit_for_charge(Q, dx, E, rp), de, rtol=1e-4)
    h = 1e-3 * de
    fd = (np.asarray(collected(de + h, dx, E, rp), np.float64) - np.asarray(collected(de - h, dx, E, rp), np.float64)) / (2 * h)
    np.testing.assert_allclose(np.asarray(collected_slope(de, dx, E, rp)), fd, rtol=2e-3)
    with pytest.raises(ValueError):
        collected(de, dx, E, recomb_params(cfg, 'emb'))
    with pytest.raises(ValueError):
        deposit_for_charge(Q, dx, E, recomb_params(cfg, 'emb'))
    rb = recomb_params(cfg, 'birks')                     # Birks: the simulator's survival function
    ref = de * float(rb.A_birks) / (1 + float(rb.k_birks) * (de / dx) / (float(rb.density) * E / 1000.))
    np.testing.assert_allclose(np.asarray(collected(de, dx, E, rb), np.float64), ref, rtol=2e-5)


def test_bake_map_is_the_simulators_map(tmp_path):
    """calib.bake.write_map -> the simulator's HDF5 shared map: read_map returns D, E, Dinv; the simulator's loader takes
    it, and its drift time at a runtime velocity v is (x + Dx) / v, its landing shift (Dy, Dz), its field E."""
    from calib.bake import write_map, read_map
    from tools.efield_distortions import load_sce_maps_local, stack_sce_maps, make_sce_fn
    from test_sce import sce_cfg, volumes_of
    rng = np.random.RandomState(0)
    shape, v0, E0 = (4, 5, 5), 0.156, 500.
    D = rng.normal(scale=0.5, size=shape + (3,)); E = (np.array([E0, 0, 0]) + rng.normal(scale=20., size=shape + (3,)))
    Dinv = -D
    lo, step = np.array([0., -20., -20.]), np.array([20. / 3, 10., 10.])
    p = write_map(str(tmp_path / 'm.h5'), D, E, lo, step, v0, Dinv)
    m = read_map(p)
    np.testing.assert_allclose(m['D'], D, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(m['E'], E, rtol=1e-6)
    np.testing.assert_allclose(m['Dinv'], Dinv, rtol=1e-6)
    assert m['v0'] == pytest.approx(v0)
    vols = volumes_of(sce_cfg(two_volumes=False))
    sm = stack_sce_maps(load_sce_maps_local(p, vols), v0)
    vs = jax.tree_util.tree_map(lambda a: a[0], sm.volumes)
    nodes = np.stack(np.meshgrid(*[lo[i] + step[i] * np.arange(shape[i]) for i in range(3)], indexing='ij'), -1)
    pos = jnp.asarray(nodes.reshape(-1, 3), jnp.float32)
    v = 0.16
    out = make_sce_fn(sm.maps, vs, E0)(pos, v)
    Dr = D.reshape(-1, 3)
    np.testing.assert_allclose(pos[:, 0] / v + np.asarray(out.drift_time_corr_us), (pos[:, 0] + Dr[:, 0]) / v, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out.drift_yz_corr_cm), Dr[:, 1:], atol=1e-5)
    Eg = E.reshape(-1, 3) * np.array([-vols[0].drift_direction, 1, 1])          # bake's E is local (frame F)
    np.testing.assert_allclose(np.asarray(out.efield_correction) * E0, Eg, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize('dd', [1, -1])
def test_frame_from_geometry(dd):
    """calib.frame.Frame from a volume's geometry: x = distance from the anode (x_local = dd (x_anode - x)), y centred,
    z from the low edge; to_F inverts to_global_mm; mm_scale is d(F)/d(global mm); the box maps onto [lo, hi]."""
    from calib.frame import Frame
    geo = {'ranges': [[10., 210.], [-150., 250.], [-300., 200.]], 'drift_direction': dd}
    fr = Frame(geo)
    rng = np.random.RandomState(0); r = fr.lo + rng.uniform(size=(50, 3)) * fr.L
    g = fr.to_global_mm(r)
    np.testing.assert_allclose(fr.to_F(g), r, atol=1e-9)
    x_anode = 210. if dd == 1 else 10.
    np.testing.assert_allclose(r[:, 0], dd * (x_anode - g[:, 0] / 10), atol=1e-9)
    np.testing.assert_allclose(fr.to_F(g + np.eye(3)[None, 0]) - r, np.broadcast_to([fr.mm_scale[0], 0, 0], r.shape), atol=1e-9)
    lo_g, hi_g = fr.box_mm
    corners = fr.to_F(np.array([lo_g, hi_g]))
    np.testing.assert_allclose(np.sort(corners, 0), np.array([fr.lo, fr.hi]), atol=1e-9)
    np.testing.assert_allclose(fr.to_local(r)[:, 2], r[:, 2] - 250., atol=1e-9)


def test_momentum_grid_follows_the_spectrum():
    """calib.muon.l_grid: from ln pmin to ln median + L_TAIL_SD sd at L_STEP; l_prior is normalised on it and zero below
    the range needed to cross L_cm."""
    from calib import muon as MUON
    for spec in (dict(median=3.0, sd=0.8, pmin=1.0), dict(median=10.0, sd=0.5, pmin=2.0)):
        lg = MUON.l_grid(spec)
        assert lg[0] == pytest.approx(np.log(spec['pmin'])) and np.all(np.diff(lg) == pytest.approx(MUON.L_STEP))
        assert lg[-1] == pytest.approx(np.log(spec['median']) + MUON.L_TAIL_SD * spec['sd'], abs=MUON.L_STEP)
        lp = MUON.l_prior(300., spec)
        assert lp.shape == lg.shape and np.exp(lp).sum() == pytest.approx(1.0)
        assert np.all(np.isinf(lp[MUON.csda_range(lg, np) <= 300.]))


def test_stage2_and_stage1_need_their_physics_inputs(tmp_path):
    """no hidden defaults: Stage2 without the spectrum or kappa, Stage1 without kappa, Noise without taps_tol raise;
    Truth refuses a field made at another nominal field."""
    from calib.stage2 import Stage2
    from calib.stage1 import Stage1, Noise
    from calib.truth import Truth, make_field
    with pytest.raises(TypeError):
        Stage2(None, [], None, kappa=0.048)
    with pytest.raises(TypeError):
        Stage2(None, [], None, spectrum=dict(median=3.0, sd=0.8, pmin=1.0))
    with pytest.raises(TypeError):
        Stage1(None, None)
    with pytest.raises(TypeError):
        Noise(None, 1.0)
    p = make_field(str(tmp_path / 't.npz'), box=(100., 100., 100.), E0=500., h=25.)
    Truth(p, (100., 100., 100.), E0=500., T=89.)
    with pytest.raises(ValueError):
        Truth(p, (100., 100., 100.), E0=400., T=89.)
    with pytest.raises(ValueError):
        Truth(p, (100., 200., 100.), E0=500., T=89.)
