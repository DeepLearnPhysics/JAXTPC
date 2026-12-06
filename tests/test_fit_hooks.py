"""Fitting hooks: the forward_segments mask margin and the factorised forward
(forward_segments_local + response_patch + patch_meta).

CPU, small detectors (test_sce.sce_cfg: 20 cm drift, 40 x 40 cm readout), N = 64 segments.
Parameters of the fit check: a uniform SCE displacement (3, through the map in
SimParams.sce_models) and the track end points (6), checked against the dense forward_segments.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tools.simulation import DetectorSimulator
from tools.wires import accumulate_response_signals

from test_sce import const_map, sce_cfg, write_map

N = 64
A_MM, B_MM = np.array([-150., -120., -100.]), np.array([-40., 130., 110.])


def make_sim(cfg=None, **kw):
    return DetectorSimulator(cfg or sce_cfg(two_volumes=False), include_track_hits=False,
                             differentiable=True, n_segments=N, **kw)


@pytest.fixture(scope='module')
def fit_problem(tmp_path_factory):
    """sim (with a zero SCE map), theta0 (9,) = (uniform D cm, A mm, B mm), dense and local fns."""
    path = write_map(tmp_path_factory.mktemp('sce') / 'zero.h5', const_map([0.0, 0.0, 0.0]))
    sim = make_sim(include_electric_dist=True, electric_dist_path=path)
    p0 = sim.default_sim_params
    maps0, v_map = p0.sce_models.maps, p0.sce_models.volumes.velocity_cm_us[0]
    de = jnp.full(N, 2.0, jnp.float32)
    dx = float(np.linalg.norm(B_MM - A_MM) / (N - 1))

    def params(d):          # map channels 3-5: delta t = Dx / v_map, Dy, Dz
        corr = d / jnp.stack([v_map, 1.0, 1.0])
        return p0._replace(sce_models=p0.sce_models._replace(
            maps=maps0.at[..., 3:6].set(jnp.broadcast_to(corr, maps0.shape[:-1] + (3,)))))

    def pos(t):
        return t[3:6][None] + jnp.linspace(0, 1, N)[:, None] * (t[6:9] - t[3:6])[None]

    theta0 = jnp.asarray(np.r_[[0.3, -0.2, 0.25], A_MM, B_MM], jnp.float32)
    dense = lambda th: sim.forward_segments(params(th[0:3]), pos(th), de, dx)
    local = lambda th: sim.forward_segments_local(params(th[0:3]), pos(th), de, dx)
    return sim, p0, theta0, dense, local


def _scatter(sim, k, wi, ti, inten, C):
    m = sim.patch_meta[k]
    return accumulate_response_signals(wi, ti, inten, C, m.num_wires, m.num_time, m.kW, m.kH,
                                       m.wire_zero_bin, m.time_zero_bin)


# ---------------------------------------------------------------------------
# segment_mask_margin_cm
# ---------------------------------------------------------------------------

def test_segment_mask_margin():
    """The volume spans x in [-20, 0] cm. Deposits 0.5 cm past the anode (x = -20.5) and the
    cathode (x = +0.5) are masked out (de = 0) with the default margin and kept with margin
    1 cm; in-range deposits render identically. (Whether a kept deposit reaches the readout
    is then the physics': past the cathode it can fall after the readout window.)"""
    sims = {m: make_sim(segment_mask_margin_cm=m) for m in (0.0, 1.0)}
    assert sims[0.0].segment_mask_margin_cm == 0.0 and sims[1.0].segment_mask_margin_cm == 1.0
    de = jnp.ones(4, jnp.float32)
    inside = jnp.asarray([[-100., 0., 0.], [-120., 10., 5.], [-140., 20., 10.], [-160., 30., 15.]])
    outside = inside.at[:2, 0].set(-205.0).at[2:, 0].set(5.0)
    for m, keep in ((0.0, 0.0), (1.0, 1.0)):
        dep = sims[m]._segments_to_stacked(jnp.concatenate([inside, outside]), jnp.ones(8), 3.0)
        np.testing.assert_array_equal(np.asarray(dep.de[0, :8]), [1.0] * 4 + [keep] * 4)
        np.testing.assert_array_equal(np.asarray(dep.de[0, 8:]), 0.0)          # padding
    out = [np.asarray(s.forward_segments(s.default_sim_params, inside, de, 3.0)[2]) for s in sims.values()]
    np.testing.assert_array_equal(out[0], out[1])
    assert np.abs(out[0]).max() > 0


def _single_volume(dd):
    """One 20 cm volume: dd = -1 spans x in [-20, 0] (anode -20), dd = +1 spans [0, 20] (anode 20)."""
    cfg = sce_cfg(two_volumes=True)
    cfg['volumes'] = [cfg['volumes'][0 if dd == -1 else 1]]
    cfg['volumes'][0]['id'] = 0
    return cfg


@pytest.mark.parametrize('dd', [-1, 1])
def test_margin_renders_past_anode_deposit_at_the_anode(dd):
    """A kept deposit 0.5 cm past the anode renders exactly as one at the anode (local x clamped
    to 0), not mirrored to 0.5 cm inside (|x - plane|); both drift directions."""
    sim = make_sim(_single_volume(dd), segment_mask_margin_cm=1.0)
    p = sim.default_sim_params
    sig = lambda x: [np.asarray(s) for s in sim.forward_segments(
        p, jnp.asarray([[x, 30.0, 20.0]], jnp.float32), jnp.ones(1, jnp.float32), 3.0)]
    anode = -200.0 * -dd                                        # mm
    past, at, mirror = sig(anode + dd * 5.0), sig(anode), sig(anode - dd * 5.0)
    assert max(np.abs(s).max() for s in past) > 0
    for a, b in zip(past, at):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(past, mirror))


def test_margin_validation():
    with pytest.raises(ValueError, match='single-volume'):
        make_sim(sce_cfg(two_volumes=True), segment_mask_margin_cm=0.5)
    with pytest.raises(ValueError, match='>= 0'):
        make_sim(segment_mask_margin_cm=-0.1)


# ---------------------------------------------------------------------------
# forward_segments_local + response_patch == forward_segments (value and derivative)
# ---------------------------------------------------------------------------

def test_local_forward_rebuilds_signal_and_derivative(fit_problem):
    sim, p0, theta0, dense, local = fit_problem
    S0, L = dense(theta0), local(theta0)
    assert len(L) == len(S0) == len(sim.patch_meta) == 3
    v = jnp.asarray(np.r_[np.random.default_rng(3).normal(size=3) * 0.1,
                          np.random.default_rng(4).normal(size=6) * 2.], jnp.float32)
    _, dS = jax.jvp(dense, (theta0,), (v,))
    _, dL = jax.jvp(local, (theta0,), (v,))
    for pl in range(len(S0)):
        wi, ti, dr, wo, to, inten = L[pl]
        assert wi.shape == (N,) and float(jnp.sum(inten)) > 0
        f = lambda a, b, c: sim.response_patch(p0, pl, a, b, c)
        C, dC = jax.jvp(f, (dr, wo, to), (dL[pl][2], dL[pl][3], dL[pl][4]))
        kW, kH = sim.patch_meta[pl][:2]
        assert C.shape == (N, kW, kH)
        scale = float(jnp.abs(S0[pl]).max())
        assert scale > 0
        np.testing.assert_allclose(_scatter(sim, pl, wi, ti, inten, C), S0[pl], atol=1e-5 * scale)
        dscale = float(jnp.abs(dS[pl]).max())
        assert dscale > 0
        dR = _scatter(sim, pl, wi, ti, inten, dC) + _scatter(sim, pl, wi, ti, dL[pl][5], C)
        np.testing.assert_allclose(dR, dS[pl], atol=2e-5 * dscale)


def test_local_forward_multi_volume():
    """Two volumes, a track crossing the cathode: every (volume, plane) output rebuilds
    forward_segments' signal of the same index."""
    sim = make_sim(sce_cfg(two_volumes=True))
    p = sim.default_sim_params
    pos = jnp.asarray(np.linspace([-150., -120., -100.], [150., 130., 110.], N), jnp.float32)
    de = jnp.full(N, 2.0, jnp.float32)
    S, L = sim.forward_segments(p, pos, de, 5.0), sim.forward_segments_local(p, pos, de, 5.0)
    assert len(L) == len(S) == len(sim.patch_meta) == 6
    for k, (wi, ti, dr, wo, to, inten) in enumerate(L):
        scale = float(jnp.abs(S[k]).max())
        assert scale > 0
        np.testing.assert_allclose(_scatter(sim, k, wi, ti, inten, sim.response_patch(p, k, dr, wo, to)),
                                   S[k], atol=1e-5 * scale)


def test_local_forward_refuses_emb():
    sim = make_sim(sce_cfg(two_volumes=False, model='emb'))
    with pytest.raises(ValueError, match='EMB'):
        sim.forward_segments_local(sim.default_sim_params, jnp.zeros((N, 3)), jnp.zeros(N), 3.0)


def test_forward_segments_warns_once_under_emb():
    """forward_segments under EMB: segments carry no direction, so it warns, once per simulator."""
    import warnings
    sim = make_sim(sce_cfg(two_volumes=False, model='emb'))
    args = (sim.default_sim_params, jnp.zeros((N, 3)), jnp.zeros(N), 3.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        sim.forward_segments(*args)
        sim.forward_segments(*args)
    assert sum('carry no direction' in str(x.message) for x in w) == 1


def test_hooks_need_the_differentiable_simulator():
    sim = DetectorSimulator(sce_cfg(two_volumes=False), include_track_hits=False,
                            total_pad=N, response_chunk_size=N)
    p = sim.default_sim_params
    z = jnp.zeros(N)
    for call in (lambda: sim.forward_segments_local(p, jnp.zeros((N, 3)), z, 3.0),
                 lambda: sim.response_patch(p, 0, z, z, z),
                 lambda: sim.patch_meta):
        with pytest.raises(ValueError, match='differentiable=True and n_segments=N'):
            call()
