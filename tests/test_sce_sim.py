"""SCE maps through the full DetectorSimulator (needs the response kernels; marked slow).

- the defining property of the displacement: a map with a constant displacement D (delta t =
  Dx / v_map, Dy, Dz) renders a deposit at r exactly as no SCE renders it at r + D, in both drift
  directions (one `shared` local-frame map), with scan and vmap volume iteration;
- jax.grad of a forward_segments loss w.r.t. single map values == central finite differences
  (field, delta t, Dy, Dz channels);
- forward() and forward_segments() reproduce process_event() with a map (216 cm drift).
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tools.loader import build_deposit_data
from tools.output import to_dense
from tools.simulation import DetectorSimulator

from test_sce import V_CM_US, const_map, random_map, sce_cfg, write_map

pytestmark = [pytest.mark.slow, pytest.mark.requires_kernels]

PAD = 512


def sce_kw(path):
    return dict(include_electric_dist=True, electric_dist_path=path)


def deposits(sim, pos_cm):
    n = len(pos_cm)
    return build_deposit_data(np.asarray(pos_cm, np.float32) * 10, np.full(n, 2.0, np.float32),
                              np.full(n, 0.3, np.float32), sim.config, track_ids=np.zeros(n, np.int32),
                              group_size=5, gap_threshold_mm=5.0)


def dense(sim, dep):
    sig, _, _ = sim.process_event(dep, key=jax.random.PRNGKey(0))
    return {k: np.asarray(v) for k, v in to_dense(sig, sim.config).items()}


@pytest.mark.parametrize('iterate', ['scan', 'vmap'])
def test_map_equals_displaced_deposits(tmp_path, iterate):
    """A constant-D map == no SCE with every deposit moved by D (local frame: global x moves by
    -drift_direction Dx), in both volumes."""
    d = np.array([0.7, 0.5, -0.4])
    kw = dict(total_pad=PAD, response_chunk_size=PAD // 2, include_track_hits=False, iterate_mode=iterate)
    sim = DetectorSimulator(sce_cfg(), **kw, **sce_kw(write_map(tmp_path / 'm.h5', const_map(d))))
    nom = DetectorSimulator(sce_cfg(), **kw)
    rng = np.random.RandomState(3)
    pts = np.concatenate([rng.uniform([-17, -15, -15], [-3, 15, 15], (100, 3)),
                          rng.uniform([3, -15, -15], [17, 15, 15], (100, 3))])
    moved = pts.copy()
    for v, dd in enumerate((-1, 1)):
        sl = slice(100 * v, 100 * (v + 1))
        moved[sl, 0] -= dd * d[0]
        moved[sl, 1:] += d[1:]
    a, b = dense(sim, deposits(sim, pts)), dense(nom, deposits(nom, moved))
    assert a.keys() == b.keys()
    for k in b:
        scale = float(np.abs(b[k]).max())
        assert scale > 0, k
        np.testing.assert_allclose(a[k], b[k], atol=1e-4 * scale, err_msg=str(k))


@pytest.fixture(scope='module')
def grad_setup(tmp_path_factory):
    path = write_map(tmp_path_factory.mktemp('sce') / 'm.h5', random_map(9, shape=(5, 5, 5)))
    sim = DetectorSimulator(sce_cfg(two_volumes=False), include_track_hits=False, differentiable=True,
                            n_segments=128, **sce_kw(path))
    rng = np.random.RandomState(1)
    pos = jnp.asarray(rng.uniform([-17, -12, -12], [-3, 12, 12], (128, 3)) * 10, jnp.float32)
    de = jnp.asarray(rng.uniform(1.0, 3.0, 128), jnp.float32)
    p0 = sim.default_sim_params
    sig0 = sim.forward_segments(p0, pos, de, 3.0)
    w = [jnp.asarray(rng.normal(size=s.shape), jnp.float32) for s in sig0]
    ref = [float(jnp.sqrt(jnp.sum(s ** 2))) for s in sig0]

    def loss(maps):
        sig = sim.forward_segments(p0._replace(sce_models=p0.sce_models._replace(maps=maps)), pos, de, 3.0)
        return sum(jnp.sum(s * wi) / r for s, wi, r in zip(sig, w, ref))
    return p0, jax.jit(loss)


# SCEMaps.maps channels: E (V/cm) 0-2; delta t (us) 3, Dy, Dz (cm) 4-5.
# h, from an h-scan of this loss (float64 central differences converge to the AD value to < 1e-9):
# the signal is piecewise smooth in D (sub-bin interpolation of the response: kinks within ~1e-3 cm
# of a node), so D needs h ~ 6e-4 cm (delta t: 6e-4 cm / v); the field enters smoothly but weakly
# (the loss moves ~1e-5 per V/cm), so E needs h ~ 32 V/cm to clear float32 round-off of the loss.
# Worst float32 error of the three entries per channel at these h: 0.5%.
@pytest.mark.parametrize('chan,h', [(3, 6.25e-4 / V_CM_US), (4, 6.25e-4), (5, 6.25e-4), (0, 32.0), (1, 32.0)])
def test_map_value_gradient_matches_finite_difference(grad_setup, chan, h):
    """d loss / d (one map entry) by jax.grad == central finite difference, for the three
    largest-gradient entries of a channel."""
    p0, loss = grad_setup
    m0 = p0.sce_models.maps
    g = jax.grad(loss)(m0)
    assert bool(jnp.all(jnp.isfinite(g)))
    gt = np.asarray(g[0, ..., chan])
    assert np.abs(gt).max() > 0
    for flat in np.argsort(-np.abs(gt).ravel())[:3]:
        idx = (0,) + np.unravel_index(flat, gt.shape) + (chan,)
        fd = (float(loss(m0.at[idx].add(h))) - float(loss(m0.at[idx].add(-h)))) / (2 * h)
        assert fd == pytest.approx(float(g[idx]), rel=0.05, abs=0.02 * float(np.abs(gt).max())), idx


def test_differentiable_matches_production_with_map(tmp_path, compact_detector, synthetic_tracks):
    """With an SCE map, forward() and forward_segments() reproduce process_event() on every
    plane (216 cm drift), and the map acts."""
    det = compact_detector()
    path = write_map(tmp_path / 'm.h5', random_map(21, shape=(7, 5, 5), x_len=216.0, yz_half=30.0))
    n = 64
    prod = DetectorSimulator(det, total_pad=n, response_chunk_size=n // 2, include_track_hits=False, **sce_kw(path))
    diff = DetectorSimulator(det, differentiable=True, n_segments=n, **sce_kw(path))
    dep = synthetic_tracks(prod.config)
    sig_prod, _, _ = prod.process_event(dep)
    sig_diff = diff.forward(diff.default_sim_params, dep)
    nominal, _, _ = DetectorSimulator(det, total_pad=n, response_chunk_size=n // 2,
                                      include_track_hits=False).process_event(dep)
    for i, k in enumerate((v, p) for v in range(2) for p in range(3)):
        a, b = np.asarray(sig_prod[k]), np.asarray(sig_diff[i])
        assert np.abs(a).max() > 1.0
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-5, k
        assert np.linalg.norm(a - np.asarray(nominal[k])) / np.linalg.norm(a) > 1e-2
    rng = np.random.RandomState(11)
    pos = rng.uniform([-2000, -250, -250], [2000, 250, 250], (40, 3)).astype(np.float32)
    de = np.linspace(0.5, 1.5, 40, dtype=np.float32)
    dep2 = build_deposit_data(pos, de, np.full(40, 3.0, np.float32), diff.config)
    ref = diff.forward(diff.default_sim_params, dep2)
    seg = diff.forward_segments(diff.default_sim_params, jnp.asarray(pos), jnp.asarray(de), 3.0)
    for r, s in zip(ref, seg, strict=True):
        r, s = np.asarray(r), np.asarray(s)
        assert np.abs(r).max() > 1.0
        assert np.linalg.norm(r - s) / np.linalg.norm(r) < 1e-5
