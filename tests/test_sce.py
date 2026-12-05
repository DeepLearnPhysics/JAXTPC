"""Gradients through the SCE map lookup and the EMB track-field angle (CPU, no response kernels).

- position gradient of the per-deposit SCE outputs (make_sce_fn on a map loaded from a `shared`
  HDF5 map) vs finite differences in float64: central inside a cell, a subgradient on grid nodes
  and faces, 0 along an axis clamped outside the grid;
- compute_phi_drift / track_field_angle: the angle and its gradients are finite for a track
  parallel to E and at E = 0 (arccos of |cos| gives NaN there), the generic angle is arccos |cos|.

Helpers (sce_cfg, const_map, random_map, write_map) are shared with test_sce_sim.py and
test_fit_hooks.py. The map loading, frames and per-volume scan are tested in
test_sce_multivolume.py and test_efield_distortions.py.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tools.config import create_sim_config
from tools.efield_distortions import load_sce_maps_local, make_sce_fn, stack_sce_maps
from tools.utils import save_sce_data

V_CM_US = 0.16                  # configured drift velocity (config: 1.6 mm/us)
E0 = 500.0


def sce_cfg(two_volumes=True, y_range=(-20.0, 20.0), z_range=(-20.0, 20.0), model='modified_box'):
    """Two 20 cm drift volumes (cathode at x = 0) with U/V/Y planes; raw config dict."""
    planes = [
        {'plane_id': 0, 'type': 'first_induction', 'angle': 60.0, 'wire_spacing': 0.3,
         'distance_from_anode': 0.6, 'bias_voltage': -200.0},
        {'plane_id': 1, 'type': 'second_induction', 'angle': -60.0, 'wire_spacing': 0.3,
         'distance_from_anode': 0.3, 'bias_voltage': -200.0},
        {'plane_id': 2, 'type': 'collection', 'angle': 0.0, 'wire_spacing': 0.3,
         'distance_from_anode': 0.0, 'bias_voltage': 500.0}]
    yz = [list(y_range), list(z_range)]
    vols = [{'id': 0, 'geometry': {'ranges': [[-20.0, 0.0]] + yz, 'drift_direction': -1},
             'planes': planes}]
    if two_volumes:
        vols.append({'id': 1, 'geometry': {'ranges': [[0.0, 20.0]] + yz, 'drift_direction': 1},
                     'planes': planes})
    rp = ({'alpha': 0.93, 'beta': 0.212} if model == 'modified_box' else
          {'alpha': 0.93, 'beta': 0.212, 'alpha_emb': 0.904, 'beta_90': 0.204, 'R_anisotropy': 1.25})
    return {
        'volumes': vols,
        'readout': {'sampling_rate': 2.0, 'electrons_per_adc': 182},
        'simulation': {
            'drift': {'velocity': V_CM_US * 10, 'longitudinal_diffusion': 6.2,
                      'transverse_diffusion': 16.3, 'electron_lifetime': 10.0},
            'charge_recombination': {'model': model, 'recomb_parameters': rp}},
        'medium': {'type': 'liquid_argon',
                   'properties': {'density': 1.396, 'ionization_energy': 23.6, 'excitation_ratio': 0.21},
                   'temperature': 87.0, 'pressure': 1.0},
        'electric_field': {'field_strength': E0},
    }


def volumes_of(cfg):
    return create_sim_config(cfg, total_pad=64, include_track_hits=False).volumes


def const_map(d, e=(E0, 0.0, 0.0), shape=(5, 5, 5), x_len=20.0, yz_half=20.0, v=V_CM_US):
    """A uniform `shared` (local-frame) map over x in [0, x_len], y, z in [-yz_half, yz_half] cm:
    displacement d = (Dx, Dy, Dz) cm (delta t = Dx / v at map velocity v) and field e (V/cm,
    x along x_local)."""
    lo, hi = np.array([0., -yz_half, -yz_half]), np.array([x_len, yz_half, yz_half])
    corr = np.asarray(d, np.float64) / np.array([v, 1.0, 1.0])
    return dict(efield_map=np.broadcast_to(np.asarray(e, np.float32), shape + (3,)).copy(),
                drift_correction_map=np.broadcast_to(corr.astype(np.float32), shape + (3,)).copy(),
                origin_cm=lo, spacing_cm=(hi - lo) / (np.array(shape) - 1), drift_velocity_cm_us=v)


def random_map(seed, shape=(5, 4, 3), x_len=20.0, yz_half=20.0, v=V_CM_US):
    """A random `shared` map: |D| <= 0.5 cm, E = E0 x + up to 40 V/cm per component."""
    rng = np.random.RandomState(seed)
    m = const_map([0, 0, 0], shape=shape, x_len=x_len, yz_half=yz_half, v=v)
    m['drift_correction_map'] = (rng.uniform(-0.5, 0.5, shape + (3,)) / np.array([v, 1, 1])).astype(np.float32)
    m['efield_map'] = (np.array([E0, 0, 0]) + rng.uniform(-40, 40, shape + (3,))).astype(np.float32)
    return m


def write_map(path, m):
    """Write a `shared` map dict to an HDF5 SCE map file; returns the path."""
    save_sce_data(str(path), shared=m)
    return str(path)


def test_position_gradient_matches_finite_difference(tmp_path):
    """d(outputs)/d(position) through the trilinear lookup (float64) == finite differences: central inside a cell;
    at a grid node and on the faces (kinks / the clamp) the gradient is a subgradient, between the two one-sided
    differences (interpolate_maps' clip splits a tie exactly on a face: half the inside derivative), and 0 along
    an axis clamped outside the grid."""
    m = random_map(9)
    st = stack_sce_maps(load_sce_maps_local(write_map(tmp_path / 'm.h5', m), volumes_of(sce_cfg())), V_CM_US)
    was = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        st = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), st)
        fn = make_sce_fn(st.maps, jax.tree.map(lambda a: a[1], st.volumes), E0)
        w = jnp.asarray(np.random.RandomState(3).standard_normal(6))

        def f(p):
            o = fn(p[None], V_CM_US)
            return jnp.concatenate([o.drift_time_corr_us, o.drift_yz_corr_cm[0], o.efield_correction[0]]) @ w
        lo, step = m['origin_cm'], m['spacing_cm']
        pts = {'interior': np.array([7.3, -4.1, 6.2]), 'node': lo + step * np.array([2, 1, 1]),
               'lower face': np.array([0.0, -4.1, 6.2]), 'upper face': np.array([20.0, -4.1, 6.2]),
               'outside x': np.array([23.0, -4.1, 6.2])}
        h = 1e-6
        for name, p in pts.items():
            g = np.asarray(jax.grad(f)(jnp.asarray(p)))
            assert np.all(np.isfinite(g)), name
            for a in range(3):
                e = np.zeros(3); e[a] = h
                fp, f0, fm = (float(f(jnp.asarray(p + s * e))) for s in (1, 0, -1))
                fwd, bwd, cen = (fp - f0) / h, (f0 - fm) / h, (fp - fm) / (2 * h)
                if name == 'interior':
                    assert g[a] == pytest.approx(cen, rel=1e-6, abs=1e-9), (name, a)
                else:
                    tol = 1e-6 * max(1., abs(g[a]))
                    assert min(fwd, bwd) - tol <= g[a] <= max(fwd, bwd) + tol, (name, a, g[a], fwd, bwd)
            if name == 'outside x':
                assert g[0] == 0.0
    finally:
        jax.config.update('jax_enable_x64', was)


def test_emb_angle_gradient_finite():
    """compute_phi_drift: the angle and its gradients are finite for a track parallel to E and at E = 0
    (arccos' derivative is infinite at |cos| = 1); the generic angle is arccos |cos(track, E)|."""
    from tools.physics import compute_phi_drift
    th, ph = jnp.array([np.pi / 2, 0.3]), jnp.array([0.0, 1.1])    # track 0 along +x
    for E in (jnp.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.2]]), jnp.array([[0.0, 0.0, 0.0], [0.9, 0.1, 0.2]])):
        ang, mag = compute_phi_drift(E, th, ph, E0)
        assert float(ang[0]) == pytest.approx(0.0, abs=1e-6)

        def tot(e, t):
            a_, m_ = compute_phi_drift(e, t, ph, E0)
            return jnp.sum(a_) + jnp.sum(m_)
        gE, gt = jax.grad(tot, argnums=(0, 1))(E, th)
        assert bool(jnp.all(jnp.isfinite(gE))) and bool(jnp.all(jnp.isfinite(gt)))
    t1 = np.array([np.sin(0.3) * np.cos(1.1), np.sin(0.3) * np.sin(1.1), np.cos(0.3)]); e1 = np.array([0.9, 0.1, 0.2])
    ref = np.arccos(abs(t1 @ e1) / np.linalg.norm(e1))
    assert float(compute_phi_drift(jnp.array([e1]), th[1:], ph[1:], E0)[0][0]) == pytest.approx(ref, rel=1e-5)


def test_track_field_angle():
    """track_field_angle: in [0, pi/2], symmetric in the sign of either vector, 0 for parallel and zero vectors."""
    from tools.physics import track_field_angle, safe_norm
    rng = np.random.RandomState(4)
    t, e = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    a = np.asarray(track_field_angle(jnp.asarray(t), jnp.asarray(e)))
    ref = np.arccos(np.abs((t * e).sum(1)) / np.linalg.norm(t, axis=1) / np.linalg.norm(e, axis=1))
    np.testing.assert_allclose(a, ref, atol=1e-5)
    np.testing.assert_allclose(np.asarray(track_field_angle(jnp.asarray(-t), jnp.asarray(e))), a, atol=1e-6)
    assert float(track_field_angle(jnp.array([1., 0, 0]), jnp.array([3., 0, 0]))) == 0.0
    assert float(track_field_angle(jnp.array([1., 0, 0]), jnp.zeros(3))) == 0.0
    assert float(jax.grad(lambda v: safe_norm(v))(jnp.zeros(3)).sum()) == 0.0
