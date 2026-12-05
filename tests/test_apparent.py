"""
Apparent (nominal-frame) position of points: tools/apparent.py, and the
space-charge maps written to /config/sce (production/save.write_sce_config).

- without SCE, x_app = x - drift_direction * v * t, y and z unchanged, both drift directions
- volume assignment equals the loader's (build_deposit_data), faces included
- NaN / outside every volume give no position and a status
- the numpy interpolation equals interpolate_maps, on and off the grid, several maps
- with SCE, the apparent position equals what the simulator's own chain computes
  (loader -> local frame -> load_sce_maps_local/stack_sce_maps -> compute_volume_physics):
  x from t0 + corrected drift time, y/z from the displaced position
- constant corrections give the analytic shift (delta t scaled by the map velocity)
- /config/sce round trip: write_config3 -> read_geometry -> same positions as the simulator
  maps; include_sce without config/sce raises; include_sce disagreeing with the maps raises
All CPU, synthetic.
"""

from collections import namedtuple
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tools import apparent as ap
from tools.config import create_sim_config, create_sim_params
from tools.efield_distortions import interpolate_maps, load_sce_maps_local, make_sce_fn, stack_sce_maps
from tools.loader import build_deposit_data
from tools.physics import compute_volume_physics
from tools.utils import save_sce_data

E0 = 500.0
V0 = 0.16


@pytest.fixture(scope='module')
def wire_setup():
    """cubic_wireplane: two volumes, drift directions -1 and +1."""
    from tools.geometry import generate_detector
    det = generate_detector('config/cubic_wireplane_config.yaml')
    cfg = create_sim_config(det, total_pad=4096, response_chunk_size=1024)
    params = create_sim_params(det)
    return det, cfg, params


def _points(cfg, n, rng, margin_cm=0.0):
    """Random points inside every volume (global mm) and times (us)."""
    pts = []
    for vol in cfg.volumes:
        r = np.array(vol.ranges_cm)
        lo, hi = r[:, 0] + margin_cm, r[:, 1] - margin_cm
        pts.append(rng.uniform(lo, hi, size=(n, 3)))
    xyz = np.concatenate(pts) * 10.0
    t = rng.uniform(-400.0, 1500.0, size=len(xyz))
    return xyz, t


def _nominal_geom(cfg, params):
    return ap.geometry_from_simulator(cfg, params)


# -------------------------------------------------------------------------
# No space charge
# -------------------------------------------------------------------------

def test_nominal_formula(wire_setup):
    _, cfg, params = wire_setup
    rng = np.random.default_rng(0)
    xyz, t = _points(cfg, 500, rng)
    geom = _nominal_geom(cfg, params)
    out, vol, st = ap.apparent_position(xyz, t, geom)
    assert (st == ap.OK).all() and (vol >= 0).all()
    dd = geom['drift_direction'][vol]
    v_mm_us = float(params.velocity_cm_us) * 10.0
    np.testing.assert_allclose(out[:, 0], xyz[:, 0] - dd * v_mm_us * t, atol=1e-6)
    np.testing.assert_allclose(out[:, 1:], xyz[:, 1:], atol=1e-9)
    assert set(np.unique(dd)) == {-1, 1}


def test_t_zero_is_identity(wire_setup):
    _, cfg, params = wire_setup
    xyz, _ = _points(cfg, 100, np.random.default_rng(1))
    out, _, _ = ap.apparent_position(xyz, np.zeros(len(xyz)), _nominal_geom(cfg, params))
    np.testing.assert_allclose(out, xyz, atol=1e-6)


def test_volume_matches_loader(wire_setup):
    """Same volume as build_deposit_data, also for points exactly on faces and outside."""
    _, cfg, params = wire_setup
    rng = np.random.default_rng(2)
    xyz, t = _points(cfg, 200, rng, margin_cm=-5.0)       # some outside
    faces = []
    for vol in cfg.volumes:
        r = np.array(vol.ranges_cm) * 10.0
        c = r.mean(axis=1)
        for ax in range(3):
            for k in range(2):
                p = c.copy(); p[ax] = r[ax, k]; faces.append(p)
    xyz = np.concatenate([xyz, np.array(faces)]).astype(np.float32)
    n = len(xyz)
    d = build_deposit_data(xyz, np.ones(n, np.float32), np.full(n, 3.0, np.float32), cfg)
    loader_vol = np.full(n, -1)
    for v, idx in enumerate(d.original_indices):
        assert (loader_vol[idx] == -1).all()
        loader_vol[idx] = v
    _, vol, st = ap.apparent_position(xyz, np.zeros(n), _nominal_geom(cfg, params))
    np.testing.assert_array_equal(vol, loader_vol)
    assert (st[vol < 0] == ap.OUTSIDE).all()
    assert (vol < 0).any() and (vol >= 0).any()


def test_invalid_points(wire_setup):
    _, cfg, params = wire_setup
    xyz = np.array([[np.nan, 0, 0], [0, 0, 0], [1e6, 0, 0], [0, 0, 0]])
    t = np.array([0.0, np.inf, 0.0, 0.0])
    out, vol, st = ap.apparent_position(xyz, t, _nominal_geom(cfg, params))
    np.testing.assert_array_equal(st, [ap.NOT_FINITE, ap.NOT_FINITE, ap.OUTSIDE, ap.OK])
    np.testing.assert_array_equal(vol[:3], -1)
    assert np.isnan(out[:3]).all() and np.isfinite(out[3]).all()


# -------------------------------------------------------------------------
# Space charge
# -------------------------------------------------------------------------

def _smooth_entry(vol, rng, shape=(12, 7, 6), margin=-3.0):
    """A map over (part of) the volume with smooth, non-linear corrections, global frame.
    A negative margin leaves part of the volume off the grid."""
    r = np.array(vol.ranges_cm)
    origin = r[:, 0] - margin
    spacing = (r[:, 1] - r[:, 0] + 2 * margin) / (np.array(shape) - 1)
    axes = [origin[k] + spacing[k] * np.arange(shape[k]) for k in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing='ij')
    a = rng.uniform(0.5, 1.5, size=6)
    ef = np.zeros(shape + (3,)); ef[..., 0] = -vol.drift_direction * E0 * (1 + 0.05 * np.sin(X / 50 * a[0]))
    ef[..., 1] = 5 * np.cos(Y / 40 * a[1])
    corr = np.zeros(shape + (3,))
    corr[..., 0] = 3.0 * np.sin(X / 60 * a[2]) * np.cos(Z / 70)            # us
    corr[..., 1] = 0.8 * np.sin(Y / 50 * a[3] + X / 90)                    # cm
    corr[..., 2] = -0.6 * np.cos(Z / 45 * a[4] + Y / 80)                   # cm
    return dict(efield_map=ef.astype(np.float32), drift_correction_map=corr.astype(np.float32),
                origin_cm=origin, spacing_cm=spacing, drift_velocity_cm_us=V0 * a[5])


@pytest.fixture(scope='module')
def sce_setup(wire_setup, tmp_path_factory):
    _, cfg, params = wire_setup
    rng = np.random.default_rng(3)
    path = str(tmp_path_factory.mktemp('sce') / 'sce.h5')
    save_sce_data(path, [_smooth_entry(v, rng) for v in cfg.volumes])
    maps = stack_sce_maps(load_sce_maps_local(path, cfg.volumes), float(params.velocity_cm_us))
    return cfg, params._replace(sce_models=maps), maps


def test_interpolate_matches_jax(sce_setup):
    _, _, maps = sce_setup
    rng = np.random.default_rng(4)
    for k in range(len(np.asarray(maps.volumes.map_index))):
        o = np.asarray(maps.volumes.origin_cm[k], np.float64)
        s = np.asarray(maps.volumes.spacing_cm[k], np.float64)
        shape = np.array(maps.maps.shape[1:4])
        g = rng.uniform(-2.0, shape + 1.0, size=(400, 3))                  # on and off the grid
        pos = o + g * s
        mk = int(maps.volumes.map_index[k])
        want = np.asarray(interpolate_maps(jnp.asarray(pos, jnp.float32), maps.maps, mk,
                                           maps.volumes.origin_cm[k], maps.volumes.spacing_cm[k]))
        got = ap.interpolate(np.asarray(maps.maps), mk, pos, o, s)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_sce_matches_simulator_chain(sce_setup):
    """The simulator's own chain on the same points: loader (volume, local frame), the SCE
    closure of each volume's map, compute_volume_physics; x from t0 + drift time, y/z displaced."""
    cfg, params, maps = sce_setup
    rng = np.random.default_rng(5)
    xyz, t = _points(cfg, 300, rng)
    xyz = xyz.astype(np.float32)
    n = len(xyz)
    d = build_deposit_data(xyz, np.ones(n, np.float32), np.full(n, 3.0, np.float32), cfg,
                           t0_us=t.astype(np.float32))
    recomb = lambda de, dx, phi_d, e_mag, p: (de, de)
    geom = ap.geometry_from_simulator(cfg, params)
    out, vol, st = ap.apparent_position(xyz, t, geom)
    v = float(params.velocity_cm_us)
    checked = 0
    for k, idx in enumerate(d.original_indices):
        vsce = jax.tree.map(lambda a: a[k], maps.volumes)
        vi = compute_volume_physics(d.volumes[k], params, None, make_sce_fn(maps.maps, vsce, E0), recomb)
        m = len(idx)
        T = np.asarray(vi.drift_time_us)[:m]
        yz = np.asarray(vi.positions_yz_cm)[:m]
        t0 = np.asarray(d.volumes[k].t0_us)[:m]
        r = np.array(cfg.volumes[k].ranges_cm)
        dd = cfg.volumes[k].drift_direction
        x_anode = cfg.volumes[k].x_anode_cm
        want = np.stack([x_anode - dd * v * (t0 + T),
                         yz[:, 0] + 0.5 * (r[1, 0] + r[1, 1]),
                         yz[:, 1] + 0.5 * (r[2, 0] + r[2, 1])], axis=1) * 10.0
        np.testing.assert_array_equal(vol[idx], k)
        # float32 simulator vs float64 reference: |x_app| up to ~3 m, so ~0.1 mm
        np.testing.assert_allclose(out[idx], want, atol=0.15)
        checked += m
    assert checked == n
    assert (st == ap.OFF_MAP).any() and (st == ap.OK).any()       # both regimes exercised


def test_sce_constant_shift(wire_setup, tmp_path):
    """Constant corrections: x shifts by -dd * v_map * dt, y/z by (dy, dz), at any runtime velocity."""
    _, cfg, params = wire_setup
    entries = []
    for vol in cfg.volumes:
        e = _smooth_entry(vol, np.random.default_rng(6), margin=0.0)
        e['drift_correction_map'][..., 0] = 2.0
        e['drift_correction_map'][..., 1] = 0.3
        e['drift_correction_map'][..., 2] = -0.4
        e['drift_velocity_cm_us'] = 0.15
        entries.append(e)
    path = str(tmp_path / 'c.h5')
    save_sce_data(path, entries)
    for v in (0.16, 0.12):
        p = params._replace(velocity_cm_us=v)
        maps = stack_sce_maps(load_sce_maps_local(path, cfg.volumes), v)
        geom = ap.geometry_from_simulator(cfg, p._replace(sce_models=maps))
        xyz, t = _points(cfg, 200, np.random.default_rng(7), margin_cm=5.0)
        out, vol, st = ap.apparent_position(xyz, t, geom)
        dd = geom['drift_direction'][vol]
        np.testing.assert_allclose(out[:, 0], xyz[:, 0] - dd * 10 * (v * t + 0.15 * 2.0), atol=1e-6)
        np.testing.assert_allclose(out[:, 1], xyz[:, 1] + 3.0, atol=1e-5)
        np.testing.assert_allclose(out[:, 2], xyz[:, 2] - 4.0, atol=1e-5)


def test_negative_drift_time_is_clamped(wire_setup, tmp_path):
    _, cfg, params = wire_setup
    entries = []
    for vol in cfg.volumes:
        e = _smooth_entry(vol, np.random.default_rng(8), margin=0.0)
        e['drift_correction_map'][..., 0] = -50.0
        e['drift_velocity_cm_us'] = V0
        entries.append(e)
    path = str(tmp_path / 'neg.h5')
    save_sce_data(path, entries)
    maps = stack_sce_maps(load_sce_maps_local(path, cfg.volumes), V0)
    geom = ap.geometry_from_simulator(cfg, params._replace(sce_models=maps))
    vol0 = cfg.volumes[0]
    near = np.array([[vol0.x_anode_cm * 10 - vol0.drift_direction * 10.0, 0.0, 0.0]])   # 1 cm from anode
    out, _, st = ap.apparent_position(near, [0.0], geom)
    assert st[0] == ap.CLAMPED
    np.testing.assert_allclose(out[0, 0], vol0.x_anode_cm * 10, atol=1e-6)


# -------------------------------------------------------------------------
# /config/sce
# -------------------------------------------------------------------------

def _write(path, cfg, params, sce):
    from production.save import write_config3
    with h5py.File(path, 'w') as f:
        write_config3(f, 'hits', cfg, params, 'emb', 'test', ['/in/a.h5'], 1,
                      dict(sensor=1.0, hits=10.0, inter=1.0, sce=sce),
                      dict(group_size=5, gap_threshold_mm=3.0), 'yaml')


def test_config_roundtrip_sce(sce_setup, tmp_path):
    cfg, params, _ = sce_setup
    p = str(tmp_path / 'h.h5')
    _write(p, cfg, params, '/maps/sce.h5')
    with h5py.File(p, 'r') as f:
        assert f['config'].attrs['include_sce']
        assert list(f['config/sce'].attrs['channels']) == list(ap.SCE_CHANNELS)
        geom = ap.read_geometry(f['config'])
    xyz, t = _points(cfg, 300, np.random.default_rng(9), margin_cm=-2.0)
    a = ap.apparent_position(xyz, t, geom)
    b = ap.apparent_position(xyz, t, ap.geometry_from_simulator(cfg, params))
    np.testing.assert_allclose(a[0], b[0], atol=1e-3, equal_nan=True)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], b[2])


def test_config_without_sce(wire_setup, tmp_path):
    _, cfg, params = wire_setup
    p = str(tmp_path / 'h.h5')
    _write(p, cfg, params, None)
    with h5py.File(p, 'r') as f:
        assert 'sce' not in f['config'] and not f['config'].attrs['include_sce']
        geom = ap.read_geometry(f['config'])
    assert geom['sce'] is None
    xyz, t = _points(cfg, 50, np.random.default_rng(10))
    np.testing.assert_allclose(ap.apparent_position(xyz, t, geom)[0],
                               ap.apparent_position(xyz, t, _nominal_geom(cfg, params))[0], atol=1e-3)


def test_include_sce_without_maps_raises(wire_setup, sce_setup, tmp_path):
    _, cfg, params = wire_setup
    with pytest.raises(ValueError, match='carry no SCE maps'):
        _write(str(tmp_path / 'a.h5'), cfg, params, '/maps/sce.h5')
    cfg, sce_params, _ = sce_setup
    with pytest.raises(ValueError, match='carry SCE maps'):
        _write(str(tmp_path / 'b.h5'), cfg, sce_params, None)
    p = str(tmp_path / 'c.h5')                       # a file written before config/sce existed
    _write(p, cfg, params, None)
    with h5py.File(p, 'r+') as f:
        f['config'].attrs['include_sce'] = True
    with h5py.File(p, 'r') as f, pytest.raises(ValueError, match='no config/sce'):
        ap.read_geometry(f['config'])
