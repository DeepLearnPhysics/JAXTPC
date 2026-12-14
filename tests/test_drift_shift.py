"""
The drift shift: where the simulator's drift put each deposit's charge, minus
where the nominal drift would (VolumeIntermediates.drift_shift_cm, local frame;
DepositData.drift_shift and step_deposit/drift_shift, global axes, mm).

- without SCE it is exactly 0 (not merely small): differences of the corrected
  and uncorrected drift values
- a constant map moves the charge by (v_map * delta_t, dy, dz) in the local
  frame, at any runtime velocity
- a drift time the correction makes negative is clamped at 0: the charge is
  read out at the anode
- process_event turns it into global axes: x by -drift_direction * v_map *
  delta_t, both drift directions; a simulator without SCE gives exactly 0
"""

import os

import numpy as np
import jax
import pytest

from tools.config import create_sim_config, create_sim_params
from tools.efield_distortions import load_sce_maps_local, make_sce_fn, stack_sce_maps
from tools.loader import build_deposit_data
from tools.physics import compute_volume_physics
from tools.utils import save_sce_data

E0 = 500.0
V0 = 0.16
_HAS_KERNELS = all(os.path.exists(os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                               'tools', 'responses', f'{p}_plane_kernel.npz'))
                   for p in ('U', 'V', 'Y'))


@pytest.fixture(scope='module')
def wire_setup():
    """cubic_wireplane: two volumes, drift directions -1 and +1."""
    from tools.geometry import generate_detector
    det = generate_detector('config/cubic_wireplane_config.yaml')
    cfg = create_sim_config(det, total_pad=512, response_chunk_size=256)
    return det, cfg, create_sim_params(det)


def _constant_entry(vol, dt_us, dy_cm, dz_cm, v_map, shape=(9, 5, 5)):
    """Uniform nominal field, constant corrections over the whole volume (global frame)."""
    r = np.array(vol.ranges_cm)
    spacing = (r[:, 1] - r[:, 0]) / (np.array(shape) - 1)
    ef = np.zeros(shape + (3,), np.float32); ef[..., 0] = -vol.drift_direction * E0
    corr = np.zeros(shape + (3,), np.float32)
    corr[..., 0], corr[..., 1], corr[..., 2] = dt_us, dy_cm, dz_cm
    return dict(efield_map=ef, drift_correction_map=corr, origin_cm=r[:, 0],
                spacing_cm=spacing, drift_velocity_cm_us=v_map)


def _deposits(cfg, n, rng, margin_cm=2.0):
    pts = []
    for vol in cfg.volumes:
        r = np.array(vol.ranges_cm)
        pts.append(rng.uniform(r[:, 0] + margin_cm, r[:, 1] - margin_cm, size=(n, 3)))
    xyz = (np.concatenate(pts) * 10.0).astype(np.float32)
    t = rng.uniform(-400.0, 1500.0, size=len(xyz)).astype(np.float32)
    return build_deposit_data(xyz, np.ones(len(xyz), np.float32), np.full(len(xyz), 3.0, np.float32),
                              cfg, t0_us=t)


def _recomb(de, dx, phi_d, e_mag, p):
    return de, de


def _volume_shift(d, k, params, sce_fn):
    vi = compute_volume_physics(d.volumes[k], params, None, sce_fn, _recomb)
    m = int(d.volumes[k].n_actual)
    return np.asarray(vi.drift_shift_cm)[:m], np.asarray(d.volumes[k].positions_mm)[:m] / 10.0


def test_no_sce_shift_is_exactly_zero(wire_setup):
    _, cfg, params = wire_setup
    d = _deposits(cfg, 200, np.random.default_rng(0))
    for k in range(cfg.n_volumes):
        s, _ = _volume_shift(d, k, params, make_sce_fn(None, None, E0))
        assert len(s) == 200
        assert not np.any(s)


@pytest.mark.parametrize('v', [0.16, 0.12])
def test_constant_map_shift(wire_setup, tmp_path, v):
    """Local frame: (v_map * dt, dy, dz) whatever the runtime velocity v (delta t scales as v_map / v)."""
    _, cfg, params = wire_setup
    path = str(tmp_path / 'c.h5')
    save_sce_data(path, [_constant_entry(vol, 2.0, 0.3, -0.4, 0.15) for vol in cfg.volumes])
    maps = stack_sce_maps(load_sce_maps_local(path, cfg.volumes), v)
    p = params._replace(velocity_cm_us=v, sce_models=maps)
    d = _deposits(cfg, 100, np.random.default_rng(1))
    for k in range(cfg.n_volumes):
        fn = make_sce_fn(maps.maps, jax.tree.map(lambda a: a[k], maps.volumes), E0)
        s, _ = _volume_shift(d, k, p, fn)
        # float32 differences of values up to ~1400 us / 216 cm: 1 um
        np.testing.assert_allclose(s, np.tile([0.15 * 2.0, 0.3, -0.4], (len(s), 1)), atol=1e-4)


def test_negative_drift_time_is_clamped(wire_setup, tmp_path):
    """delta t = -50 us on a deposit 1 cm from the anode: drift time 0, read out at the anode."""
    _, cfg, params = wire_setup
    path = str(tmp_path / 'neg.h5')
    save_sce_data(path, [_constant_entry(vol, -50.0, 0.0, 0.0, V0) for vol in cfg.volumes])
    maps = stack_sce_maps(load_sce_maps_local(path, cfg.volumes), V0)
    vol0 = cfg.volumes[0]
    x = np.array([[(vol0.x_anode_cm - vol0.drift_direction * 1.0) * 10.0, 0.0, 0.0]], np.float32)
    d = build_deposit_data(x, np.ones(1, np.float32), np.full(1, 3.0, np.float32), cfg)
    fn = make_sce_fn(maps.maps, jax.tree.map(lambda a: a[0], maps.volumes), E0)
    s, local = _volume_shift(d, 0, params._replace(sce_models=maps), fn)
    np.testing.assert_allclose(s[0, 0], -1.0, atol=1e-5)          # local x: 1 cm -> 0 (the anode)


@pytest.mark.requires_kernels
@pytest.mark.requires_config
@pytest.mark.skipif(not _HAS_KERNELS, reason='response kernels missing')
def test_process_event_shift_in_global_axes(tmp_path, compact_detector):
    """A constant (dt, dy, dz) map: DepositData.drift_shift is (-dd * v_map * dt, dy, dz) * 10 mm in
    each volume (drift directions -1 and +1); the same simulator without SCE gives exactly 0."""
    from tools.simulation import DetectorSimulator
    det = compact_detector()
    x = np.array([[-1000.0, 50.0, 10.0], [-300.0, -80.0, 0.0], [700.0, -50.0, 0.0],
                  [1500.0, 20.0, -40.0]], np.float32)

    def run(sim):
        dep = build_deposit_data(x, np.full(4, 2.0, np.float32), np.full(4, 3.0, np.float32), sim.config,
                                 theta=np.full(4, np.pi / 4, np.float32), phi=np.zeros(4, np.float32),
                                 track_ids=np.zeros(4, np.int32))
        _, _, out = sim.process_event(dep)
        return [np.asarray(out.drift_shift[v])[:int(out.volumes[v].n_actual)] for v in range(2)]

    plain = DetectorSimulator(det, total_pad=8, response_chunk_size=8, include_track_hits=False)
    for s in run(plain):
        assert s.dtype == np.float32 and s.shape == (2, 3) and not np.any(s)

    path = str(tmp_path / 'sce.h5')
    save_sce_data(path, [_constant_entry(SimpleVol(v), 2.0, 0.3, -0.4, V0) for v in det['volumes']])
    sim = DetectorSimulator(det, total_pad=8, response_chunk_size=8, include_track_hits=False,
                            include_electric_dist=True, electric_dist_path=path)
    for v, s in enumerate(run(sim)):
        dd = sim.config.volumes[v].drift_direction
        np.testing.assert_allclose(s, np.tile([-dd * V0 * 2.0 * 10, 3.0, -4.0], (2, 1)), atol=1e-3)


class SimpleVol:
    """The fields of a volume _constant_entry reads, from a detector-config volume."""

    def __init__(self, v):
        self.ranges_cm = v['geometry']['ranges']
        self.drift_direction = v['geometry']['drift_direction']
