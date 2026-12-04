"""
Space-charge (SCE) maps on multi-volume detectors.

Files under test: tools/efield_distortions.py (compute_drift_corrections,
check_delta_t_map, load_sce_maps_local, stack_sce_maps, interpolate_maps,
make_sce_fn), the SCE file forms of tools/utils.py, and the SCE wiring in
tools/simulation.py (distinct maps in SimParams.sce_models, a per-volume record
scanned with the volumes).

- each volume gets its own map through the volume scan/vmap (not volume 0's)
- a map grid that does not start at the anode is placed by its real edge, for
  drift_direction -1 and +1; a map that does not cover its volume warns
- the producer (compute_drift_corrections) follows the explicit drift_direction,
  also when the anode's sign does not match it (DUNE ND-LAr, FD1 layouts)
- drift_direction = +1 producer -> HDF5 -> loader -> simulator closure round trip
  against the analytic drift time of a linear longitudinal field
- the field compared with the track angles is in the frame of theta/phi
- check_delta_t_map refuses NaN, a velocity in the wrong unit and |delta t| too large
- shared maps are stored once (U distinct maps, not V copies): a `shared` group,
  `map_index` references, and identical content across volumes of either drift
  direction; sharing gives the same corrections as per-volume copies
- interpolate_maps (corner gather from the stacked maps) == interpolate_map_3d
- one compile per simulator: several events and a swapped same-shape map via
  SimParams.sce_models keep _cache_size() == 1 (scan and vmap); an SCE simulator
  refuses sce_models=None; jax.grad reaches the map values
All CPU, synthetic maps.
"""

import os
import warnings
from collections import namedtuple

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from tools.config import VolumeDeposits, create_sim_params
from tools.drift import apply_drift_corrections
from tools.efield_distortions import (
    check_delta_t_map, compute_drift_corrections, load_sce_maps_local,
    interpolate_map_3d, interpolate_maps, make_sce_fn, stack_sce_maps,
)
from tools.physics import compute_phi_drift, compute_volume_physics
from tools.simulation import scan_over, vmap_over
from tools.utils import save_sce_data

E0 = 500.0          # V/cm
V0 = 0.16           # cm/us

# Fields of VolumeGeometry the SCE loader reads.
Vol = namedtuple('Vol', 'drift_direction x_anode_cm ranges_cm yz_center_cm max_drift_cm')


def _vol(x_range, dd, y_range=(-10.0, 10.0), z_range=(-10.0, 10.0)):
    x0, x1 = x_range
    return Vol(dd, x1 if dd == 1 else x0, (tuple(x_range), tuple(y_range), tuple(z_range)),
               (0.5 * sum(y_range), 0.5 * sum(z_range)), x1 - x0)


def _grid(origin, spacing, shape):
    axes = [origin[k] + spacing[k] * np.arange(shape[k]) for k in range(3)]
    return np.meshgrid(*axes, indexing='ij')


def _entry(efield, corr, origin, spacing, v=V0):
    return dict(efield_map=efield.astype(np.float32), drift_correction_map=corr.astype(np.float32),
                origin_cm=np.asarray(origin, float), spacing_cm=np.asarray(spacing, float),
                drift_velocity_cm_us=v)


def _uniform_entry(vol, e_mag=E0, dt_us=0.0, dy_cm=0.0, shape=(9, 5, 5), margin=0.0):
    """Uniform field of magnitude e_mag pointing away from the anode, constant corrections."""
    (x0, x1), (y0, y1), (z0, z1) = vol.ranges_cm
    origin = np.array([x0 - margin, y0 - margin, z0 - margin])
    spacing = np.array([(x1 - x0 + 2 * margin) / (shape[0] - 1), (y1 - y0 + 2 * margin) / (shape[1] - 1),
                        (z1 - z0 + 2 * margin) / (shape[2] - 1)])
    ef = np.zeros(shape + (3,)); ef[..., 0] = -vol.drift_direction * e_mag
    corr = np.zeros(shape + (3,)); corr[..., 0] = dt_us; corr[..., 1] = dy_cm
    return _entry(ef, corr, origin, spacing)


def _local_maps(tmp_path, vols, entries, name='sce.h5'):
    path = str(tmp_path / name)
    save_sce_data(path, entries)
    return load_sce_maps_local(path, vols)


def _sce_fn(maps, v):
    """Volume v's SCE closure, as the simulator's scan builds it."""
    return make_sce_fn(maps.maps, jax.tree.map(lambda a: a[v], maps.volumes), E0)


# =========================================================================
# Grid placement: map origin from its own edge, both drift directions
# =========================================================================

class TestGridPlacement:
    """Corrections linear in global position are recovered exactly by trilinear interpolation, so a
    wrong local origin, a missing x flip or a wrong yz centring shows up as a value mismatch."""

    @staticmethod
    def _linear_entry(vol, x_lo, x_hi):
        (y0, y1), (z0, z1) = vol.ranges_cm[1:]
        shape = (13, 6, 5)
        origin = np.array([x_lo, y0 - 1.0, z0 - 1.0])
        spacing = np.array([(x_hi - x_lo) / (shape[0] - 1), (y1 - y0 + 2) / (shape[1] - 1),
                            (z1 - z0 + 2) / (shape[2] - 1)])
        X, Y, Z = _grid(origin, spacing, shape)
        corr = np.stack([0.5 + 0.0 * X, 0.01 * (X + 100.0), 0.002 * Y + 0.003 * Z], axis=-1)
        ef = np.stack([-vol.drift_direction * E0 * (1 + 1e-3 * X), 2.0 * Y, 0.0 * Z], axis=-1)
        return _entry(ef, corr, origin, spacing)

    @pytest.mark.parametrize('dd, x_range, x_grid', [
        (-1, (20.0, 50.0), (17.0, 53.0)),       # anode at +20 (positive), grid 3 cm past it
        (+1, (-50.0, -20.0), (-54.0, -18.0)),   # anode at -20 (negative), grid 2 cm past it
        (+1, (0.0, 30.0), (-2.0, 31.0)),
    ])
    def test_offset_grid_both_directions(self, tmp_path, dd, x_range, x_grid):
        vol = _vol(x_range, dd, y_range=(0.0, 20.0), z_range=(-30.0, -10.0))
        m = _local_maps(tmp_path, [vol], [self._linear_entry(vol, *x_grid)])[0]
        sce = _sce_fn(stack_sce_maps([m], V0), 0)
        rng = np.random.default_rng(0)
        n = 64
        local = np.stack([rng.uniform(0, vol.max_drift_cm, n),
                          rng.uniform(-10, 10, n), rng.uniform(-10, 10, n)], axis=1).astype(np.float32)
        out = sce(jnp.asarray(local), V0)
        xg = vol.x_anode_cm - dd * local[:, 0]                         # inverse of the loader transform
        yg, zg = local[:, 1] + vol.yz_center_cm[0], local[:, 2] + vol.yz_center_cm[1]
        np.testing.assert_allclose(np.asarray(out.drift_yz_corr_cm[:, 0]), 0.01 * (xg + 100.0), atol=2e-4)
        np.testing.assert_allclose(np.asarray(out.drift_yz_corr_cm[:, 1]), 0.002 * yg + 0.003 * zg, atol=2e-4)
        np.testing.assert_allclose(np.asarray(out.drift_time_corr_us), 0.5, atol=1e-5)
        # E-field: global components (only the grid is re-indexed)
        np.testing.assert_allclose(np.asarray(out.efield_correction[:, 0]) * E0,
                                   -dd * E0 * (1 + 1e-3 * xg), rtol=1e-4)
        np.testing.assert_allclose(np.asarray(out.efield_correction[:, 1]) * E0, 2.0 * yg, atol=2e-3)

    def test_map_not_covering_volume_warns(self, tmp_path):
        vol = _vol((-50.0, -20.0), -1)
        with pytest.warns(UserWarning, match='does not cover'):
            _local_maps(tmp_path, [vol], [self._linear_entry(vol, -47.0, -20.0)])  # starts 3 cm off the anode

    def test_covering_map_does_not_warn(self, tmp_path):
        vol = _vol((-50.0, -20.0), -1)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _local_maps(tmp_path, [vol], [self._linear_entry(vol, -51.0, -19.0)])

    def test_volume_count_mismatch_raises(self, tmp_path):
        vols = [_vol((-30.0, 0.0), -1), _vol((0.0, 30.0), 1)]
        with pytest.raises(ValueError, match='one map per volume'):
            _local_maps(tmp_path, vols, [_uniform_entry(vols[0])])


# =========================================================================
# Producer: explicit drift direction
# =========================================================================

class TestProducerDriftDirection:

    @pytest.mark.parametrize('x_range, dd', [((10.0, 40.0), -1), ((-40.0, -10.0), 1)])
    def test_uniform_field_zero_corrections(self, x_range, dd):
        """Anode sign opposite to the old inference: a uniform field must give ~zero corrections."""
        vol = _vol(x_range, dd)
        shape = (16, 5, 5)
        origin = np.array([x_range[0], -10.0, -10.0])
        spacing = np.array([(x_range[1] - x_range[0]) / (shape[0] - 1), 5.0, 5.0])
        ef = np.zeros(shape + (3,)); ef[..., 0] = -dd * E0
        for d in (dd, None):                                        # explicit, and inferred from the grid
            corr = compute_drift_corrections(ef, origin, spacing, anode_x_cm=vol.x_anode_cm,
                                             nominal_field_Vcm=E0, drift_velocity_cm_us=V0,
                                             dt_us=0.2, drift_direction=d)
            np.testing.assert_allclose(corr, 0.0, atol=0.02)

    def test_grid_points_behind_anode_get_zero(self):
        shape = (12, 3, 3)
        origin = np.array([-42.0, -10.0, -10.0]); spacing = np.array([3.0, 10.0, 10.0])  # x to -9 > anode -10
        ef = np.zeros(shape + (3,)); ef[..., 0] = -E0
        corr = compute_drift_corrections(ef, origin, spacing, anode_x_cm=-10.0, nominal_field_Vcm=E0,
                                         drift_velocity_cm_us=V0, dt_us=0.2, drift_direction=1)
        np.testing.assert_array_equal(corr[-1], 0.0)

    def test_bad_drift_direction_raises(self):
        ef = np.zeros((3, 3, 3, 3)); ef[..., 0] = E0
        with pytest.raises(ValueError, match='drift_direction'):
            compute_drift_corrections(ef, np.zeros(3), np.ones(3), anode_x_cm=0.0, nominal_field_Vcm=E0,
                                      drift_velocity_cm_us=V0, drift_direction=0)


# =========================================================================
# drift_direction = +1 round trip: producer -> file -> loader -> simulator closure
# =========================================================================

class TestRoundTripPlusDirection:
    """Linear longitudinal field |E|(s) = E0 (1 + eps s / L), s = distance from the anode. With constant
    mobility the drift time is t(s) = L / (v0 eps) ln(1 + eps s / L), so delta t = t(s) - s / v0."""

    EPS, L = 0.1, 30.0

    def _t(self, s):
        return self.L / (V0 * self.EPS) * np.log1p(self.EPS * s / self.L)

    @pytest.fixture
    def loaded(self, tmp_path_factory):
        vol = _vol((-40.0, -10.0), 1)                         # anode at x = -10: negative, drift toward +x
        shape = (35, 4, 4)
        origin = np.array([-42.0, -12.0, -12.0]); spacing = np.array([1.0, 8.0, 8.0])   # x in [-42, -8]
        X, _, _ = _grid(origin, spacing, shape)
        s = vol.x_anode_cm - X
        ef = np.zeros(shape + (3,)); ef[..., 0] = -E0 * (1 + self.EPS * s / self.L)
        corr = compute_drift_corrections(ef, origin, spacing, anode_x_cm=vol.x_anode_cm, nominal_field_Vcm=E0,
                                         drift_velocity_cm_us=V0, dt_us=0.05, drift_direction=1)
        m = _local_maps(tmp_path_factory.mktemp('sce'), [vol], [_entry(ef, corr, origin, spacing)])
        return vol, corr, stack_sce_maps(m, V0)

    def test_producer_matches_analytic(self, loaded):
        vol, corr, _ = loaded
        x = -42.0 + np.arange(corr.shape[0])
        s = vol.x_anode_cm - x
        ok = s >= 0
        np.testing.assert_allclose(corr[ok, 1, 1, 0], self._t(s[ok]) - s[ok] / V0, atol=0.03)
        np.testing.assert_allclose(corr[..., 1:], 0.0, atol=1e-5)

    def test_consumer_drift_time(self, loaded):
        """Off-grid query points: the drift time the simulator uses equals the analytic t(s)."""
        _, _, maps = loaded
        sce = _sce_fn(maps, 0)
        s = np.array([2.5, 10.5, 25.5, 29.5])
        pos = jnp.asarray(np.stack([s, np.zeros(4), np.zeros(4)], axis=1), dtype=jnp.float32)
        for v in (V0, 1.25 * V0):
            out = sce(pos, v)
            _, t, _ = apply_drift_corrections(pos[:, 0] / v, pos[:, 1:], out.drift_time_corr_us,
                                              out.drift_yz_corr_cm, v)
            # runtime velocity v is a global mobility scale: t_v = t(s) v0 / v
            np.testing.assert_allclose(np.asarray(t), self._t(s) * V0 / v, atol=0.04)

    def test_consumer_field(self, loaded):
        _, _, maps = loaded
        out = _sce_fn(maps, 0)(jnp.array([[15.0, 0.0, 0.0]]), V0)
        np.testing.assert_allclose(float(out.efield_correction[0, 0]), -(1 + self.EPS * 0.5), rtol=1e-5)


# =========================================================================
# Different maps per volume through the volume scan
# =========================================================================

def _deposits(positions_cm, theta=0.0, phi=0.0):
    n = len(positions_cm)
    return VolumeDeposits(
        positions_mm=jnp.asarray(np.asarray(positions_cm) * 10.0, dtype=jnp.float32),
        de=jnp.ones(n), dx=jnp.full(n, 3.0), theta=jnp.full(n, theta), phi=jnp.full(n, phi),
        track_ids=jnp.zeros(n, dtype=jnp.int32), group_ids=jnp.zeros(n, dtype=jnp.int32),
        t0_us=jnp.zeros(n), interaction_ids=jnp.zeros(n, dtype=jnp.int16),
        root_track_ids=jnp.zeros(n, dtype=jnp.int32), pdg=jnp.zeros(n, dtype=jnp.int32),
        charge=jnp.zeros(n), photons=jnp.zeros(n), qs_fractions=jnp.zeros(n), n_actual=n)


class TestPerVolumeScan:

    @pytest.fixture
    def setup(self, tmp_path, minimal_detector_config):
        vols = [_vol((-20.0, 0.0), -1, (-20.0, 20.0), (-20.0, 20.0)),
                _vol((0.0, 20.0), 1, (-20.0, 20.0), (-20.0, 20.0))]
        entries = [_uniform_entry(vols[0], dt_us=1.0, dy_cm=0.1),
                   _uniform_entry(vols[1], e_mag=2 * E0, dt_us=3.0, dy_cm=-0.2, shape=(6, 7, 3), margin=1.0)]
        maps = stack_sce_maps(_local_maps(tmp_path, vols, entries), V0)
        params = create_sim_params(minimal_detector_config)
        local = np.array([[5.0, 1.0, 2.0], [12.0, -3.0, 4.0]])
        deps = jax.tree.map(lambda *xs: jnp.stack(xs), _deposits(local), _deposits(local))
        recomb = lambda de, dx, phi_d, e_mag, p: (e_mag, de)          # charge := local |E|
        return maps, params, local, deps, recomb

    @pytest.mark.parametrize('iterate', [scan_over, vmap_over])
    def test_each_volume_uses_its_map(self, setup, iterate):
        maps, params, local, deps, recomb = setup
        v = float(params.velocity_cm_us)

        def body(d, sce):
            vi = compute_volume_physics(d, params, None, make_sce_fn(maps.maps, sce, E0), recomb)
            return vi.drift_time_us, vi.positions_yz_cm, vi.charges
        t, yz, e_mag = iterate(body, (deps, maps.volumes))
        for vol, (dt, dy, e) in enumerate([(1.0, 0.1, E0), (3.0, -0.2, 2 * E0)]):
            np.testing.assert_allclose(np.asarray(t[vol]), local[:, 0] / v + dt * V0 / v, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(yz[vol][:, 0]), local[:, 1] + dy, atol=1e-5)
            np.testing.assert_allclose(np.asarray(e_mag[vol]), e, rtol=1e-5)

    def test_no_maps_is_nominal(self, setup):
        _, params, local, deps, recomb = setup
        v = float(params.velocity_cm_us)

        def body(d, sce):
            vi = compute_volume_physics(d, params, None, make_sce_fn(None, sce, E0), recomb)
            return vi.drift_time_us, vi.charges
        for iterate in (scan_over, vmap_over):
            t, e_mag = iterate(body, (deps, None))
            np.testing.assert_allclose(np.asarray(t), np.broadcast_to(local[:, 0] / v, (2, 2)), rtol=1e-6)
            np.testing.assert_allclose(np.asarray(e_mag), float(params.recomb_params.field_strength_Vcm),
                                       rtol=1e-6)


# =========================================================================
# Field vs track angles: same frame
# =========================================================================

@pytest.mark.parametrize('dd', [-1, 1])
def test_phi_drift_uses_frame_of_track_angles(tmp_path, dd):
    """Tilted uniform field E = E0 (-cos a, sin a, 0) (global), track along (cos b, sin b, 0) (global
    theta = pi/2, phi = b): the angle between them is pi - (a + b) whatever the drift direction.
    Reversing only the field's x component (local frame) would give |a - b| for drift_direction +1."""
    a, b = np.deg2rad(30.0), np.deg2rad(20.0)
    vol = _vol((0.0, 30.0) if dd == 1 else (-30.0, 0.0), dd)
    shape = (5, 3, 3)
    ef = np.zeros(shape + (3,)); ef[..., 0] = -E0 * np.cos(a); ef[..., 1] = E0 * np.sin(a)
    (x0, x1), (y0, y1), (z0, z1) = vol.ranges_cm
    e = _entry(ef, np.zeros(shape + (3,)), [x0, y0, z0], [(x1 - x0) / 4, (y1 - y0) / 2, (z1 - z0) / 2])
    sce = _sce_fn(stack_sce_maps(_local_maps(tmp_path, [vol], [e]), V0), 0)
    out = sce(jnp.array([[10.0, 0.0, 0.0]]), V0)
    phi_drift, e_mag = compute_phi_drift(out.efield_correction, jnp.array([np.pi / 2]), jnp.array([b]), E0)
    assert float(phi_drift[0]) == pytest.approx(np.arccos(abs(np.cos(a + b))), abs=1e-5)
    assert float(e_mag[0]) == pytest.approx(E0, rel=1e-5)


# =========================================================================
# check_delta_t_map
# =========================================================================

class TestCheckDeltaTMap:

    SP = np.array([2.0, 5.0, 5.0])

    def _corr(self, dt):
        c = np.zeros((20, 3, 3, 3)); c[..., 0] = dt
        return c

    def test_small_delta_t_with_offset_grid_accepted(self):
        c = self._corr(0.0); c[..., 0] = -0.05 * np.arange(20)[:, None, None]
        check_delta_t_map(c, self.SP, V0, x0_cm=-2.0)
        check_delta_t_map(c, self.SP, None, x0_cm=-2.0)

    def test_nan_rejected(self):
        c = self._corr(0.1); c[3, 1, 1, 2] = np.nan
        with pytest.raises(ValueError, match='non-finite'):
            check_delta_t_map(c, self.SP, V0)

    @pytest.mark.parametrize('v', [1.6, 0.0, -0.16, np.nan, 16.0])
    def test_implausible_velocity_rejected(self, v):
        with pytest.raises(ValueError, match='drift_velocity_cm_us'):
            check_delta_t_map(self._corr(0.0), self.SP, v)

    def test_large_constant_delta_t_rejected(self):
        """No slope, but |delta t| far above any space-charge shift (e.g. a time in ns)."""
        with pytest.raises(ValueError, match='more than half'):
            check_delta_t_map(self._corr(1e4), self.SP, V0)

    def test_absolute_time_on_offset_grid_rejected(self):
        x = 50.0 + 2.0 * np.arange(20)
        c = self._corr(0.0); c[..., 0] = (x / V0)[:, None, None]
        with pytest.raises(ValueError, match='absolute drift time'):
            check_delta_t_map(c, self.SP, V0, x0_cm=50.0)


# =========================================================================
# Full simulator: per-volume maps reach the volumes (light path, CPU)
# =========================================================================

_ROOT = os.path.dirname(os.path.dirname(__file__))
_HAS_KERNELS = all(os.path.exists(os.path.join(_ROOT, 'tools', 'responses', f'{p}_plane_kernel.npz'))
                   for p in ('U', 'V', 'Y'))


@pytest.mark.requires_kernels
@pytest.mark.requires_config
@pytest.mark.skipif(not _HAS_KERNELS, reason='response kernels missing')
def test_simulator_uses_per_volume_maps(tmp_path, compact_detector):
    """Volume 1's map field changes volume 1's charge only, and the charge equals that of a simulator
    whose maps all carry volume 1's field: the scan hands each volume its own map (scan and vmap)."""
    from tools.loader import build_deposit_data
    from tools.simulation import DetectorSimulator

    det = compact_detector()

    def sim_with(fields, mode='scan'):
        vols = []
        for v, e in zip(det['volumes'], fields):
            g = v['geometry']
            vols.append(_uniform_entry(_vol(g['ranges'][0], g['drift_direction'], g['ranges'][1],
                                            g['ranges'][2]), e_mag=e))
        p = str(tmp_path / f'sce_{fields[0]:g}_{fields[1]:g}.h5')
        save_sce_data(p, vols)
        return DetectorSimulator(det, total_pad=8, response_chunk_size=8, include_track_hits=False,
                                 include_electric_dist=True, electric_dist_path=p, iterate_mode=mode)

    def charges(sim):
        d = build_deposit_data(np.array([[-1000.0, 50.0, 0.0], [1000.0, -50.0, 0.0]], np.float32),
                               np.array([2.0, 2.0], np.float32), np.array([3.0, 3.0], np.float32), sim.config,
                               theta=np.full(2, np.pi / 4, np.float32), phi=np.zeros(2, np.float32),
                               track_ids=np.zeros(2, np.int32))
        out = sim.process_event_light(d)
        return [float(out.volumes[v].charge[0]) for v in range(2)]

    q_same = charges(sim_with((E0, E0)))
    q_diff = charges(sim_with((E0, 0.5 * E0)))
    q_low = charges(sim_with((0.5 * E0, 0.5 * E0)))
    q_vmap = charges(sim_with((E0, 0.5 * E0), mode='vmap'))
    assert q_diff[0] == pytest.approx(q_same[0], rel=1e-6)
    assert q_diff[1] == pytest.approx(q_low[1], rel=1e-6)
    assert q_diff[1] < 0.99 * q_same[1]                      # weaker field: more recombination
    assert q_vmap == pytest.approx(q_diff, rel=1e-6)


# =========================================================================
# Distinct maps stored once
# =========================================================================

def _mirror_vols(n_pairs=3):
    """n_pairs cathode-sharing pairs: (dd=-1, dd=+1) volumes, 20 cm drift each, along x."""
    vols = []
    for k in range(n_pairs):
        c = 60.0 * k
        vols += [_vol((c - 20.0, c), -1), _vol((c, c + 20.0), 1)]
    return vols


def _local_shared_entry(shape=(11, 5, 5)):
    """A non-uniform map in the volume-local frame (x_local from the anode, y/z centred)."""
    origin = np.array([-1.0, -11.0, -11.0])
    spacing = np.array([22.0 / (shape[0] - 1), 22.0 / (shape[1] - 1), 22.0 / (shape[2] - 1)])
    X, Y, Z = _grid(origin, spacing, shape)
    ef = np.stack([E0 * (1 + 0.002 * X), 3.0 * Y, -2.0 * Z], axis=-1)
    corr = np.stack([-0.01 * X, 0.004 * Y, 0.001 * X * Z], axis=-1)
    return _entry(ef, corr, origin, spacing)


def _global_from_local(entry, vol):
    """The global-frame map of ``entry`` (local frame) placed in ``vol``."""
    ef, corr = np.array(entry['efield_map']), np.array(entry['drift_correction_map'])
    o, sp = entry['origin_cm'], entry['spacing_cm']
    dd, nx = vol.drift_direction, ef.shape[0]
    ef = ef.copy(); ef[..., 0] *= -dd                          # x component along global x
    x_first = vol.x_anode_cm - dd * o[0]                       # global x of local index 0
    if dd == 1:                                                # global grid runs the other way
        ef, corr = ef[::-1].copy(), corr[::-1].copy()
        x0 = x_first - (nx - 1) * sp[0]
    else:
        x0 = x_first
    return _entry(ef, corr, [x0, o[1] + vol.yz_center_cm[0], o[2] + vol.yz_center_cm[1]], sp)


class TestSharedStorage:

    def _query(self, maps, vols):
        rng = np.random.default_rng(1)
        pos = jnp.asarray(np.stack([rng.uniform(0, 20, 32), rng.uniform(-10, 10, 32),
                                    rng.uniform(-10, 10, 32)], axis=1), dtype=jnp.float32)
        return [_sce_fn(maps, v)(pos, V0) for v in range(len(vols))]

    def test_shared_group_one_copy(self, tmp_path):
        vols = _mirror_vols()
        path = str(tmp_path / 'shared.h5')
        save_sce_data(path, shared=_local_shared_entry())
        maps = stack_sce_maps(load_sce_maps_local(path, vols), V0)
        assert maps.maps.shape[0] == 1 and maps.volumes.map_index.shape == (len(vols),)
        np.testing.assert_array_equal(np.asarray(maps.volumes.map_index), 0)

    def test_map_index_one_copy(self, tmp_path):
        vols = _mirror_vols()
        entries = [_global_from_local(_local_shared_entry(), vols[0])] + [{'map_index': 0}] * (len(vols) - 1)
        maps = stack_sce_maps(_local_maps(tmp_path, vols, entries), V0)
        assert maps.maps.shape[0] == 1

    def test_identical_content_deduplicated_across_drift_directions(self, tmp_path):
        """The same physical map written per volume (V copies in the file) is kept once on the device,
        also for volumes of opposite drift direction."""
        vols = _mirror_vols()
        loc = _local_shared_entry()
        maps = stack_sce_maps(_local_maps(tmp_path, vols, [_global_from_local(loc, v) for v in vols]), V0)
        assert maps.maps.shape[0] == 1
        np.testing.assert_array_equal(np.asarray(maps.volumes.x_sign), [1, -1] * 3)

    def test_same_arrays_different_extents_share(self, tmp_path):
        """Identical arrays on volumes of different size (e.g. DUNE FD1, or ND-LAr ranges that differ in the
        last float bits) are stored once; each volume keeps its own grid placement."""
        vols = [_vol((-30.0, 0.0), -1), _vol((0.0, 29.7), 1)]
        maps = stack_sce_maps(_local_maps(tmp_path, vols, [_uniform_entry(v, dt_us=0.2) for v in vols]), V0)
        assert maps.maps.shape[0] == 1
        sp = np.asarray(maps.volumes.spacing_cm)
        assert sp[0, 0] == pytest.approx(30.0 / 8) and sp[1, 0] == pytest.approx(29.7 / 8)

    def test_distinct_content_kept(self, tmp_path):
        vols = _mirror_vols(1)
        a, b = _local_shared_entry(), _local_shared_entry()
        b['drift_correction_map'] = b['drift_correction_map'] * 2.0
        maps = stack_sce_maps(_local_maps(tmp_path, vols, [_global_from_local(a, vols[0]),
                                                             _global_from_local(b, vols[1])]), V0)
        assert maps.maps.shape[0] == 2
        np.testing.assert_array_equal(np.asarray(maps.volumes.map_index), [0, 1])

    def test_shared_equals_per_volume_copies(self, tmp_path):
        """Every storage form gives each volume the same corrections, and the field in global components."""
        vols = _mirror_vols(1)
        loc = _local_shared_entry()
        p_sh = str(tmp_path / 'sh.h5'); save_sce_data(p_sh, shared=loc)
        p_ix = str(tmp_path / 'ix.h5'); save_sce_data(p_ix, [_global_from_local(loc, vols[0]), {'map_index': 0}])
        p_pv = str(tmp_path / 'pv.h5'); save_sce_data(p_pv, [_global_from_local(loc, v) for v in vols])
        outs = [self._query(stack_sce_maps(load_sce_maps_local(p, vols), V0), vols) for p in (p_sh, p_ix, p_pv)]
        for other in outs[1:]:
            for a, b in zip(outs[0], other):
                for fa, fb in zip(a, b):
                    np.testing.assert_allclose(np.asarray(fa), np.asarray(fb), rtol=1e-6, atol=1e-6)
        # same local field, opposite global x for the two drift directions
        np.testing.assert_allclose(np.asarray(outs[0][0].efield_correction[:, 0]),
                                   -np.asarray(outs[0][1].efield_correction[:, 0]), rtol=1e-6)

    def test_bad_map_index_raises(self, tmp_path):
        vols = _mirror_vols(1)
        with pytest.raises(ValueError, match='map_index'):
            save_sce_data(str(tmp_path / 'b.h5'), [{'map_index': 1}, {'map_index': 0}])


def test_interpolate_maps_matches_map_coordinates():
    rng = np.random.default_rng(2)
    maps = np.stack([rng.normal(size=(7, 4, 5, 6)), rng.normal(size=(7, 4, 5, 6))]).astype(np.float32)
    origin = jnp.array([1.0, -2.0, 0.5]); spacing = jnp.array([2.0, 1.5, 0.7])
    pos = jnp.asarray(rng.uniform(-5, 18, size=(200, 3)), dtype=jnp.float32)        # inside and outside
    for m in (0, 1):
        ref = interpolate_map_3d(pos, jnp.moveaxis(jnp.asarray(maps[m]), -1, 0), origin, spacing)
        got = interpolate_maps(pos, jnp.asarray(maps), jnp.float32(m), origin, spacing)
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5)


# =========================================================================
# One compile per simulator; maps swapped through SimParams
# =========================================================================

@pytest.mark.requires_kernels
@pytest.mark.requires_config
@pytest.mark.skipif(not _HAS_KERNELS, reason='response kernels missing')
@pytest.mark.parametrize('mode', ['scan', 'vmap'])
def test_sce_single_compile_and_swap(tmp_path, compact_detector, mode):
    from tools.loader import build_deposit_data
    from tools.simulation import DetectorSimulator

    det = compact_detector()
    vols = [_vol(v['geometry']['ranges'][0], v['geometry']['drift_direction'], v['geometry']['ranges'][1],
                 v['geometry']['ranges'][2]) for v in det['volumes']]

    def write(name, e_mags):
        p = str(tmp_path / name)
        save_sce_data(p, [_uniform_entry(v, e_mag=e, dt_us=0.5) for v, e in zip(vols, e_mags)])
        return p

    sim = DetectorSimulator(det, total_pad=8, response_chunk_size=8, include_track_hits=False,
                            include_electric_dist=True, electric_dist_path=write('a.h5', (E0, 0.8 * E0)),
                            iterate_mode=mode)
    params = sim.default_sim_params
    assert params.sce_models is not None and params.sce_models.maps.shape[0] == 2

    def event(k):
        x = np.array([[-1000.0 + 37 * k, 50.0, 0.0], [1000.0 - 41 * k, -50.0, 0.0]], np.float32)
        return build_deposit_data(x, np.full(2, 2.0, np.float32), np.full(2, 3.0, np.float32), sim.config,
                                  theta=np.full(2, np.pi / 4, np.float32), phi=np.zeros(2, np.float32),
                                  track_ids=np.zeros(2, np.int32))

    for k in range(3):
        _, _, out = sim.process_event(event(k), sim_params=params)
    assert sim._calculator_jit._cache_size() == 1
    q_a = float(out.volumes[1].charge[0])

    other = stack_sce_maps(load_sce_maps_local(write('b.h5', (E0, 0.5 * E0)), sim.config.volumes), V0)
    assert other.maps.shape == params.sce_models.maps.shape
    _, _, out_b = sim.process_event(event(2), sim_params=params._replace(sce_models=other))
    assert sim._calculator_jit._cache_size() == 1                  # swapped maps: no recompile
    assert float(out_b.volumes[1].charge[0]) < 0.99 * q_a          # and they are used

    with pytest.raises(ValueError, match='built with SCE maps'):
        sim.process_event(event(0), sim_params=params._replace(sce_models=None))
    assert sim._calculator_jit._cache_size() == 1


@pytest.mark.requires_kernels
@pytest.mark.requires_config
@pytest.mark.skipif(not _HAS_KERNELS, reason='response kernels missing')
def test_gradient_reaches_map_values(tmp_path, compact_detector):
    """jax.grad of the light-path charge w.r.t. SimParams.sce_models: finite, nonzero on the E-field
    channels of the maps (recombination depends on |E|); grad over the whole SimParams is allowed."""
    from tools.loader import build_deposit_data
    from tools.simulation import DetectorSimulator

    det = compact_detector()
    vols = [_vol(v['geometry']['ranges'][0], v['geometry']['drift_direction'], v['geometry']['ranges'][1],
                 v['geometry']['ranges'][2]) for v in det['volumes']]
    p = str(tmp_path / 'g.h5')
    save_sce_data(p, [_uniform_entry(v, e_mag=e) for v, e in zip(vols, (E0, 0.8 * E0))])
    sim = DetectorSimulator(det, total_pad=8, response_chunk_size=8, include_track_hits=False,
                            include_electric_dist=True, electric_dist_path=p)
    d = build_deposit_data(np.array([[-1000.0, 50.0, 0.0], [1000.0, -50.0, 0.0]], np.float32),
                           np.full(2, 2.0, np.float32), np.full(2, 3.0, np.float32), sim.config,
                           theta=np.full(2, np.pi / 4, np.float32), phi=np.zeros(2, np.float32),
                           track_ids=np.zeros(2, np.int32))
    params = sim.default_sim_params

    def charge(prm):
        out = sim.process_event_light(d, sim_params=prm)
        return sum(jnp.sum(v.charge) for v in out.volumes)

    g = jax.grad(lambda sm: charge(params._replace(sce_models=sm)))(params.sce_models)
    gm = np.asarray(g.maps)
    assert np.all(np.isfinite(gm))
    for u in range(gm.shape[0]):                       # each volume's map gets its own gradient
        assert np.abs(gm[u, ..., :3]).sum() > 0
    g_all = jax.grad(charge)(params)                   # whole SimParams (map_index is float)
    assert np.all(np.isfinite(np.asarray(g_all.sce_models.maps)))
    np.testing.assert_allclose(np.asarray(g_all.sce_models.maps), gm, rtol=1e-6)
