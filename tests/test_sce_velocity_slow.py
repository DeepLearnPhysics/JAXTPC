"""
SCE drift time through the full simulator: a map's delta t is rescaled to the runtime drift velocity.

Two simulators with SCE maps that differ only in channel 0 (delta t = DT_US everywhere vs 0, saved at
the configured velocity v_map) render one deposit. With drift time x / v + DT v_map / v (a uniform
mobility scale), the delta-t map must render the deposit exactly as the zero map renders the same deposit
moved DT * v_map further from the anode, at ANY runtime velocity v (same drift time, distance and
diffusion). Reading channel 0 as an absolute time, or dropping the runtime velocity, breaks this.
"""

import os
import numpy as np
import jax.numpy as jnp
import pytest

from tools.simulation import DetectorSimulator
from tools.loader import build_deposit_data
from tools.utils import save_sce_data

RESPONSE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools', 'responses')
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'cubic_wireplane_config.yaml')
has_kernels = all(os.path.exists(os.path.join(RESPONSE_PATH, f'{p}_plane_kernel.npz')) for p in ('U', 'V', 'Y'))
has_config = os.path.exists(CONFIG_PATH)

DT_US = 5.0


def _write_map(path, detector, dt_us, v_map):
    """Uniform nominal field (no distortion) and a constant delta t, one map per volume (global frame)."""
    E0 = float(detector['electric_field']['field_strength'])
    vols = []
    for v in detector['volumes']:
        (x0, x1), (y0, y1), (z0, z1) = v['geometry']['ranges']
        dd = v['geometry']['drift_direction']
        shape = (9, 5, 5)
        ef = np.zeros(shape + (3,), np.float32); ef[..., 0] = -dd * E0     # global frame: E points away from the anode
        corr = np.zeros(shape + (3,), np.float32); corr[..., 0] = dt_us
        sp = np.array([(x1 - x0) / (shape[0] - 1), (y1 - y0) / (shape[1] - 1), (z1 - z0) / (shape[2] - 1)])
        vols.append(dict(efield_map=ef, drift_correction_map=corr, origin_cm=np.array([x0, y0, z0]),
                         spacing_cm=sp, drift_velocity_cm_us=v_map))
    save_sce_data(path, vols)


def _peak_tick(sim, deposit, params):
    sig, _, _ = sim.process_event(deposit, sim_params=params)
    y = np.abs(np.asarray(sig[(0, 2)]))                                   # volume 0, Y plane: (wires, ticks)
    w = int(np.argmax(y.max(1)))
    t = y[w]; k = int(np.argmax(t)); lo, hi = max(k - 3, 0), k + 4
    return float(np.sum(np.arange(lo, hi) * t[lo:hi]) / np.sum(t[lo:hi]))


@pytest.mark.slow
@pytest.mark.requires_kernels
@pytest.mark.skipif(not (has_config and has_kernels), reason='config or kernels missing')
def test_sce_delta_t_follows_runtime_velocity(tmp_path):
    import yaml
    from tools.geometry import generate_detector, get_drift_velocity
    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f)
    detector = generate_detector(CONFIG_PATH)
    v_map = get_drift_velocity(raw)                       # cm/us (the YAML is mm/us)
    rate = float(raw['readout']['sampling_rate'])                        # MHz = ticks per us
    sims = {}
    for name, dt in (('dt', DT_US), ('zero', 0.0)):
        p = str(tmp_path / f'sce_{name}.h5')
        _write_map(p, raw, dt, v_map)
        sims[name] = DetectorSimulator(detector, response_path=RESPONSE_PATH, total_pad=25_000,
                                       response_chunk_size=25_000, include_electric_dist=True, electric_dist_path=p)
    s0 = sims['zero']

    def dep(x_cm):
        return build_deposit_data(np.array([[10 * x_cm, 0.0, 0.0]], np.float32), np.array([2.0], np.float32),
                                  np.array([0.3], np.float32), s0.config, theta=np.array([np.pi / 4], np.float32),
                                  phi=np.zeros(1, np.float32), track_ids=np.zeros(1, np.int32))
    x = -166.0                                                            # 50 cm from the volume-0 anode (x = -216)
    base = s0.default_sim_params                     # carries the zero map (SimParams.sce_models)
    dt_maps = sims['dt'].default_sim_params.sce_models
    for f in (1.0, 1.2):
        prm = base._replace(velocity_cm_us=jnp.float32(v_map * f))
        t_dt = _peak_tick(sims['dt'], dep(x), prm._replace(sce_models=dt_maps))
        t_moved = _peak_tick(s0, dep(x + DT_US * v_map), prm)
        t_here = _peak_tick(s0, dep(x), prm)
        assert t_dt == pytest.approx(t_moved, abs=0.05), (f, t_dt, t_moved)
        assert t_dt - t_here == pytest.approx(DT_US * rate / f, rel=0.1), (f, t_dt - t_here)
