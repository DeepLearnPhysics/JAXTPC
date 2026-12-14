"""
Tests for the production sensor file and config: write → read roundtrip.

Files under test: production/save.py, production/load.py
"""

from collections import namedtuple
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from production.save import (
    encode_hits, plane_pedestals, save_event_sensor, write_config3,
)
from production.load import load_event_sensor, build_viz_config
from production.entries import FORMAT_VERSION

Recomb = namedtuple('Recomb', ['alpha', 'beta', 'field_strength_Vcm'])


def _cfg(readout='wire'):
    """Two-volume SimConfig-like object for the writers."""
    def vol(x):
        return SimpleNamespace(num_wires=(50, 50, 40), n_planes=3, readout_type=readout,
                               ranges_cm=(x, (-20, 20), (-20, 20)), drift_direction=1,
                               pixel_shape=(40, 50))
    cfg = SimpleNamespace(
        volumes=(vol((-20, 0)), vol((0, 20))), n_volumes=2, num_time_steps=100,
        time_step_us=0.5, pre_window_us=0.0, post_window_us=0.0,
        electrons_per_adc=182.0, include_intrinsic_noise=False,
        include_coherent_noise=False, include_electronics=False,
        include_digitize=False,
        plane_names=(('U', 'V', 'Y'),) * 2 if readout == 'wire' else (('Pixel',),) * 2)
    params = SimpleNamespace(velocity_cm_us=0.16, lifetime_us=10000.0,
                             recomb_params=Recomb(0.93, 0.212, 500.0))
    return cfg, params


def _write(path, cfg, params, signals, dig=None):
    with h5py.File(path, 'w') as f:
        write_config3(f, 'sensor', cfg, params, 'emb', 'test', ['/in/a.h5'], 1,
                      dict(sensor=1.0, hits=10.0, inter=1.0, sce=None),
                      dict(group_size=5, gap_threshold_mm=3.0), 'yaml',
                      digitization_config=dig)
        save_event_sensor(f, 'entry_000000', signals, 0, cfg,
                          plane_pedestals(cfg, dig), 7, {'source_index': 0})


def _wire(w, t, v):
    return {'wire': np.array(w, np.int32), 'time': np.array(t, np.int32),
            'values': np.array(v, np.float32)}


def test_wire_roundtrip(tmp_path):
    cfg, params = _cfg()
    # unsorted, scattered cells: the writer sorts and delta-encodes them
    signals = {(v, p): _wire([35, 5, 25, 0], [10, 90, 50, 0], [20.0, 10.0, -7.5, 100.0])
               for v in range(2) for p in range(3)}
    p = str(tmp_path / 's.h5')
    _write(p, cfg, params, signals)
    dense, attrs, peds = load_event_sensor(p, 0)
    assert peds is None and attrs['event_id'] == 7
    for k, s in signals.items():
        expect = np.zeros((cfg.volumes[0].num_wires[k[1]], 100), np.float32)
        expect[s['wire'], s['time']] = s['values']
        np.testing.assert_array_equal(dense[k], expect)


def test_digitized_is_sparse_only_raw_adc(tmp_path):
    """Digitized wire: raw uint16 ADC (pedestal + signal), sparse only."""
    from tools.config import create_digitization_config
    cfg, params = _cfg()
    dig = create_digitization_config(pedestal_collection=400, pedestal_induction=2000)
    signals = {(v, p): _wire([10, 15], [20, 30], [42.0, -7.5])
               for v in range(2) for p in range(3)}
    p = str(tmp_path / 's.h5')
    _write(p, cfg, params, signals, dig)
    sp, _, peds = load_event_sensor(p, 0, as_sparse=True)
    assert peds[(0, 0)] == 2000 and peds[(0, 2)] == 400
    assert sp[(0, 0)]['values'].dtype == np.uint16
    sig = sp[(0, 0)]['values'].astype(np.int32) - peds[(0, 0)]
    np.testing.assert_allclose(np.sort(sig), [-7, 42], atol=1.0)
    with pytest.raises(ValueError, match="as_sparse=True"):
        load_event_sensor(p, 0)


def test_pixel_values_are_int32(tmp_path):
    cfg, params = _cfg('pixel')
    s = {'pixel_y': np.array([3, 1], np.int32), 'pixel_z': np.array([2, 9], np.int32),
         'time': np.array([5, 6], np.int32), 'values': np.array([20.4, -30.6], np.float32)}
    p = str(tmp_path / 's.h5')
    _write(p, cfg, params, {(0, 0): s, (1, 0): s})
    sp, _, _ = load_event_sensor(p, 0, as_sparse=True)
    assert sp[(0, 0)]['py'].tolist() == [1, 3] and sp[(0, 0)]['values'].tolist() == [-31, 20]
    with h5py.File(p, 'r') as f:
        assert f['entry_000000/volume_0/Pixel/values'].dtype == np.int32
        assert f['config'].attrs['pixel_shape'].tolist() == [[40, 50], [40, 50]]
        assert 'electrons_per_adc' not in f['config'].attrs


@pytest.mark.parametrize('readout', ['wire', 'pixel'])
def test_empty_plane_has_zero_length_datasets(tmp_path, readout):
    """A plane with no cell keeps the full layout, zero-length."""
    from tools.config import create_digitization_config
    cfg, params = _cfg(readout)
    e = np.zeros(0, np.int32)
    if readout == 'wire':
        dig = create_digitization_config(pedestal_collection=400, pedestal_induction=2000)
        signals = {(0, 0): _wire([], [], []), (0, 1): _wire([10], [20], [42.0])}
        names, plane, vdtype = ('wire', 'time'), 'U', np.uint16
    else:
        dig = None
        signals = {(0, 0): {'pixel_y': e, 'pixel_z': e, 'time': e,
                            'values': np.zeros(0, np.float32)}}
        names, plane, vdtype = ('py', 'pz', 'time'), 'Pixel', np.int32
    p = str(tmp_path / 's.h5')
    _write(p, cfg, params, signals, dig)
    with h5py.File(p, 'r') as f:
        g = f[f'entry_000000/volume_0/{plane}']
        for c in names:
            assert g[f'delta_{c}'].shape == (0,) and g[f'delta_{c}'].dtype == np.int16
            assert g.attrs[f'{c}_start'] == 0
        assert g['values'].shape == (0,) and g['values'].dtype == vdtype
        assert g.attrs['n_pixels'] == 0
        assert ('pedestal' in g.attrs) == (readout == 'wire')
    sp, _, _ = load_event_sensor(p, 0, as_sparse=True)
    assert len(sp[(0, 0)]['values']) == 0


def test_config_and_viz_config(tmp_path):
    cfg, params = _cfg()
    p = str(tmp_path / 's.h5')
    _write(p, cfg, params, {})
    with h5py.File(p, 'r') as f:
        c = f['config']
        assert c.attrs['format_version'] == FORMAT_VERSION == 4 and c.attrs['role'] == 'sensor'
        assert [s.decode() for s in c['source_files'][()]] == ['/in/a.h5']
        np.testing.assert_array_equal(c['volume_ranges'][1],
                                      [[0, 200], [-200, 200], [-200, 200]])
    viz = build_viz_config(p)
    assert viz.num_time_steps == 100 and viz.time_step_us == 0.5
    assert viz.electrons_per_adc == 182.0
    assert viz.volumes[0].num_wires[0] == 50 and viz.volumes[1].num_wires[2] == 40


def test_group_size_overflow_raises():
    """A group too large for uint16 group_sizes raises instead of wrapping."""
    n = 65536
    gid = np.ones(n, dtype=np.int32)
    co = {'wire': np.zeros(n, np.int32), 'time': np.arange(n, dtype=np.int32) % 100}
    with pytest.raises(ValueError, match='uint16'):
        encode_hits(gid, co, np.ones(n, np.float32), 1.0)
