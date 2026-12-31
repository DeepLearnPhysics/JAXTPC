"""Format 3: step file reading, groups, hits encoding, step_deposit."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from production.load import (group_tracks, load_event_steps, load_hits, load_step,
                             load_step_deposit)
from production.save import (encode_hits, group_runs, save_event_hits,
                             save_event_step_deposit, select_hits)
from tools.errors import CapacityOverflow
from tools.loader import StepFile, build_deposit_data, compute_group_ids

RANGES = (((-20., 0.), (-20., 20.), (-20., 20.)), ((0., 20.), (-20., 20.), (-20., 20.)))
SIM_CFG = SimpleNamespace(n_volumes=2, total_pad=16, volumes=tuple(
    SimpleNamespace(ranges_cm=r, x_anode_cm=r[0][1] if d > 0 else r[0][0],
                    yz_center_cm=(0.0, 0.0), drift_direction=d)
    for r, d in zip(RANGES, (-1, 1))))


def write_step(path, pos, track):
    with h5py.File(path, 'w') as f:
        f.create_group('schema').attrs.update(dict(role='step'))
        g = f.create_group('entry_000000')
        g['positions'] = np.asarray(pos, 'f4')
        for c, t in (('t', 'f4'), ('de', 'f4'), ('dx', 'f2'), ('theta', 'f2'), ('phi', 'f2'), ('p', 'f4')):
            g[c] = np.full(len(pos), 0.25, t)
        g['track_id'] = np.asarray(track, 'i4')
        f['event/geant4'] = np.zeros(1)


def test_step_roundtrip_and_volumes(tmp_path):
    # one track: 3 steps at x < 0, 1 at x > 0, back to x < 0, then a second track
    x = np.array([-0.9, -0.6, -0.3, 0.2, -0.1, 5.0, 5.3])
    pos = np.stack([x, x * 0 + 1., x * 0 + 2.], 1)
    p = str(tmp_path / 's.h5')
    write_step(p, pos, [0] * 5 + [3] * 2)
    s = load_step(p, 0)
    assert s['positions_mm'].dtype == np.float32
    with StepFile(p) as sf:
        assert sf.n_events == 1
        dep_sf = sf.load(0, SIM_CFG)
    with h5py.File(str(tmp_path / 'other.h5'), 'w') as f:
        f['x'] = 1
    with pytest.raises(ValueError, match='not an edep-sim step file'):
        StepFile(str(tmp_path / 'other.h5'))
    assert np.array_equal(s['positions_mm'], pos.astype(np.float32))
    dep = build_deposit_data(s['positions_mm'], s['de'], s['dx'], SIM_CFG,
                             track_ids=s['track_id'])
    assert [i.tolist() for i in dep.original_indices] == [[0, 1, 2, 4], [3, 5, 6]]
    assert [i.tolist() for i in dep_sf.original_indices] == [[0, 1, 2, 4], [3, 5, 6]]


@pytest.mark.parametrize('side', [-1, 1])
def test_boundary_side(side):
    # steps at x just either side of the volume boundary x = 0 (mm, float32)
    x = side * np.array([1e-7, 1e-4, 0.004999, 0.005, 0.00999, 0.01], np.float32)
    if side > 0:
        x = np.r_[np.float32(0.0), x]
    pos = np.stack([x, x * 0, x * 0], 1)
    dep = build_deposit_data(pos, np.ones(len(x)), np.ones(len(x)), SIM_CFG)
    assert dep.volumes[0 if side < 0 else 1].n_actual == len(x)



def test_total_pad_overflow():
    # 17 deposits in volume 0 > total_pad 16
    x = np.linspace(-19.0, -1.0, 17)
    pos = np.stack([x, x * 0, x * 0], 1)
    with pytest.raises(CapacityOverflow) as e:
        build_deposit_data(pos, np.ones(17), np.ones(17), SIM_CFG)
    assert e.value.reason == 'total_pad_overflow' and 'total_pad (16)' in str(e.value)


def test_capacity_overflow_type():
    import pickle
    e = CapacityOverflow('maxg_overflow', 'msg')
    assert isinstance(e, RuntimeError) and str(e) == 'msg'
    e2 = pickle.loads(pickle.dumps(e))
    assert (e2.reason, str(e2)) == ('maxg_overflow', 'msg')
    with pytest.raises(ValueError):
        CapacityOverflow('runtime_error', 'msg')

def test_groups_are_runs_per_volume():
    # a track that leaves the volume and comes back: in the volume's own rows
    # the groups are consecutive runs, numbered along the rows
    rng = np.random.default_rng(1)
    tid = np.sort(rng.integers(0, 30, 400)).astype(np.int32)
    pos = np.cumsum(rng.normal(0, 1.5, (400, 3)), 0)
    gid, g2t, n = compute_group_ids(pos, tid, np.ones(400, bool), 5, 3.0)
    runs = group_runs(gid)
    assert runs.sum() == 400 and len(runs) == n - 1 and runs.max() <= 5
    assert np.array_equal(np.repeat(np.arange(1, n), runs), gid)
    assert np.array_equal(g2t[1:], tid[np.r_[0, np.cumsum(runs)[:-1]]])
    with pytest.raises(RuntimeError):
        group_runs(np.array([1, 2, 1]))


@pytest.mark.parametrize('readout', ['wire', 'pixel'])
def test_hits_roundtrip(tmp_path, readout):
    rng = np.random.default_rng(0)
    n, T = 4000, 10.0
    names = ('wire', 'time') if readout == 'wire' else ('py', 'pz', 'time')
    gid = rng.integers(1, 40, n)
    co = {k: (gid * 20 + rng.integers(-200, 200, n)).astype(np.int32) for k in names}   # offsets > int8
    q = rng.normal(0, 60, n).astype(np.float32)
    enc = encode_hits(gid, co, q, T / 16)
    assert enc['offset_time'].dtype == np.int16
    cfg = SimpleNamespace(plane_names=((('U',) if readout == 'wire' else ('Pixel',)),),
                          volumes=(SimpleNamespace(readout_type=readout),), n_volumes=1)
    p = str(tmp_path / 'h.h5')
    with h5py.File(p, 'w') as f:
        save_event_hits(f, 'entry_000000', {(0, 0): enc}, 0, T / 16, cfg, 7,
                        {'job_id': 0, 'job_event': 7})
    got = load_hits(p, 0)[(0, cfg.plane_names[0][0])]
    o = np.argsort(gid, kind='stable')
    assert np.array_equal(got['group'], gid[o])
    for k in names:
        assert np.array_equal(got[k], co[k][o])
    assert np.abs(got['charge'] - q[o]).max() <= T / 32 + 1e-4


def test_hits_empty_and_unit():
    e = np.zeros(0, np.int32)
    enc = encode_hits(e, {'wire': e, 'time': e}, e.astype(np.float32), 10.0)
    assert all(len(v) == 0 for v in enc.values())
    with pytest.raises(ValueError):
        encode_hits(e, {'wire': e, 'time': e}, e.astype(np.float32), 0.0)


NPY, NPZ, NT = 40, 50, 100
PIX = SimpleNamespace(readout_type='pixel', pixel_shape=(NPY, NPZ))


def raw_tuple(py, pz, t, gid, q, pad=7):
    """The simulator's (sk, tk, gid, ch, count, rowsums), with junk after count."""
    junk = lambda a, v: np.r_[a, np.full(pad, v)].astype(a.dtype)
    return (junk(np.asarray(py) * NPZ + pz, 2**30), junk(np.asarray(t), 0),
            junk(np.asarray(gid), 0), junk(np.asarray(q, np.float32), 99.0), len(q), None)


def sensor_of(py, pz, t, q, threshold_adc):
    """A to_sparse-like pixel sensor: the cells whose |sum of q| >= threshold_adc."""
    py, pz, t = (np.asarray(a, np.int64) for a in (py, pz, t))
    u, inv = np.unique((py * NPZ + pz) * NT + t, return_inverse=True)
    on = u[np.abs(np.bincount(inv, weights=np.asarray(q, np.float64), minlength=len(u)))
           >= threshold_adc]
    return {'pixel_y': on // NT // NPZ, 'pixel_z': on // NT % NPZ, 'time': on % NT}


def test_select_pixel_rule():
    rng = np.random.default_rng(3)
    n = 6000
    py, pz, t = rng.integers(0, 6, n), rng.integers(0, 5, n), rng.integers(0, 30, n)
    gid = rng.integers(1, 300, n)
    q = rng.normal(0, 8, n).astype(np.float32)          # bipolar, many below t2
    g, co, qq = select_hits(raw_tuple(py, pz, t, gid, q), PIX, NT,
                            sensor_of(py, pz, t, q, 20.0), 10.0)
    cell = (co['py'] * NPZ + co['pz']) * NT + co['time']
    allcell = (py * NPZ + pz) * NT + t
    u, inv = np.unique(allcell, return_inverse=True)
    sensor = u[np.abs(np.bincount(inv, weights=q)) >= 20.0]   # the pixel sensor cells
    assert len(sensor) > 50
    assert np.array_equal(np.unique(cell), sensor)          # every sensor cell, none off it
    on = np.isin(allcell, sensor)
    assert len(qq) == (on & (np.abs(q) > 10)).sum() + sum(
        not (np.abs(q[allcell == c]) > 10).any() for c in sensor)
    for c in sensor[:200]:                    # below t2: only the cell's largest, alone
        m = cell == c
        if (np.abs(qq[m]) <= 10).any():
            assert m.sum() == 1 and np.abs(qq[m][0]) == np.abs(q[allcell == c]).max()


def test_select_pixel_negative_and_ties():
    # cell A: |q| 6 three times (a tie: the first entry is kept), sum 9 >= t1 5;
    # cell B: one entry above t2; cell C: sum 4 < t1, nothing kept
    py, pz, t = [1, 1, 1, 1, 3, 2], [2, 2, 2, 2, 0, 0], [7, 7, 7, 7, 4, 4]
    gid = [2, 5, 9, 4, 1, 3]
    q = [-6.0, 6.0, 6.0, 3.0, 25.0, 4.0]
    g, co, qq = select_hits(raw_tuple(py, pz, t, gid, q), PIX, NT,
                            sensor_of(py, pz, t, q, 5.0), 10.0)
    assert g.tolist() == [2, 1] and qq.tolist() == [-6.0, 25.0]


def test_select_pixel_follows_sensor_cells():
    # the gate is the stored sensor cells, not a second sum of the hits entries:
    # cell A (hits sum 19.9) is on the sensor, cell B (hits sum 25) is not
    py, pz, t, gid, q = [1, 1, 2], [0, 0, 3], [5, 5, 9], [1, 2, 3], [12.0, 7.9, 25.0]
    sensor = {'pixel_y': np.array([1]), 'pixel_z': np.array([0]), 'time': np.array([5])}
    g, co, qq = select_hits(raw_tuple(py, pz, t, gid, q), PIX, NT, sensor, 10.0)
    assert g.tolist() == [1] and qq.tolist() == [12.0]


def test_select_wire_and_empty():
    w = SimpleNamespace(readout_type='wire')
    g, co, qq = select_hits(raw_tuple([0, 0], [3, 4], [1, 2], [1, 2], [30.0, 9.0]),
                             w, NT, None, 10.0)
    assert g.tolist() == [1] and co['wire'].tolist() == [3]
    g, co, qq = select_hits(raw_tuple([], [], [], [], []), PIX, NT,
                            sensor_of([], [], [], [], 20.0), 10.0)
    assert len(g) == 0 and set(co) == {'py', 'pz', 'time'}


def test_kept_below_threshold_stores_nonzero():
    # entries have |q| > inter_thresh >= t2/32 (run_batch checks it): never stored as 0
    t2 = 10.0
    q = np.array([t2 / 32 * 1.001, -t2 / 32 * 1.001], np.float32)
    g, co, qq = select_hits(raw_tuple([0, 0], [0, 1], [0, 0], [1, 2], q), PIX, NT,
                            sensor_of([0, 0], [0, 1], [0, 0], q, 0.3), t2)
    assert len(qq) == 2
    assert (encode_hits(g, co, qq, t2 / 16)['charge'] != 0).all()


def test_step_deposit(tmp_path):
    vol = SimpleNamespace(n_actual=4, group_ids=np.array([1, 1, 2, 3, 0, 0]),
                          charge=np.array([1.5, 2, 3, 4, 0, 0], 'f4'),
                          photons=np.array([5, 6, 7, 1e6, 0, 0], 'f4'))
    dep = SimpleNamespace(volumes=(vol,), original_indices=(np.array([2, 3, 7, 9]),),
                          in_window=(np.array([7, 3, 0, 1, 0, 0], 'u1'),))
    p = str(tmp_path / 'd.h5')
    with h5py.File(p, 'w') as f:
        save_event_step_deposit(f, 'entry_000000', dep, 0, 1009,
                                {'job_id': 1, 'job_event': 9})
        assert f['entry_000000'].attrs['event_id'] == 1009
    attrs, d = load_step_deposit(p, 0)
    d = d[0]
    assert attrs['event_id'] == 1009
    assert d['step_index'].tolist() == [2, 3, 7, 9]
    assert d['group'].tolist() == [1, 1, 2, 3]
    assert d['charge'].tolist() == [1.5, 2, 3, 4] and d['photons'][3] == 1e6
    assert d['in_window'].tolist() == [7, 3, 0, 1]


def test_event_steps_follow_source_index(tmp_path):
    # two step files; entry 1 of the merged step_deposit is event 0 of the second
    paths = [str(tmp_path / f's{i}.h5') for i in range(2)]
    x = np.array([-0.9, -0.6, -0.3, -0.1])
    for i, p in enumerate(paths):
        write_step(p, np.stack([x, x * 0 + i, x * 0], 1), [4, 4, 7, 7])
    vol = SimpleNamespace(n_actual=4, group_ids=np.array([1, 2, 2, 3]),
                          charge=np.ones(4, 'f4'), photons=np.ones(4, 'f4'))
    dep = SimpleNamespace(volumes=(vol,), original_indices=(np.arange(4),),
                          in_window=(np.zeros(4, 'u1'),))
    d = str(tmp_path / 'd.h5')
    with h5py.File(d, 'w') as f:
        f.create_group('config').create_dataset(
            'source_files', data=np.array(paths, dtype=h5py.string_dtype()))
        for e in range(2):
            save_event_step_deposit(f, f'entry_{e:06d}', dep, 0, e, {'source_index': e})
    for e in range(2):
        v = load_event_steps(d, e)[0]
        assert (v['positions_mm'][:, 1] == e).all()
        assert v['group'].tolist() == [1, 2, 2, 3]
    assert group_tracks(load_event_steps(d, 1))[0].tolist() == [-1, 4, 4, 7]
