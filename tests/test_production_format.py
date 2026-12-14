"""Production format 4: edep-sim step files read through mctruth, step_deposit
in step-file order with groups numbered by first row, plane-local hits and the
corr file (no order or id in a model-read file says which particle made it);
the hits entry selection."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from production.load import (group_tracks, load_event_steps, load_hits, load_step,
                             load_step_deposit)
from production.save import (block_keys, encode_hits, plane_local_hits, save_event_corr,
                             save_event_hits, save_event_step_deposit, select_hits,
                             step_deposit_order)
from stepfiles import write_job
from tools.errors import CapacityOverflow
from tools.loader import StepFile, build_deposit_data, step_order

RANGES = (((-20., 0.), (-20., 20.), (-20., 20.)), ((0., 20.), (-20., 20.), (-20., 20.)))
SIM_CFG = SimpleNamespace(n_volumes=2, total_pad=512, volumes=tuple(
    SimpleNamespace(ranges_cm=r, x_anode_cm=r[0][1] if d > 0 else r[0][0],
                    yz_center_cm=(0.0, 0.0), drift_direction=d)
    for r, d in zip(RANGES, (-1, 1))))
SIM_CFG16 = SimpleNamespace(n_volumes=2, total_pad=16, volumes=SIM_CFG.volumes)


def tracks(rng, n_tracks=12, n=30):
    """Geant4-ordered steps: track by track, each a short random walk."""
    pos, tid, t = [], [], []
    for k in range(n_tracks):
        p = rng.uniform(-150, 150, 3) + np.cumsum(rng.normal(0, 1.2, (n, 3)), 0)
        pos.append(p); tid += [k] * n; t.append(np.sort(rng.uniform(0, 50, n)) + 100 * k)
    return np.concatenate(pos).astype('f4'), np.array(tid, 'i4'), np.concatenate(t).astype('f4')


def test_step_file_read_and_volumes(tmp_path):
    # one track: 3 steps at x < 0, 1 at x > 0, back to x < 0, then a second track
    x = np.array([-0.9, -0.6, -0.3, 0.2, -0.1, 5.0, 5.3])
    pos = np.stack([x, x * 0 + 1., x * 0 + 2.], 1).astype('f4')
    p = str(tmp_path / 'j_step.h5')
    (row,) = write_job(p, [dict(positions=pos, track_id=[0] * 5 + [3] * 2,
                                p=np.arange(7))])
    with StepFile(p) as sf:
        assert sf.n_events == 1
        g4, fo = sf.read(0), sf.read(0, order='file')
        dep = sf.load(0, SIM_CFG16)
    assert np.array_equal(g4['positions_mm'], pos) and g4['track_id'].tolist() == [0] * 5 + [3] * 2
    assert np.array_equal(g4['step_row'], row) and g4['p'].tolist() == list(range(7))
    assert np.array_equal(fo['positions_mm'][row], pos) and np.array_equal(fo['p'][row], g4['p'])
    assert np.array_equal(fo['positions_mm'], h5py.File(p)['entry_000000/positions'][()])
    assert np.array_equal(load_step(p, 0)['track_id'], fo['track_id'])
    # original_indices: step-file rows of the Geant4 steps in each volume
    assert [i.tolist() for i in dep.original_indices] == [row[[0, 1, 2, 4]].tolist(),
                                                          row[[3, 5, 6]].tolist()]
    with h5py.File(str(tmp_path / 'other.h5'), 'w') as f:
        f['x'] = 1
    with pytest.raises(ValueError, match='not an edep-sim step file'):
        StepFile(str(tmp_path / 'other.h5'))


def test_step_file_format_3_is_refused(tmp_path):
    p = str(tmp_path / 'j_step.h5')
    write_job(p, [dict(positions=np.zeros((2, 3)))])
    with h5py.File(p, 'a') as f:
        f['schema'].attrs['format_version'] = 3
    with pytest.raises(ValueError, match='format_version 3.*migrate_f3'):
        StepFile(p)


def test_step_order_keys_and_ties():
    # same 0.01 mm cell: then x, y, z, t, de, then the Geant4 row
    pos = np.array([[1.004, 0, 0], [1.001, 0, 0], [1.001, 0, 0], [1.001, 0, 0],
                    [-5.0, 0, 0]], 'f4')
    t = np.array([0, 2, 1, 1, 0], 'f4')
    de = np.array([0, 0, 0.5, 0.5, 0], 'f4')
    assert step_order(pos, t, de).tolist() == [4, 2, 3, 1, 0]


@pytest.mark.parametrize('side', [-1, 1])
def test_boundary_side(side):
    # steps at x just either side of the volume boundary x = 0 (mm, float32)
    x = side * np.array([1e-7, 1e-4, 0.004999, 0.005, 0.00999, 0.01], np.float32)
    if side > 0:
        x = np.r_[np.float32(0.0), x]
    pos = np.stack([x, x * 0, x * 0], 1)
    dep = build_deposit_data(pos, np.ones(len(x)), np.ones(len(x)), SIM_CFG16)
    assert dep.volumes[0 if side < 0 else 1].n_actual == len(x)



def test_total_pad_overflow():
    # 17 deposits in volume 0 > total_pad 16
    x = np.linspace(-19.0, -1.0, 17)
    pos = np.stack([x, x * 0, x * 0], 1)
    with pytest.raises(CapacityOverflow) as e:
        build_deposit_data(pos, np.ones(17), np.ones(17), SIM_CFG16)
    assert e.value.reason == 'total_pad_overflow' and 'total_pad (16)' in str(e.value)


def test_capacity_overflow_type():
    import pickle
    e = CapacityOverflow('maxg_overflow', 'msg')
    assert isinstance(e, RuntimeError) and str(e) == 'msg'
    e2 = pickle.loads(pickle.dumps(e))
    assert (e2.reason, str(e2)) == ('maxg_overflow', 'msg')
    with pytest.raises(ValueError):
        CapacityOverflow('runtime_error', 'msg')



def test_files_do_not_depend_on_track_numbering(tmp_path):
    """Renumber and reorder the tracks of an event: the step file and the
    step_deposit rows and groups are the same (no channel from track identity)."""
    rng = np.random.default_rng(4)
    pos, tid, t = tracks(rng)
    perm = rng.permutation(tid.max() + 1)
    blocks = [np.flatnonzero(tid == k) for k in perm]        # tracks in another order
    rows = np.concatenate(blocks)
    tid2 = np.concatenate([np.full(len(b), i, 'i4') for i, b in enumerate(blocks)])
    de = np.linspace(0.1, 1, len(tid)).astype('f4')
    out = []
    for name, ev in (('a', dict(positions=pos, track_id=tid, t=t, de=de)),
                     ('b', dict(positions=pos[rows], track_id=tid2, t=t[rows], de=de[rows]))):
        p = str(tmp_path / f'{name}_step.h5')
        write_job(p, [ev])
        with StepFile(p) as f:
            dep = f.load(0, SIM_CFG, 5, 3.0)
        cols = {c: h5py.File(p)['entry_000000'][c][()] for c in ('positions', 't', 'de')}
        written = []
        for v, vol in enumerate(dep.volumes):
            n = vol.n_actual
            o, rl = step_deposit_order(dep.original_indices[v], np.asarray(vol.group_ids[:n]))
            written.append((dep.original_indices[v][o], rl[np.asarray(vol.group_ids[:n])][o]))
        out.append((cols, written))
    (c1, w1), (c2, w2) = out
    for c in c1:
        assert np.array_equal(c1[c], c2[c]), c
    for (r1, g1), (r2, g2) in zip(w1, w2):
        assert np.array_equal(r1, r2) and np.array_equal(g1, g2)


def test_step_deposit_order_and_relabel():
    rows = np.array([9, 2, 7, 3, 11])
    gid = np.array([1, 1, 2, 3, 2])
    order, relabel = step_deposit_order(rows, gid)
    assert rows[order].tolist() == [2, 3, 7, 9, 11]
    # in row order the groups appear 1, 3, 2: numbered 1, 2, 3
    assert relabel.tolist() == [0, 1, 3, 2]
    with pytest.raises(RuntimeError):
        step_deposit_order(np.array([1, 1]), np.array([1, 1]))
    with pytest.raises(RuntimeError):
        step_deposit_order(np.array([1, 2]), np.array([1, 3]))


def _renumber(enc, rng):
    """The same blocks under another simulator numbering (blocks re-sorted)."""
    G = len(enc['group_ids'])
    sizes = enc['group_sizes'].astype(np.int64)
    o = rng.permutation(G)
    st = np.r_[0, np.cumsum(sizes)[:-1]]
    e = np.concatenate([np.arange(st[b], st[b] + sizes[b]) for b in o])
    out = {k: (v[o] if (k in ('group_sizes', 'group_ids') or k.startswith('group_center_'))
               else v[e]) for k, v in enc.items()}
    out['group_ids'] = enc['group_ids'][o]
    return out


@pytest.mark.parametrize('readout', ['wire', 'pixel'])
def test_plane_local_hits_and_corr(tmp_path, readout):
    rng = np.random.default_rng(0)
    n, T = 3000, 10.0
    names = ('wire', 'time') if readout == 'wire' else ('py', 'pz', 'time')
    gid = rng.integers(1, 60, n)
    co = {k: (gid * 7 + rng.integers(-20, 20, n)).astype(np.int32) % 500 for k in names}
    q = rng.normal(0, 60, n).astype(np.float32)
    enc = encode_hits(gid, co, q, T / 16)
    relabel = np.r_[0, rng.permutation(59) + 1]
    loc, gmap = plane_local_hits(enc, relabel, 1234, 0, 1)
    assert 'group_ids' not in loc
    cen = [loc[k] for k in sorted(loc) if k.startswith('group_center_')]
    keys = block_keys(cen, loc['group_sizes'], loc['charge'])
    k = np.stack([np.asarray(x, np.float64) for x in keys], 1)
    assert all(tuple(k[i]) <= tuple(k[i + 1]) for i in range(len(k) - 1))
    # the order does not depend on the simulator's group numbering
    loc2, gmap2 = plane_local_hits(_renumber(enc, rng), relabel, 1234, 0, 1)
    for kk in loc:
        assert np.array_equal(loc[kk], loc2[kk]), kk
    assert np.array_equal(gmap, gmap2)
    assert np.array_equal(np.sort(gmap), np.sort(relabel[enc['group_ids']]))
    cfg = SimpleNamespace(plane_names=(('U', 'V') if readout == 'wire' else ('Pixel', 'X'),),
                          volumes=(SimpleNamespace(readout_type=readout),), n_volumes=1)
    hp, cp = str(tmp_path / 'h.h5'), str(tmp_path / 'c.h5')
    with h5py.File(hp, 'w') as f:
        save_event_hits(f, 'entry_000000', {(0, 1): loc}, 0, T / 16, cfg, 1234, {})
    with h5py.File(cp, 'w') as f:
        save_event_corr(f, 'entry_000000', {(0, 1): gmap}, 0, cfg, 1234, {})
    plane = cfg.plane_names[0][1]
    blind = load_hits(hp, 0)[(0, plane)]
    assert 'group' not in blind and blind['plane_group'].max() == len(gmap) - 1
    got = load_hits(hp, 0, cp)[(0, plane)]
    o = np.argsort(gid, kind='stable')
    # the same entries as format 3, each with its relabelled volume group
    want = np.stack([relabel[gid[o]]] + [co[k][o] for k in names], 1)
    have = np.stack([got['group']] + [got[k] for k in names], 1)
    assert np.array_equal(want[np.lexsort(want.T[::-1])], have[np.lexsort(have.T[::-1])])


def test_step_deposit_written_in_row_order(tmp_path):
    vol = SimpleNamespace(n_actual=4, group_ids=np.array([1, 1, 2, 3, 0, 0]),
                          charge=np.array([1.5, 2, 3, 4, 0, 0], 'f4'),
                          photons=np.array([5, 6, 7, 8, 0, 0], 'f4'))
    dep = SimpleNamespace(volumes=(vol,), original_indices=(np.array([9, 3, 7, 2]),),
                          in_window=(np.array([7, 3, 0, 1, 0, 0], 'u1'),),
                          drift_shift=(np.arange(18, dtype='f4').reshape(6, 3),))
    p = str(tmp_path / 'd.h5')
    with h5py.File(p, 'w') as f:
        save_event_step_deposit(f, 'entry_000000', dep, 0, 5, {})
        assert f['entry_000000/volume_0'].attrs['n_groups'] == 3
        assert 'group_runs' not in f['entry_000000/volume_0']
    _, d = load_step_deposit(p, 0)
    d = d[0]
    assert d['step_index'].tolist() == [2, 3, 7, 9]
    # rows 2 (group 3), 3 (group 1), 7 (group 2), 9 (group 1): numbered by first row
    assert d['group'].tolist() == [1, 2, 3, 2]
    assert d['charge'].tolist() == [4, 2, 3, 1.5]
    assert d['in_window'].tolist() == [1, 3, 0, 7]
    assert d['drift_shift'].tolist() == [[9, 10, 11], [3, 4, 5], [6, 7, 8], [0, 1, 2]]


def test_event_steps_follow_source_index(tmp_path):
    # two step files; entry 1 of the merged step_deposit is event 0 of the second
    paths = [str(tmp_path / f's{i}_step.h5') for i in range(2)]
    x = np.array([-0.9, -0.6, -0.3, -0.1])
    for i, p in enumerate(paths):
        write_job(p, [dict(positions=np.stack([x, x * 0 + i, x * 0], 1), track_id=[4, 4, 7, 7])])
    with StepFile(paths[0]) as f:
        dep = f.load(0, SIM_CFG, 5, 3.0)
    vol = SimpleNamespace(n_actual=4, group_ids=np.asarray(dep.volumes[0].group_ids[:4]),
                          charge=np.ones(4, 'f4'), photons=np.ones(4, 'f4'))
    empty = SimpleNamespace(n_actual=0, group_ids=np.zeros(0, int), charge=np.zeros(0, 'f4'),
                            photons=np.zeros(0, 'f4'))
    dd = SimpleNamespace(volumes=(vol, empty), original_indices=dep.original_indices,
                         in_window=(np.zeros(4, 'u1'), np.zeros(0, 'u1')),
                         drift_shift=(np.zeros((4, 3), 'f4'), np.zeros((0, 3), 'f4')))
    d = str(tmp_path / 'd.h5')
    with h5py.File(d, 'w') as f:
        c = f.create_group('config')
        c.create_dataset('source_files', data=np.array(paths, dtype=h5py.string_dtype()))
        c.attrs['velocity_cm_us'], c.attrs['drift_direction'] = 0.16, np.array([-1, 1])
        for e in range(2):
            save_event_step_deposit(f, f'entry_{e:06d}', dd, 0, e, {'source_index': e})
    for e in range(2):
        v = load_event_steps(d, e)[0]
        assert (v['positions_mm'][:, 1] == e).all()
        # no drift shift: the nominal frame moves x by -drift_direction * v * t (volume 0: -1)
        np.testing.assert_allclose(v['apparent_mm'][:, 0], v['positions_mm'][:, 0] + 1.6 * v['t0_us'])
        np.testing.assert_array_equal(v['apparent_mm'][:, 1:], v['positions_mm'][:, 1:])
        assert np.all(np.diff(v['step_index']) > 0)
        # every group is one track; groups numbered 1.. by first row
        assert v['group'][0] == 1 and set(v['group']) == {1, 2}
        g2t = group_tracks(load_event_steps(d, e))[0]
        assert sorted(g2t[1:].tolist()) == [4, 7]
        for g in (1, 2):
            assert set(v['track_id'][v['group'] == g]) == {g2t[g]}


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


