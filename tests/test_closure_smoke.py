"""End-to-end smoke test of the cosmic closure (closure/cosmic): a coarse truth field, stage 1 on two
muons (run_stage1, small settings), stage 2 with the default globals on its output (run_stage2), and
the bake. Checks that every step runs and returns finite, sensible products; not the closure's
accuracy. Marked slow (minutes on CPU).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COSMIC = os.path.join(ROOT, 'closure', 'cosmic')


def _run(args, tmp, timeout=1800):
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable] + args, cwd=COSMIC, env=env, capture_output=True, text=True, timeout=timeout)
    with open(os.path.join(tmp, os.path.basename(args[0]) + '.log'), 'w') as f: f.write(r.stdout + r.stderr)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.mark.slow
def test_stage1_stage2_bake(tmp_path):
    tmp = str(tmp_path)
    truth = os.path.join(tmp, 'truth.npz')
    _run(['-c', f"from calib.truth import make_field; make_field({truth!r}, h=10.0)"], tmp)
    out1 = os.path.join(tmp, 's1_0.npy')
    log1 = _run(['run_stage1.py', '--muons', '2', '--truth', truth, '--nseg', '648', '--group', '12', '--node-cm', '10',
                 '--coarse-cm', '', '--iters', '4', '--iters-final', '4', '--out', out1], tmp)
    R = np.load(out1, allow_pickle=True).item()
    assert sorted(R) == [0, 1], log1[-2000:]
    for rec in R.values():
        f = rec['fit']
        assert np.all(np.isfinite(f['theta'])) and f['chi2_img'] < f['chi2_start']
        assert set(f['sens']['names']) == {'lifetime_us', 'velocity_cm_us', 'diffusion_trans_cm2_us', 'diffusion_long_cm2_us'}
        S = f['sens']['S']                                   # Gram matrix: PSD by construction; refinement never raises S_jj
        assert np.all(np.isfinite(S)) and np.linalg.eigvalsh(S)[0] >= -1e-9 * np.abs(S).max()
        assert np.all(np.asarray(f['sens']['refine']) <= 1 + 1e-9)
        # profiling theta can only remove information: 0 <= S_jj <= Hpp_jj (the unprofiled tangents' own)
        assert np.all(np.diag(S) >= 0) and np.all(np.diag(S) <= np.diag(f['sens']['Hpp']) * (1 + 1e-6))
    # --resume: the muons of an earlier output are kept, not refitted
    out1r = os.path.join(tmp, 'resumed.npy')
    logr = _run(['run_stage1.py', '--muons', '2', '--truth', truth, '--nseg', '648', '--group', '12', '--node-cm', '10',
                 '--coarse-cm', '', '--iters', '4', '--iters-final', '4', '--resume', out1, '--out', out1r], tmp)
    Rr = np.load(out1r, allow_pickle=True).item()
    assert sorted(Rr) == [0, 1] and '2 muons kept' in logr and ' it 0: chi2' not in logr, logr[-2000:]
    assert all(np.array_equal(Rr[i]['fit']['theta'], R[i]['fit']['theta']) for i in R)
    out2, bake = os.path.join(tmp, 's2.npz'), os.path.join(tmp, 'map.npz')
    log2 = _run(['run_stage2.py', '--inputs', os.path.join(tmp, 's1_*.npy'), '--truth', truth, '--pot-deg', '3',
                 '--iters', '3', '--save', out2, '--bake', bake, '--bake-h', '20'], tmp)
    z = np.load(out2)
    assert len(z['gnames']) == 7 and np.all(np.isfinite(z['phi'])) and np.all(np.isfinite(z['c'])), log2[-2000:]
    assert 'converged' in z.files and '[converged]' in log2           # the guard's status (either value: 3 iterations)
    m = np.load(bake)
    # two muons leave the field unconstrained: in a few corners the fit reverses it and drift lines do not reach the anode
    assert {'D', 'E', 'lo', 'step', 'v0'} <= set(m.files) and np.isfinite(m['D']).mean() > 0.9


@pytest.mark.slow
def test_stage1_fit_velocity_frame(tmp_path):
    """run_stage1 with the fit model at velocity x 1.03 (images at nominal): the start/truth curve in the fit model's
    apparent frame (x stretched by 1.03), the volume mask widened by 0.03 x the 200 cm drift length; a finite fit that
    lowers the image chi2 from its start."""
    tmp = str(tmp_path)
    truth = os.path.join(tmp, 'truth.npz')
    _run(['-c', f"from calib.truth import make_field; make_field({truth!r}, h=10.0)"], tmp)
    out1 = os.path.join(tmp, 's1_0.npy')
    log1 = _run(['run_stage1.py', '--muons', '1', '--truth', truth, '--nseg', '648', '--group', '12', '--node-cm', '10',
                 '--coarse-cm', '', '--iters', '4', '--iters-final', '4', '--sens', '', '--fit-scale', 'velocity_cm_us=1.03',
                 '--out', out1], tmp)
    assert 'apparent-x stretch of the start/truth curve 1.03' in log1 and 'volume mask margin 11.00 cm' in log1, log1[-2000:]
    R = np.load(out1, allow_pickle=True).item()
    assert sorted(R) == [0], log1[-2000:]
    f = R[0]['fit']
    assert np.all(np.isfinite(f['theta'])) and f['chi2_img'] < f['chi2_start']


@pytest.mark.slow
def test_stage1_reg_scan(tmp_path):
    """run_stage1 --reg-scan (off by default) on one muon: runs, logs the scan at every node level, finite fit."""
    tmp = str(tmp_path)
    truth = os.path.join(tmp, 'truth.npz')
    _run(['-c', f"from calib.truth import make_field; make_field({truth!r}, h=10.0)"], tmp)
    out1 = os.path.join(tmp, 's1_0.npy')
    log1 = _run(['run_stage1.py', '--muons', '1', '--truth', truth, '--nseg', '648', '--group', '12', '--node-cm', '10',
                 '--coarse-cm', '20', '--iters', '3', '--iters-final', '3', '--reg-scan', '1', '--sens', '', '--out', out1], tmp)
    R = np.load(out1, allow_pickle=True).item()
    assert sorted(R) == [0], log1[-2000:]
    assert log1.count('reg-scan: ends moved') == 2, log1[-2000:]
    assert np.all(np.isfinite(R[0]['fit']['theta']))
