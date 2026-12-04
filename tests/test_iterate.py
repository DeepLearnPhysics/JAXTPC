"""closure/cosmic/iterate.py outer-loop stop rule, on a hand-made stage-2 output (--dry: nothing is submitted).

Converged only when every stage-1 global (lifetime, velocity, diffusions) moved < --tol sd and that stage 2 converged;
the charge globals (gain, alpha, beta) do not enter the test.
"""
import json
import os
import shlex
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COSMIC = os.path.join(ROOT, 'closure', 'cosmic')
NAMES = ['lifetime_us', 'velocity_cm_us', 'diffusion_trans_cm2_us', 'diffusion_long_cm2_us', 'gain', 'alpha', 'beta']


def _iterate(tmp, phi_sd, converged, **extra):
    out = os.path.join(tmp, 'out'); os.makedirs(out, exist_ok=True)
    z = dict(gnames=np.array(NAMES), phi=np.asarray(phi_sd) * 0.01, cov_glob=np.eye(7) * 1e-4)
    if converged is not None: z.update(converged=converged, conv_reason='test')
    np.savez(os.path.join(out, 's2it0.npz'), **z)
    r = subprocess.run([sys.executable, 'iterate.py', '--name', 't', '--start-data', 'x_*.npy', '--n-muons', '40',
                        '--s1-res', '-p x', '--s2-res', '-p y', '--out-dir', out, '--log-dir', os.path.join(tmp, 'logs'), '--dry']
                       + [a for k, v in extra.items() for a in (f'--{k}', v)], cwd=COSMIC, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    st = json.load(open(os.path.join(out, 'state.json')))
    return st, r.stdout


@pytest.mark.parametrize('phi_sd,conv,expect', [
    ([0.1, 0.2, 0.1, 0.1, 1.0, 1.5, 1.0], True, True),       # drift globals still, charge globals jitter: converged
    ([0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0], False, False),     # stage 2 NOT converged: never declared
    ([0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0], None, False),      # no status in the file: not converged
    ([0.1, 0.5, 0.1, 0.1, 0.0, 0.0, 0.0], True, False),      # velocity moved 0.5 sd > 1/3
])
def test_outer_stop_rule(tmp_path, phi_sd, conv, expect):
    st, log = _iterate(str(tmp_path), phi_sd, conv)
    assert bool(st.get('converged')) == expect, log
    h = st['hist'][-1]
    assert h['s2_converged'] == bool(conv)
    if not expect:                                            # the loop goes on: stage 1 at the new linearisation point
        assert st.get('s1_pending') == 1 and 'run_stage1.py' in log


def test_stage1_task_script_renames_on_clean_exit(tmp_path):
    st, log = _iterate(str(tmp_path), [1, 1, 1, 1, 0, 0, 0], True)
    assert '--out ' + os.path.join(str(tmp_path), 'out', 'part_s1it1_$ID.npy') in log
    assert 'mv ' + os.path.join(str(tmp_path), 'out', 'part_s1it1_$ID.npy') + ' ' + os.path.join(str(tmp_path), 'out', 's1it1_$ID.npy') in log


def test_start_s1(tmp_path):
    """--start-s1: the iteration-0 stage 1 runs at --start-scale into s1it0_*, and stage 2 reads it."""
    out = os.path.join(str(tmp_path), 'out')
    r = subprocess.run([sys.executable, 'iterate.py', '--name', 't', '--start-s1', '--start-scale', 'lifetime_us=0.7,velocity_cm_us=0.97',
                        '--n-muons', '40', '--s1-res', '-p x', '--s2-res', '-p y', '--out-dir', out,
                        '--log-dir', os.path.join(str(tmp_path), 'logs'), '--dry'], cwd=COSMIC, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert '--fit-scale lifetime_us=0.7,velocity_cm_us=0.97' in r.stdout and 'part_s1it0_$ID.npy' in r.stdout
    assert "--inputs " + shlex.quote(os.path.join(out, 's1it0_*.npy')) in r.stdout
