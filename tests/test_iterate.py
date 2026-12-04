"""closure/cosmic/iterate.py, on hand-made stage-2 outputs (--dry: nothing is submitted).

The stop rule (converged only when every stage-1 global moved < --tol sd and that stage 2 converged; the charge globals
do not enter), the stage-1 task scripts (per-job part files, resume, rename), the next linearisation point, resume
from a pending stage 1 (only the missing tasks resubmitted, the history not repeated) and the refusal of a rerun with
different ids / --per-task / --s1-args.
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


def _s2(out, phi_sd, converged=True, names=NAMES, k=0):
    os.makedirs(out, exist_ok=True)
    z = dict(gnames=np.array(names), phi=np.asarray(phi_sd, float) * 0.01, cov_glob=np.eye(len(names)) * 1e-4)
    if converged is not None: z.update(converged=converged, conv_reason='test')
    np.savez(os.path.join(out, f's2it{k}.npz'), **z)


def _run(tmp, *extra, check=True):
    out = os.path.join(tmp, 'out')
    a = dict(zip(extra[::2], extra[1::2]))
    base = {'--name': 't', '--start-data': 'x_*.npy', '--n-muons': '40', '--s1-res': '-p x', '--s2-res': '-p y',
            '--out-dir': out, '--log-dir': os.path.join(tmp, 'logs')}
    cmd = [sys.executable, 'iterate.py', '--dry'] + [x for k, v in {**base, **a}.items() for x in ((k,) if v is None else (k, v))]
    r = subprocess.run(cmd, cwd=COSMIC, capture_output=True, text=True, timeout=120)
    if check: assert r.returncode == 0, r.stdout + r.stderr
    st = json.load(open(os.path.join(out, 'state.json'))) if os.path.exists(os.path.join(out, 'state.json')) else None
    return st, r


@pytest.mark.parametrize('phi_sd,conv,expect', [
    ([0.1, 0.2, 0.1, 0.1, 1.0, 1.5, 1.0], True, True),       # drift globals still, charge globals jitter: converged
    ([0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0], False, False),     # stage 2 NOT converged: never declared
    ([0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0], None, False),      # no status in the file: not converged
    ([0.1, 0.5, 0.1, 0.1, 0.0, 0.0, 0.0], True, False),      # velocity moved 0.5 sd > 1/3
])
def test_outer_stop_rule(tmp_path, phi_sd, conv, expect):
    _s2(str(tmp_path / 'out'), phi_sd, conv)
    st, r = _run(str(tmp_path))
    assert bool(st.get('converged')) == expect, r.stdout
    h = st['hist'][-1]
    assert h['s2_converged'] == bool(conv) and set(h['moved_over_sd']) == set(NAMES[:4])
    if not expect:                                            # the loop goes on: stage 1 at the new linearisation point
        assert st.get('s1_pending') == 1 and 'run_stage1.py' in r.stdout


def test_stage1_task_script(tmp_path):
    """each job its own part file, resuming from every earlier part file of the task, renamed on a clean exit."""
    _s2(str(tmp_path / 'out'), [1, 1, 1, 1, 0, 0, 0])
    st, r = _run(str(tmp_path))
    out = str(tmp_path / 'out')
    part = os.path.join(out, 'part_s1it1_$ID.$SLURM_JOB_ID.npy')
    assert '--resume "' + os.path.join(out, 'part_s1it1_$ID.*.npy') + '"' in r.stdout
    assert '--out ' + part in r.stdout and f'mv {part} ' + os.path.join(out, 's1it1_$ID.npy') in r.stdout


def test_next_scale_keeps_unfitted_globals(tmp_path):
    """a stage-1 global stage 2 did not fit keeps its start scale (review finding 1)."""
    _s2(str(tmp_path / 'out'), [1, 1], names=['lifetime_us', 'gain'])
    st, r = _run(str(tmp_path), '--start-scale', 'lifetime_us=0.9,velocity_cm_us=1.005')
    assert st['scale'] == {'lifetime_us': pytest.approx(0.909), 'velocity_cm_us': 1.005}
    assert '--fit-scale lifetime_us=0.909,velocity_cm_us=1.005 ' in r.stdout


def test_resume_pending_stage1_only_missing_and_no_repeated_history(tmp_path):
    out = str(tmp_path / 'out')
    _s2(out, [1, 1, 1, 1, 0, 0, 0])
    st, r = _run(str(tmp_path))                               # 40 muons, 20 per task: tasks 0, 1 submitted
    assert st['s1_pending'] == 1 and '--array 0,1 ' in r.stdout and len(st['hist']) == 1
    np.save(os.path.join(out, 's1it1_0.npy'), {})            # task 0 finished, task 1 did not
    st, r = _run(str(tmp_path))
    assert '--array 1 ' in r.stdout and '--array 0,1' not in r.stdout
    assert len(st['hist']) == 1 and 'run_stage2.py' not in r.stdout


def test_finished_run_rerun_keeps_one_history_entry(tmp_path):
    _s2(str(tmp_path / 'out'), [0.1, 0.1, 0.1, 0.1, 0, 0, 0])
    st, _ = _run(str(tmp_path)); assert st['converged'] and len(st['hist']) == 1
    st, _ = _run(str(tmp_path)); assert st['converged'] and len(st['hist']) == 1


@pytest.mark.parametrize('change', [('--per-task', '10'), ('--n-muons', '60'), ('--s1-args', '--nseg 648')])
def test_rerun_with_other_tasks_refused(tmp_path, change):
    """ids, --per-task and --s1-args fix what the task files mean: a rerun with others is refused (review finding 2)."""
    _s2(str(tmp_path / 'out'), [1, 1, 1, 1, 0, 0, 0])
    _run(str(tmp_path))
    st, r = _run(str(tmp_path), *change, check=False)
    assert r.returncode != 0 and 'different' in (r.stdout + r.stderr)
    _, r = _run(str(tmp_path))                                # the original arguments still resume
    assert r.returncode == 0


def test_start_s1(tmp_path):
    """--start-s1: the iteration-0 stage 1 runs at --start-scale into s1it0_*, and stage 2 reads it."""
    out = str(tmp_path / 'out')
    st, r = _run(str(tmp_path), '--start-data', '', '--start-s1', None, '--start-scale', 'lifetime_us=0.7,velocity_cm_us=0.97')
    assert '--fit-scale lifetime_us=0.7,velocity_cm_us=0.97' in r.stdout and 'part_s1it0_$ID.$SLURM_JOB_ID.npy' in r.stdout
    assert '--inputs ' + shlex.quote(os.path.join(out, 's1it0_*.npy')) in r.stdout
