"""run_batch skip policy: only CapacityOverflow skips an event, recorded in skipped/.

Each run is a subprocess of production/run_batch.py on a 40 cm wire detector
and synthetic step files, with a timeout, so a hang fails the test instead of
blocking the suite. A driver script can patch run_batch before main() to inject
a failure.
"""
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.slow, pytest.mark.requires_kernels]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT = 600

DETECTOR = {
    'volumes': [{
        'id': 0,
        'geometry': {'ranges': [[-20.0, 0.0], [-20.0, 20.0], [-20.0, 20.0]],
                     'drift_direction': -1},
        'planes': [
            {'plane_id': 0, 'type': 'first_induction', 'angle': 60.0,
             'wire_spacing': 0.3, 'distance_from_anode': 0.6, 'bias_voltage': -200.0},
            {'plane_id': 1, 'type': 'second_induction', 'angle': -60.0,
             'wire_spacing': 0.3, 'distance_from_anode': 0.3, 'bias_voltage': -200.0},
            {'plane_id': 2, 'type': 'collection', 'angle': 0.0,
             'wire_spacing': 0.3, 'distance_from_anode': 0.0, 'bias_voltage': 500.0},
        ]}],
    'readout': {'sampling_rate': 2.0, 'electrons_per_adc': 182},
    'simulation': {
        'drift': {'velocity': 1.6, 'longitudinal_diffusion': 6.2,
                  'transverse_diffusion': 16.3, 'electron_lifetime': 10.0},
        'charge_recombination': {'model': 'modified_box',
                                 'recomb_parameters': {'alpha': 0.93, 'beta': 0.212}}},
    'medium': {'type': 'liquid_argon',
               'properties': {'density': 1.396, 'ionization_energy': 23.6,
                              'excitation_ratio': 0.21},
               'temperature': 87.0, 'pressure': 1.0},
    'electric_field': {'field_strength': 500.0},
}

TOTAL_PAD = 64
N_STEPS = (30, 200, 30)        # event 1 exceeds total_pad
DPROD = {'job_id': [3, 3, 4], 'event_id': [1000, 1001, 1002], 'job_event': [7, 8, 0]}


def _write_step_file(path):
    rng = np.random.default_rng(5)
    with h5py.File(path, 'w') as f:
        f.create_group('schema').attrs['role'] = 'step'
        for i, n in enumerate(N_STEPS):
            g = f.create_group(f'entry_{i:06d}')
            start = rng.uniform([-150, -100, -100], [-50, 100, 100])
            pos = start + np.linspace(0, 1, n)[:, None] * np.array([30., 40., 20.])
            g['positions'] = pos.astype('f4')
            g['t'] = np.zeros(n, 'f4')
            g['de'] = np.full(n, 0.5, 'f4')
            g['dx'] = np.full(n, 0.3, 'f2')
            g['theta'] = np.zeros(n, 'f2')
            g['phi'] = np.zeros(n, 'f2')
            g['p'] = np.ones(n, 'f4')
            g['track_id'] = np.zeros(n, 'i4')
        f['event/geant4'] = np.zeros(len(N_STEPS))
        for k, v in DPROD.items():
            f[f'dprod/events/{k}'] = np.asarray(v, np.int64)


def _run(tmp_path, patch='', workers=2, total_pad=TOTAL_PAD):
    """Run run_batch with *patch* (Python, run before main) in a subprocess."""
    step = str(tmp_path / 'step.h5')
    _write_step_file(step)
    cfg = str(tmp_path / 'detector.yaml')
    with open(cfg, 'w') as f:
        yaml.safe_dump(DETECTOR, f)
    out = str(tmp_path / 'out')
    argv = ['run_batch.py', '--data', step, '--merge-output', 't',
            '--config', cfg, '--outdir', out, '--total-pad', str(total_pad),
            '--response-chunk', '32', '--hits-chunk', '32', '--maxg', '64',
            '--max-keys', '200000', '--hits-threshold', '100',
            '--workers', str(workers)]
    driver = tmp_path / 'driver.py'
    driver.write_text('import sys\nimport production.run_batch as rb\n' + patch
                      + f'\nsys.argv = {argv!r}\nrb.main()\n')
    env = dict(os.environ, PYTHONPATH=ROOT, JAX_PLATFORM_NAME='cpu')
    p = subprocess.run([sys.executable, str(driver)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=TIMEOUT)
    return p, out


def test_capacity_overflow_skips_and_is_recorded(tmp_path):
    p, out = _run(tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert '[SKIP      1] total_pad_overflow' in p.stdout
    for role in ('sensor', 'hits', 'step_deposit', 'corr'):
        with h5py.File(os.path.join(out, role, f'sim_{role}_t.h5'), 'r') as f:
            assert sorted(k for k in f if k.startswith('entry_')) == \
                ['entry_000000', 'entry_000002']
            s = f['skipped']
            assert {k: s[k].dtype for k in ('entry', 'event_id', 'job_id', 'job_event')} \
                == dict.fromkeys(('entry', 'event_id', 'job_id', 'job_event'), np.int64)
            assert s['entry'][:].tolist() == [1]
            assert s['event_id'][:].tolist() == [1001]
            assert s['job_id'][:].tolist() == [3]
            assert s['job_event'][:].tolist() == [8]
            assert s['reason'].asstr()[:].tolist() == ['total_pad_overflow']
            assert 'total_pad' in s['detail'].asstr()[0]
    with open(os.path.join(out, 'logs', 'summary_t.txt')) as f:
        summary = f.read()
    assert 'events_processed=2' in summary and 'events_skipped=1' in summary
    assert 'skipped_total_pad_overflow=1' in summary


def test_nothing_skipped_writes_empty_table(tmp_path):
    # total_pad large enough for every event: skipped/ is there, zero-length
    p, out = _run(tmp_path, workers=0, total_pad=256)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    with h5py.File(os.path.join(out, 'sensor', 'sim_sensor_t.h5'), 'r') as f:
        assert len([k for k in f if k.startswith('entry_')]) == 3
        assert {k: len(f['skipped'][k]) for k in f['skipped']} == dict.fromkeys(
            ('entry', 'event_id', 'job_id', 'job_event', 'reason', 'detail'), 0)


SIM_FAILS = """
from tools.simulation import DetectorSimulator
_orig, _n = DetectorSimulator.process_event, [0]
def _fail(self, *a, **k):
    _n[0] += 1
    if _n[0] >= 3:          # warmup, event 0, then event 2 fails
        raise RuntimeError('injected device fault')
    return _orig(self, *a, **k)
DetectorSimulator.process_event = _fail
"""

SAVE_FAILS = """
def _fail(*a, **k):
    raise OSError('injected write failure')
rb.save_event_hits = _fail
"""

READ_FAILS = """
from tools.loader import StepFile
_orig = StepFile.load
def _fail(self, index, *a, **k):
    if index == 2:
        raise OSError('injected read failure')
    return _orig(self, index, *a, **k)
StepFile.load = _fail
"""


@pytest.mark.parametrize('patch,workers,message', [
    (SIM_FAILS, 2, 'injected device fault'),
    (SAVE_FAILS, 2, 'injected write failure'),
    (SAVE_FAILS, 0, 'injected write failure'),
    (READ_FAILS, 2, 'injected read failure'),
], ids=['sim', 'save-threaded', 'save-serial', 'read'])
def test_other_errors_fail_the_run(tmp_path, patch, workers, message):
    p, out = _run(tmp_path, patch, workers)
    assert p.returncode != 0
    assert message in p.stderr
    assert not os.path.exists(os.path.join(out, 'logs', 'summary_t.txt'))
