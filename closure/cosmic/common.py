"""Closure detector: one 200 x 400 x 500 cm volume at global x in [-200, 0] cm, anode at x = 0
(drift_direction +1: the anode is at x_max), wire readout; and the closure's physics inputs, defined once here and
passed to the generators and to both stages.

Frame F (cm) of the calibration: x = distance from the anode, y centred, z from the volume's low z edge (calib.frame,
built from this config's geometry: FRAME).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from calib.drift import drift_velocity  # noqa: E402
from calib.frame import Frame  # noqa: E402


def full_precision():
    """Full float32 matmuls for the whole script (call it first): TF32, the default on Ampere and newer,
    corrupts the stage-2 normal matrix in its weak directions (measured: d'Fd 120 vs 41 at full precision)."""
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')

BOX = (200., 400., 500.)
E0 = 500.
T_K = 89.   # argon temperature (K) of the drift velocity (calib.drift)
# the configured drift velocity (mm/us): calib.drift.drift_velocity(E0, T_K), the velocity every SCE quantity
# (Dx = v0 t - x) is defined with
VELOCITY_MM_US = 10 * float(drift_velocity(E0, T_K))
# muon momentum spectrum at the box entry (calib.muon): log-normal, median 3 GeV, sd 0.8 in ln p, p >= 1 GeV
SPECTRUM = dict(median=3.0, sd=0.8, pmin=1.0)
KAPPA = 0.048   # Landau ruler: relative variance of the per-group dE/dx x group length (cm), generators and both stages


def wire_cfg(post_window=0.06):
    LX, LY, LZ = BOX
    return {'volumes': [{'id': 0,
            'geometry': {'ranges': [[-LX, 0.], [-LY / 2, LY / 2], [-LZ / 2, LZ / 2]], 'drift_direction': 1},
            'planes': [{'plane_id': p, 'type': t, 'angle': a, 'wire_spacing': 0.3,
                        'distance_from_anode': d, 'bias_voltage': bv}
                       for p, (t, a, d, bv) in enumerate(
                           [('first_induction', 60., 0.6, -200.),
                            ('second_induction', -60., 0.3, -200.),
                            ('collection', 0., 0., 500.)])]}],
            'readout': {'sampling_rate': 2.0, 'electrons_per_adc': 182, 'post_window_fraction': post_window},
            'simulation': {'drift': {'velocity': VELOCITY_MM_US, 'longitudinal_diffusion': 6.2,
                                     'transverse_diffusion': 16.3, 'electron_lifetime': 10.0},
                           'charge_recombination': {'model': 'modified_box',
                                                    'recomb_parameters': {'alpha': 0.93, 'beta': 0.212}}},
            'medium': {'type': 'liquid_argon',
                       'properties': {'density': 1.396, 'ionization_energy': 23.6, 'excitation_ratio': 0.21},
                       'temperature': T_K, 'pressure': 1.0},
            'electric_field': {'field_strength': E0}}


FRAME = Frame(wire_cfg()['volumes'][0]['geometry'])


def wire_pitch_mm(cfg):
    """the wire spacing (mm) of the config's volume 0, one for all its planes (calib.hitinit's start assumes one)."""
    sp = {float(p['wire_spacing']) for p in cfg['volumes'][0]['planes']}
    if len(sp) != 1: raise ValueError(f'planes with different wire spacings {sorted(sp)}')
    return 10 * sp.pop()
