"""Closure detector: one 200 x 400 x 500 cm volume at global x in [-200, 0] cm, anode at x = 0
(drift_direction +1: the anode is at x_max), wire readout.

Frame F (cm) of the calibration: x = distance from the anode, y centred, z in [0, LZ].
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def full_precision():
    """Full float32 matmuls for the whole script (call it first): TF32, the default on Ampere and newer,
    corrupts the stage-2 normal matrix in its weak directions (measured: d'Fd 120 vs 41 at full precision)."""
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')

BOX = (200., 400., 500.)
E0 = 500.
T_K = 89.   # argon temperature (K) of the drift velocity (calib.drift): v(E0, T_K) = the configured 1.54426 mm/us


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
            # 1.54426 mm/us = calib.drift.drift_velocity(E0, T_K), the velocity every SCE quantity
            # (Dx = v0 t - x) is defined with
            'simulation': {'drift': {'velocity': 1.54426, 'longitudinal_diffusion': 6.2,
                                     'transverse_diffusion': 16.3, 'electron_lifetime': 10.0},
                           'charge_recombination': {'model': 'modified_box',
                                                    'recomb_parameters': {'alpha': 0.93, 'beta': 0.212}}},
            'medium': {'type': 'liquid_argon',
                       'properties': {'density': 1.396, 'ionization_energy': 23.6, 'excitation_ratio': 0.21},
                       'temperature': 87., 'pressure': 1.0},
            'electric_field': {'field_strength': E0}}
