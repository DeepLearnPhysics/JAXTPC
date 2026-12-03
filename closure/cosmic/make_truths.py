"""Harder closure truths than the textbook density (calib.truth.make_field), frame F (cm).

  flow : non-textbook space charge: the linear build-up toward the cathode, modulated asymmetrically
         (top/bottom and along z) and with a localized pocket (sigma 40 x 50 cm) of 2.5x the density,
         as liquid flow might leave it. Same maximum space-charge potential as the textbook truth.
  cage : the textbook density plus a field-cage divider fault: the four side faces carry a tent-shaped
         potential error along the drift (0 at anode and cathode, dv volts at x = xf), which the
         calibration model (potential zero on the faces) cannot represent.

Usage: python3 closure/cosmic/make_truths.py flow|cage <out.npz> [h_cm]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from calib.truth import make_field  # noqa: E402

import common as C  # noqa: E402

LX, LY, LZ = C.BOX


def rho_flow(x, y, z):
    mod = 1 + 0.4 * y / (LY / 2) + 0.3 * np.cos(np.pi * z / LZ)
    pocket = 1 + 1.5 * np.exp(-((y - 80.) ** 2 / (2 * 40. ** 2) + (z - 150.) ** 2 / (2 * 50. ** 2)))
    return (x / LX) * mod * pocket


def bc_cage(x, y, z, dv=500., xf=120.):
    tent = np.where(x < xf, x / xf, (LX - x) / (LX - xf))
    return dv * tent + 0 * (y + z)


if __name__ == '__main__':
    kind, out = sys.argv[1], sys.argv[2]; h = float(sys.argv[3]) if len(sys.argv) > 3 else 1.25
    if kind == 'flow': make_field(out, h, C.BOX, rho=rho_flow)
    elif kind == 'cage': make_field(out, h, C.BOX, bc=bc_cage)
    else: raise SystemExit(f'unknown truth {kind}')
    print(out)
