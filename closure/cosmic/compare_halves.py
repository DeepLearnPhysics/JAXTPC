"""Noise vs bias from two fits on disjoint muon halves: |D_a - D_b| vs |D_a - D_true|, |D_b - D_true|,
and the half-average vs the truth projection, on run_stage2's 12x16x20 grid (mm, p68).
If the error is statistical, |a - b| ~ sqrt(2) |a - truth| and the average is ~1/sqrt(2) better;
if it is a bias, a and b agree with each other but not with the truth.
usage: python3 compare_halves.py fitA.npz fitB.npz"""
import sys
import numpy as np
import common as C
C.full_precision()
from calib.potential import PotModel

za, zb = np.load(sys.argv[1]), np.load(sys.argv[2])
LX, LY, LZ = C.BOX; M = PotModel(int(za['pot_deg']), C.BOX, T=C.T_K)
G = np.stack(np.meshgrid(np.linspace(0.025, 0.975, 12) * LX, np.linspace(-0.475, 0.475, 16) * LY,
                         np.linspace(0.025, 0.975, 20) * LZ, indexing='ij'), -1).reshape(-1, 3)
Da, Db, Dt = M.D(za['c'], G), M.D(zb['c'], G), M.D(za['C_FLOOR'], G)
p = lambda d: f"p68 {np.percentile(10 * np.linalg.norm(d, axis=1), 68):.2f} mm"
print(f"a - truth {p(Da - Dt)} | b - truth {p(Db - Dt)} | a - b {p(Da - Db)} (noise: ~1.41 x) | (a+b)/2 - truth {p((Da + Db) / 2 - Dt)} (noise: ~0.71 x)")
print(f"common part (a+b)/2 - truth vs half difference (a-b)/2: {p((Da + Db) / 2 - Dt)} vs {p((Da - Db) / 2)}")
