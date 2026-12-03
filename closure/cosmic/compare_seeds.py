"""Bias vs noise from k fits on independent realisations (seeds): each fit's error, the error of the
mean fit (bias + noise/sqrt(k)), and the spread of the fits about their mean (noise), on run_stage2's
12x16x20 grid (mm, p68). bias^2 ~ |mean - truth|^2 - spread^2 / k (per point, then p68).
usage: python3 compare_seeds.py fit1.npz fit2.npz ..."""
import sys
import numpy as np
import common as C
C.full_precision()
from calib.potential import PotModel

Z = [np.load(f) for f in sys.argv[1:]]; k = len(Z)
LX, LY, LZ = C.BOX; M = PotModel(int(Z[0]['pot_deg']), C.BOX, T=C.T_K)
G = np.stack(np.meshgrid(np.linspace(0.025, 0.975, 12) * LX, np.linspace(-0.475, 0.475, 16) * LY,
                         np.linspace(0.025, 0.975, 20) * LZ, indexing='ij'), -1).reshape(-1, 3)
Dt = M.D(Z[0]['C_FLOOR'], G); D = np.stack([M.D(z['c'], G) - Dt for z in Z])        # (k, Ng, 3) errors, cm
p = lambda e2: np.percentile(10 * np.sqrt(np.maximum(e2, 0)), 68)
mean = D.mean(0); spread2 = ((D - mean) ** 2).sum(-1).sum(0) / (k - 1)          # per-point noise variance of one fit
print('each fit - truth p68 (mm):', ' '.join(f'{p((d ** 2).sum(-1)):.2f}' for d in D))
print(f'mean of {k} - truth: {p((mean ** 2).sum(-1)):.2f} | one-fit noise (spread): {p(spread2):.2f} | noise of the mean: {p(spread2 / k):.2f}')
print(f'bias estimate (|mean|^2 - spread^2/k): {p((mean ** 2).sum(-1) - spread2 / k):.2f} mm')
