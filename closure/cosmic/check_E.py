"""Does the field model's E match the truth's |E| where D matches? (the charge ruler measures |E|)

Fits the model to the truth D (as run_stage2's truncation floor) and compares, on uniform points and
near the faces: |dD| (mm) and the ruler factor (|E|/E0)^0.099 (model - truth), per mille.

Usage: python3 check_E.py <truth.npz>
"""
import sys

import numpy as np

import common as C
C.full_precision()
from calib.truth import Truth
from calib.potential import PotModel

LX, LY, LZ = C.BOX
PT = Truth(sys.argv[1], C.BOX, T=C.T_K); M = PotModel(16, C.BOX, T=C.T_K)
gf = np.stack(np.meshgrid(np.linspace(0.01, 0.99, 24) * LX, np.linspace(-0.49, 0.49, 32) * LY,
                          np.linspace(0.01, 0.99, 40) * LZ, indexing='ij'), -1).reshape(-1, 3)
c = M.fit_D(PT.D(gf), gf, c0=M.fit_E(PT.E(gf), gf), iters=6)
cE = M.fit_E(PT.E(gf), gf)
rng = np.random.RandomState(3)


def pts(m, wall=None):
    r = M.lo + rng.uniform(size=(m, 3)) * M.L
    if wall is not None:
        a, b = wall; ax = rng.choice([1, 2], m); sd = rng.choice([0, 1], m); d = a + rng.uniform(size=m) * (b - a)
        r[np.arange(m), ax] = np.where(sd, M.hi[ax] - d, M.lo[ax] + d)
    return r


for lab, r in [('uniform', pts(20000)), ('field cage [0,2) cm', pts(5000, (0, 2))), ('field cage [2,10) cm', pts(5000, (2, 10))),
               ('field cage [10,50) cm', pts(5000, (10, 50)))]:
    ft = (PT.emag(r) / C.E0) ** 0.099
    for nm, cc in (('D-fit', c), ('E-fit', cE)):
        fm = (np.linalg.norm(M.E(cc, r), axis=1) / C.E0) ** 0.099
        dD = 10 * np.linalg.norm(M.D(cc, r) - PT.D(r), axis=1); df = 1e3 * (fm - ft)
        print(f"{lab:22s} {nm}: |dD| p68 {np.percentile(dD, 68):.3f} mm | ruler factor model-truth: mean {df.mean():+.3f} rms {np.sqrt((df ** 2).mean()):.3f} "
              f"max {np.abs(df).max():.2f} per mille | truth factor-1 rms {1e3 * np.sqrt(((ft - 1) ** 2).mean()):.2f} per mille", flush=True)
