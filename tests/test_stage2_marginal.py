"""calib.stage2 Laplace marginal (the scattering offsets integrated out): the field gradient of sum log det of the
MCS-offset curvature (VJP to dJr, then PotModel.jr_vjp) against central finite differences.

Six ideal muons (closure/cosmic/gen_ideal) in a degree-4 potential field of ~3 cm rms, tracks
held fixed near their optimum. Marked slow (JIT of the stage-2 kernel on CPU).
"""
import os
import sys

import numpy as np
import jax
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'closure', 'cosmic'))


@pytest.fixture(autouse=True)
def _full_precision():
    with jax.default_matmul_precision('highest'):           # as the closure scripts (common.full_precision)
        yield


@pytest.mark.slow
def test_logdet_gradient_matches_finite_difference():
    import common as C
    import gen_ideal
    from calib.potential import PotModel
    from calib.charge import recomb_params
    from calib.stage2 import Stage2

    M = PotModel(4, C.BOX, E0=C.E0, T=C.T_K); rng = np.random.RandomState(0)
    G = M.lo + rng.uniform(size=(2000, 3)) * M.L
    c = rng.standard_normal(M.K); c *= 3.0 / np.sqrt((M.D(c, G) ** 2).sum(1).mean())
    rp = recomb_params(C.wire_cfg(), 'modified_box')
    MU = []
    for i in range(6):
        sm = gen_ideal.make(i, 7, lambda r: M.D(c, r), lambda r: np.full(len(r), C.E0), spec=C.SPECTRUM, kappa=C.KAPPA, rp=rp,
                            hit_cm=8.0)
        sm['crt'] = sm['rt_end'] + 4 * rng.standard_normal((2, 3)); MU.append(sm)
    S = Stage2(M, MU, rp, spectrum=C.SPECTRUM, kappa=C.KAPPA, floor_um=20, no_recomb=True, log=lambda *a: None)
    _, _, _, TR = S.accumulate(c, S.init_tracks(), 3)
    S.accumulate(c, TR, 0); gld = S.gld.copy()
    for _ in range(3):
        v = rng.standard_normal(M.K); v /= np.linalg.norm(v); h = 1e-3 * np.linalg.norm(c)
        lds = []
        for sg in (1, -1):
            S.accumulate(c + sg * h * v, TR, 0); lds.append(S.ld.sum())
        fd = (lds[0] - lds[1]) / (2 * h)
        assert abs(fd - gld @ v) < 0.05 * abs(gld @ v) + 1e-3 * np.linalg.norm(gld), (fd, gld @ v)
