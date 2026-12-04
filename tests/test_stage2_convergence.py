"""calib.stage2 convergence guard: Stage2.gn on a synthetic quadratic objective (no field model, no JIT).

chi2(c) = (c - c*)' A (c - c*), so accumulate returns F = A, g = -A (c - c*) (gn's convention: step newton_step(F + P,
g - P c)). The step floors the Jacobi-scaled curvature (EIG_FLOOR), so its decrement stays positive on an indefinite
system: a PD system must stop converged; an indefinite one must be flagged NOT converged by the PD test on F + prior,
with the negative eigenvalue's mode named (field vs globals).
"""
from types import SimpleNamespace

import numpy as np

from calib.stage2 import Stage2, gn_check


def _stub(A, cstar, K, G, gn_tol=1.0):
    S = Stage2.__new__(Stage2)
    n = K + G
    S.K, S.G, S.KG, S.gnames, S.gn_tol = K, G, n, [f'g{i}' for i in range(G)], gn_tol
    S.prior, S.c_prior, S.mu, S.log = np.zeros((n, n)), np.zeros(n), [{'id': i} for i in range(3)], lambda *a: None
    S.gn_status, S.track_passes, S.parts = None, 1, {}
    S.glob_step, S.charge = 0., SimpleNamespace(own=())

    def accumulate(c, TR, passes):
        S.pm = np.ones(3); r = c - cstar
        return A.copy(), -A @ r, float(r @ A @ r), TR
    S.accumulate = accumulate
    return S


def _rot(n, seed):
    Q, _ = np.linalg.qr(np.random.RandomState(seed).standard_normal((n, n)))
    return Q


def test_pd_system_converges():
    K, G = 6, 2; Q = _rot(K + G, 0)
    A = Q @ np.diag(np.linspace(1, 50, K + G)) @ Q.T; cstar = np.arange(K + G, dtype=float)
    S = _stub(A, cstar, K, G)
    c, F, chi2, TR = S.gn(np.zeros(K + G), [None] * 3, 20)
    st = S.gn_status
    assert st['converged'], st
    assert st['stop'] == 'decrement' and 0 <= st['newton_dec'] < 1.0 and st['min_eig'] > 0
    assert np.allclose(c, cstar, atol=1e-6)


def test_indefinite_field_mode_not_converged():
    K, G = 6, 2
    ev = np.array([-2.0, 3, 4, 5, 6, 7, 8, 9])                 # the negative mode on field coefficient 0 only
    A = np.diag(ev); cstar = np.zeros(K + G); c0 = np.zeros(K + G); c0[0] = 5.0   # gradient along the negative mode
    S = _stub(A, cstar, K, G)
    S.gn(c0, [None] * 3, 20)
    st = S.gn_status
    assert not st['converged'], st
    assert st['min_eig'] < 0 and st['min_eig_mode'] == 'field' and st['min_eig_top'] == 'c0'
    assert 'not positive definite' in st['reason']


def test_indefinite_with_small_positive_decrement_not_converged_globals_mode():
    K, G = 6, 2
    ev = np.array([3.0, 4, 5, 6, 7, 8, 9, -1e-3])              # negative mode on the last global; the start has no
    A = np.diag(ev); cstar = np.zeros(K + G)                    # gradient along it, so the decrement is ~0 >= 0
    S = _stub(A, cstar, K, G)
    S.gn(np.zeros(K + G) + 1e-4 * np.r_[np.ones(K + G - 1), 0.], [None] * 3, 20)
    st = S.gn_status
    assert st['stop'] == 'decrement' and 0 <= st['newton_dec'] < 1.0, st
    assert not st['converged'] and 'not positive definite' in st['reason']
    assert st['min_eig_mode'] == 'globals' and st['min_eig_top'] == 'g1'


def test_iteration_limit_not_converged():
    K, G = 6, 2; Q = _rot(K + G, 1)
    A = Q @ np.diag(np.linspace(1, 50, K + G)) @ Q.T; cstar = 100 * np.arange(K + G, dtype=float)
    S = _stub(A, cstar, K, G)
    S.gn(np.zeros(K + G), [None] * 3, 0)
    assert not S.gn_status['converged'] and S.gn_status['reason'] == 'no iterations run'
    S.gn(np.zeros(K + G), [None] * 3, 1)                       # one exact Newton step, then the limit
    assert not S.gn_status['converged'] and S.gn_status['stop'] == 'iterations'


def test_gn_check_direct():
    A = np.diag([1.0, 2.0, 3.0])
    assert gn_check(A, 0.5, 1.0, 2)['converged']
    assert not gn_check(A, -0.5, 1.0, 2)['converged']                  # PD but negative decrement
    assert not gn_check(A, 0.5, 1.0, 2, stop='iterations')['converged']
    assert not gn_check(A, 0.5, 1.0, 2, stop='nonpositive decrement')['converged']
    assert not gn_check(np.diag([1.0, -2.0, 3.0]), 0.5, 1.0, 2)['converged']
    # Jacobi scaling: a badly scaled PD matrix stays PD
    assert gn_check(np.diag([1e-8, 1e8, 1.0]), 0.1, 1.0, 2)['converged']
