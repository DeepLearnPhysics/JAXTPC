"""calib.stage2 convergence status: Stage2.gn on synthetic quadratic objectives (no field model, no JIT).

chi2(c) = (c - c*)' A (c - c*), so accumulate returns F = A, g = -A (c - c*) (gn's convention: step newton_step(F + P,
g - P c)). The status (gn_check) is judged in the step's own system (Jacobi-scaled, curvature floored at EIG_FLOOR):
converged iff the decrement fell below gn_tol and the globals are determined given the field (their Schur block of the
scaled system, not rescaled, has min eigenvalue >= EIG_FLOOR). A field mode below the floor is a warning whatever its
sign (its sign is float32 noise); a global combination below the floor, alone or together with the field, blocks.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from calib.stage2 import EIG_FLOOR, Stage2, gn_check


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


def _pair(n, i, eps):
    """identity with coordinates i, i+1 nearly collinear: their Jacobi-scaled block [[1, 1-eps], [1-eps, 1]] has the
    eigenvalue eps (a near-null mode, the same in scaled and raw form; eps < 0: indefinite)."""
    A = np.eye(n) * np.arange(3, 3 + n); A[i, i] = A[i + 1, i + 1] = 1.; A[i, i + 1] = A[i + 1, i] = 1 - eps
    return A


def _rot(n, seed):
    Q, _ = np.linalg.qr(np.random.RandomState(seed).standard_normal((n, n)))
    return Q


def test_pd_system_converges():
    K, G = 6, 2; Q = _rot(K + G, 0)
    A = Q @ np.diag(np.linspace(1, 50, K + G)) @ Q.T; cstar = np.arange(K + G, dtype=float)
    S = _stub(A, cstar, K, G)
    c, F, chi2, TR = S.gn(np.zeros(K + G), [None] * 3, 20)
    st = S.gn_status
    assert st['converged'] and not st['warning'], st
    assert st['stop'] == 'decrement' and 0 <= st['newton_dec'] < 1.0 and st['schur_min_eig'] > EIG_FLOOR
    assert np.allclose(c, cstar, atol=1e-6)


@pytest.mark.parametrize('sign', [1, -1])
def test_near_null_field_mode_warns_but_converges(sign):
    """an unconstrained field direction at +-3e-7 (below the floor; the sign is noise): the same verdict for both signs."""
    K, G = 6, 2
    A = _pair(K + G, 0, sign * 3e-7); cstar = np.zeros(K + G)
    S = _stub(A, cstar, K, G)
    S.gn(1e-3 * np.r_[0., 0., np.ones(K + G - 2)], [None] * 3, 20)
    st = S.gn_status
    assert st['converged'], st
    assert st['n_floor_field'] == 1 and ('c0' in st['warning'] or 'c1' in st['warning'])


@pytest.mark.parametrize('sign', [1, -1])
def test_global_below_floor_blocks(sign):
    """a global combination with relative curvature below the floor is undetermined: not converged, either sign."""
    K, G = 6, 2
    A = _pair(K + G, K, sign * 3e-7); cstar = np.zeros(K + G)
    S = _stub(A, cstar, K, G)
    S.gn(1e-4 * np.r_[np.ones(K), 0., 0.], [None] * 3, 20)
    st = S.gn_status
    assert st['stop'] == 'decrement' and 0 <= st['newton_dec'] < 1.0, st
    assert not st['converged'] and 'Schur' in st['reason'] and st['schur_top'] in ('g0', 'g1')


def test_degenerate_global_pair_blocks():
    """two globals that only their sum is measured: the Schur block is singular although each diagonal is large."""
    K, G = 4, 2
    A = np.diag([3.0, 4, 5, 6, 0, 0]); A[4:, 4:] = 10 * np.ones((2, 2)); A[4:, 4:] += 1e-9 * np.eye(2)
    st = gn_check(A, 0.1, 1.0, K, gnames=['gain', 'alpha'])
    assert not st['converged'] and st['schur_min_eig'] < EIG_FLOOR


@pytest.mark.parametrize('K,G,tied', [(1, 1, 0), (3, 3, 1)])
def test_global_degenerate_with_the_field_blocks(K, G, tied):
    """a global correlated 1 - 1e-14 with a field coefficient (review r3): undetermined given the field, NOT converged,
    although its own curvature and its correlations with the other globals are fine. The field alone is determined, so
    there is no field warning."""
    n = K + G; r = 1 - 1e-14
    A = np.eye(n); A[0, K + tied] = A[K + tied, 0] = r
    st = gn_check(A, 0.1, 1.0, K, gnames=[f'g{j}' for j in range(G)])
    assert not st['converged'] and st['schur_min_eig'] < EIG_FLOOR and st['schur_top'] == f'g{tied}', st
    assert st['n_floor_field'] == 0
    A[0, K + tied] = A[K + tied, 0] = 0.9                                  # correlated, but determined
    assert gn_check(A, 0.1, 1.0, K)['converged']


def test_iteration_limit_not_converged():
    K, G = 6, 2; Q = _rot(K + G, 1)
    A = Q @ np.diag(np.linspace(1, 50, K + G)) @ Q.T; cstar = 100 * np.arange(K + G, dtype=float)
    S = _stub(A, cstar, K, G)
    S.gn(np.zeros(K + G), [None] * 3, 0)
    assert not S.gn_status['converged'] and S.gn_status['reason'] == 'no iterations run'
    S.gn(np.zeros(K + G), [None] * 3, 1)                       # one exact Newton step, then the limit
    assert not S.gn_status['converged'] and S.gn_status['stop'] == 'iterations'


def test_hook_path_stops_only_when_stable():
    """with a hook (the momentum update), a small decrement does not stop the fit until the hook reports stable."""
    K, G = 6, 2; Q = _rot(K + G, 2)
    A = Q @ np.diag(np.linspace(1, 50, K + G)) @ Q.T; cstar = np.arange(K + G, dtype=float)
    S = _stub(A, cstar, K, G); calls = []

    def hook(c, TR):
        calls.append(1); return TR, len(calls) >= 3
    S.gn(np.zeros(K + G), [None] * 3, 20, hook=hook)
    assert len(calls) == 3 and S.gn_status['converged'], (calls, S.gn_status)
    calls.clear()
    S.gn(np.zeros(K + G), [None] * 3, 2, hook=lambda c, TR: (calls.append(1) or TR, False))   # never stable
    assert not S.gn_status['converged'] and S.gn_status['stop'] == 'iterations'


def test_gn_check_direct():
    A = np.diag([1.0, 2.0, 3.0])
    assert gn_check(A, 0.5, 1.0, 2)['converged']
    assert not gn_check(A, -0.5, 1.0, 2)['converged']                  # negative decrement
    assert not gn_check(A, np.nan, 1.0, 2)['converged']
    assert not gn_check(A, 0.5, 1.0, 2, stop='iterations')['converged']
    assert not gn_check(A, 0.5, 1.0, 2, stop='no descent')['converged']
    for s in (1, -1):                                                  # the review's case: same verdict for +-3e-7
        assert not gn_check(_pair(4, 2, s * 3e-7), 0.5, 1.0, 2)['converged']                # a global pair
        st = gn_check(_pair(4, 0, s * 3e-7), 0.5, 1.0, 2)                                   # a field pair
        assert st['converged'] and st['n_floor_field'] == 1
    assert not gn_check(np.diag([1.0, 2.0, -3.0]), 0.5, 1.0, 2)['converged']   # a negative global curvature
    assert gn_check(np.diag([1e-8, 1e8, 1.0]), 0.1, 1.0, 2)['converged']   # Jacobi scaling: badly scaled PD stays PD
    assert gn_check(np.diag([1.0, 2.0]), 0.1, 1.0, 2)['schur_min_eig'] == np.inf   # no globals
