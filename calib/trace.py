"""Drift-line tracing: the displacement D = apparent - true of charge deposited at r.

An electron at r drifts along v = -mu(E) E to the anode (x = 0). With the drift line parametrised
by x (n Heun steps of h = x0 / n), the slope is s = E / Ex (dr/dx) and the time per unit x is
q = |s| / v(|E|). The apparent position is (v0 t, y_anode, z_anode), so

    Dx = v0 t - x0 = sum h (v0 q - 1),   Dy, Dz = transverse offset at the anode.

Only the deviation e = p - (nominal p) is accumulated (free of round-off growing with the step
count in float32). Guards (EX_MIN, EM_MIN, EM_MAX below): Ex >= 0.2 E0 in the slope and |E| in [0.2, 10] E0 for v
(lines that would turn back end on the field cage).

``field(p, want)`` returns (E (N,3), G, A): G = dE/dc (N,3,K) and A = dE/dr (N,3,3) when
``want`` asks for them (else None). With ``jac='r'`` the trace also returns dD/dr0 (N,3,3), with
``jac='full'`` also dD/dc (N,3,K): exact derivatives of the discrete Heun map (forward
sensitivities; h = x0/n depends on the start, dh/dr0 = e_x / n).
"""
import jax
import jax.numpy as jnp

from calib.drift import drift_velocity


def _mm(A, S):                       # per-point 3x3 @ (3, K) as broadcast sums: XLA fuses them elementwise
    return A[:, :, 0, None] * S[:, None, 0] + A[:, :, 1, None] * S[:, None, 1] + A[:, :, 2, None] * S[:, None, 2]


def _vm(q, S):                       # per-point (3,) @ (3, K)
    return q[:, 0, None] * S[:, 0] + q[:, 1, None] * S[:, 1] + q[:, 2, None] * S[:, 2]


# Guards of the trace (relative to the nominal field E0), not physics: a field that turns back toward the cathode
# (Ex -> 0) or a far-from-nominal |E| happens only where a fit is unconstrained (a corner of the box) or along a line that
# ends on the field cage. There the slope's Ex is held at EX_MIN E0 and the velocity's |E| clipped to [EM_MIN, EM_MAX] E0
# (the velocity, and its derivative, then constant); inside the bounds the trace is exact.
EX_MIN, EM_MIN, EM_MAX = 0.2, 0.2, 10.


def slope(E, G, A, E0, T_K, jac):
    """s, q and (jac) their derivatives through E: ds/dr, ds/dc, dq/dr, dq/dc."""
    Exr = E[:, 0]
    Ex = jnp.maximum(Exr, EX_MIN * E0)
    s = E / Ex[:, None]
    Emr = jnp.linalg.norm(E, axis=1)
    Em = jnp.clip(Emr, EM_MIN * E0, EM_MAX * E0)
    v = drift_velocity(Em, T_K)
    sn = jnp.linalg.norm(s, axis=1)
    q = sn / v
    if not jac:
        return s, q, None, None, None, None
    okx = (Exr > EX_MIN * E0).astype(E.dtype)
    dsdE = (jnp.eye(3)[None] - okx[:, None, None] * s[:, :, None] * jnp.eye(3)[0][None, None, :]) / Ex[:, None, None]
    vp = jax.vmap(jax.grad(lambda e: drift_velocity(e, T_K)))(Em) * ((Emr > EM_MIN * E0) & (Emr < EM_MAX * E0)).astype(E.dtype)
    dqdE = _vm(s / sn[:, None], dsdE) / v[:, None] - (sn * vp / v ** 2)[:, None] * E / jnp.maximum(Emr, 1e-6)[:, None]
    sr, qr = _mm(dsdE, A), _vm(dqdE, A)
    sc = _mm(dsdE, G) if G is not None else None
    qc = _vm(dqdE, G) if G is not None else None
    return s, q, sr, sc, qr, qc


def trace(field, P, steps, E0, T_K, jac=None, side=None, remat=False):
    """D (N, 3) of start points P (N, 3); plus dD/dc (jac 'full'), dD/dr0 (jac 'r' or 'full').
    E0: nominal field (V/cm), T_K: argon temperature (K; calib.drift.drift_velocity).

    remat: recompute each step in reverse mode (for gradients of the outputs w.r.t. the field).
    side: (lo, hi) of the box: also return ok (N,), True where the drift line stays inside the
    side faces (y, z) all the way to the anode (a line that leaves ends on the field cage).
    Returns (D, Jc, Jr, ok) with None for what was not asked.
    """
    v0 = drift_velocity(E0, T_K)
    x0 = P[:, 0]
    h = x0 / steps
    N = P.shape[0]
    want = jac
    exv = jnp.eye(3, dtype=P.dtype)[0]
    ex = exv / steps                                          # dh/dr0
    inside = (lambda q: jnp.all((q[:, 1:] >= side[0][1:]) & (q[:, 1:] <= side[1][1:]), 1)) if side else None

    def step(carry, k):
        e, Dx, S, T, R, Tr, ok = carry
        p = P + e - (k * h)[:, None] * exv
        s1, q1, sr1, sc1, qr1, qc1 = slope(*field(p, want), E0, T_K, jac)
        p1 = p - h[:, None] * s1
        s2, q2, sr2, sc2, qr2, qc2 = slope(*field(p1, want), E0, T_K, jac)
        if side:
            ok = ok & inside(p) & inside(p1)
        en = e - h[:, None] * (0.5 * (s1 + s2) - exv)
        Dxn = Dx + h * (v0 * 0.5 * (q1 + q2) - 1.)
        if jac == 'full':
            dS1 = _mm(sr1, S) + sc1
            S1 = S - h[:, None, None] * dS1
            dS2 = _mm(sr2, S1) + sc2
            T = T + h[:, None] * 0.5 * (_vm(qr1, S) + qc1 + _vm(qr2, S1) + qc2)
            S = S - h[:, None, None] * 0.5 * (dS1 + dS2)
        if jac:
            dR1 = _mm(sr1, R)
            R1 = R - h[:, None, None] * dR1 - s1[:, :, None] * ex[None, None, :]
            dR2 = _mm(sr2, R1)
            Tr = Tr + h[:, None] * 0.5 * (_vm(qr1, R) + _vm(qr2, R1)) + 0.5 * (q1 + q2)[:, None] * ex[None]
            R = R - h[:, None, None] * 0.5 * (dR1 + dR2) - 0.5 * (s1 + s2)[:, :, None] * ex[None, None, :]
        return (en, Dxn, S, T, R, Tr, ok), None

    K = 0
    if jac == 'full':
        K = field(P[:1], 'full')[1].shape[-1]
    init = (jnp.zeros_like(P), jnp.zeros(N, P.dtype), jnp.zeros((N, 3, K), P.dtype), jnp.zeros((N, K), P.dtype),
            jnp.broadcast_to(jnp.eye(3, dtype=P.dtype), (N, 3, 3)), jnp.zeros((N, 3), P.dtype), jnp.ones(N, bool))
    (e, Dx, S, T, R, Tr, ok), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, init, jnp.arange(steps, dtype=P.dtype))
    D = jnp.stack([Dx, e[:, 1], e[:, 2]], 1)
    if side:
        ok = ok & inside(P + e - x0[:, None] * exv)
    Jc = jnp.concatenate([v0 * T[:, None], S[:, 1:]], 1) if jac == 'full' else None
    Jr = jnp.concatenate([v0 * Tr[:, None] - jnp.eye(3)[0][None, None], R[:, 1:] - jnp.eye(3)[None, 1:]], 1) if jac else None
    return D, Jc, Jr, (ok if side else None)
