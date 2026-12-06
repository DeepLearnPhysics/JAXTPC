"""Field model of the calibration: a potential, zero on the six faces, traced to the anode.

    phi(r) = sum_k c_k phi_k(r),  E = E0 x^ - grad phi,  D(c, r) = calib.trace of E

phi_k = B(u,v,w) P_a(u) P_b(v) P_c(w), a+b+c <= deg, with u,v,w in [-1,1] over the box and
B = (1-u^2)(1-v^2)(1-w^2), so phi = 0 on the faces (the Dirichlet condition of grounded
electrodes). Legendre, not monomials, so high degree stays well conditioned. The basis is ordered
by total degree: a degree-d fit is the first K(d) coefficients of a higher-degree one.

E (and its c and r derivatives) is analytic; D and dD/dc are exact for the discrete trace.
Frame F (cm): x from the anode in [0, LX], y in [-LY/2, LY/2], z in [0, LZ].
"""
import numpy as np
import jax
import jax.numpy as jnp

from calib.trace import trace


def n_coef(deg):
    return (deg + 1) * (deg + 2) * (deg + 3) // 6


class PotModel:
    def __init__(self, deg, box, *, E0, T, steps=256):
        """box: (LX, LY, LZ) cm (frame F); E0: nominal field (V/cm); T: argon temperature (K) of the drift velocity."""
        LX, LY, LZ = box
        self.deg, self.steps, self.E0, self.T = deg, steps, E0, T
        self.lo = np.array([0., -LY / 2, 0.]); self.L = np.array([LX, LY, LZ]); self.hi = self.lo + self.L
        self.trip = [(a, b, c) for t in range(deg + 1) for a in range(t + 1) for b in range(t + 1 - a) for c in [t - a - b]]
        self.K = len(self.trip)
        ia, ib, ic = (np.array([t[i] for t in self.trip]) for i in range(3))
        lo, L = self.lo, self.L
        sc = jnp.asarray(2 / L)

        def factors(t):                                     # f_k = (1 - t^2) P_k(t) and its first two derivatives
            P, P1, P2 = [jnp.ones_like(t), t], [jnp.zeros_like(t), jnp.ones_like(t)], [jnp.zeros_like(t)] * 2
            for k in range(1, deg):
                P.append(((2 * k + 1) * t * P[k] - k * P[k - 1]) / (k + 1))
                P1.append(P1[k - 1] + (2 * k + 1) * P[k]); P2.append(P2[k - 1] + (2 * k + 1) * P1[k])
            P, P1, P2 = (jnp.stack(x[:deg + 1], -1) for x in (P, P1, P2))
            b = (1 - t * t)[:, None]; tt = t[:, None]
            return b * P, b * P1 - 2 * tt * P, b * P2 - 4 * tt * P1 - 2 * P

        def local(P, c):                                    # E (N,3), dE/dc (N,3,K), dE/dr (N,3,3)
            w = 2 * (P - lo) / L - 1
            F = [factors(w[:, i]) for i in range(3)]        # per axis (f, f', f''), each (N, deg+1)
            idx = (ia, ib, ic)
            g = [[F[i][d][:, idx[i]] for d in range(3)] for i in range(3)]
            d1 = [sc[0] * g[0][1] * g[1][0] * g[2][0], sc[1] * g[0][0] * g[1][1] * g[2][0], sc[2] * g[0][0] * g[1][0] * g[2][1]]
            G = -jnp.stack(d1, 1)

            def hc(i, j):                                   # -sum_k c_k d2 phi_k / dr_i dr_j
                t = [g[a][2 if a == i else 0] for a in range(3)] if i == j else \
                    [g[a][1 if a in (i, j) else 0] for a in range(3)]
                return -sc[i] * sc[j] * ((t[0] * t[1] * t[2]) @ c)
            H = {(i, j): hc(i, j) for i in range(3) for j in range(i, 3)}
            A = jnp.stack([jnp.stack([H[min(i, j), max(i, j)] for j in range(3)], -1) for i in range(3)], 1)
            E = E0 * jnp.eye(3, dtype=P.dtype)[0] + jnp.einsum('nak,k->na', G, c)
            return E, G, A

        tr = lambda c, P, jac: trace(lambda p, _w: local(p, c), P, steps, E0, T, jac=jac)[:3]
        self._tj = jax.jit(lambda c, P: tr(c, P, 'full'))
        self._tr = jax.jit(lambda c, P: tr(c, P, 'r'))
        self._tn = jax.jit(lambda c, P: tr(c, P, None))
        self._loc = jax.jit(local)
        # d/dc sum_n <W_n, dD/dr(c, P_n)>: the field gradient of a function of the trace's dD/dr (reverse mode, remat)
        self._jrv = jax.jit(lambda c, P, W: jax.grad(lambda c_: jnp.sum(
            trace(lambda p, _w: local(p, c_), P, steps, E0, T, jac='r', remat=True)[2] * W))(c))

        def field(c, P):                                    # E (N, 3) at P and dE/dc (N, 3, K) (E is linear in c)
            E, G, _ = local(P, c)
            return E, G
        self._field = jax.jit(field)
        self._scat = jax.jit(lambda o, r, ix: o.at[ix].set(r, mode='drop'), donate_argnums=0)

    def _run(self, f, c, P, chunk):
        P = np.asarray(P, np.float32); n = len(P); outs = None
        cj = jnp.asarray(c, jnp.float32)
        for c0 in range(0, n, chunk):
            Pc = P[c0:c0 + chunk]; m = len(Pc)
            nb = 1 << max(6, int(np.ceil(np.log2(m))))      # pad to a power of two: few compilations
            res = f(cj, jnp.asarray(np.concatenate([Pc, np.repeat(Pc[-1:], nb - m, 0)])))
            if outs is None:
                outs = [None if r is None else np.empty((n,) + r.shape[1:], np.float32) for r in res]
            for o, r in zip(outs, res):
                if o is not None: o[c0:c0 + m] = np.asarray(r)[:m]
        return outs

    def D(self, c, P, chunk=4096):
        return self._run(self._tn, c, P, chunk)[0]

    def DJr(self, c, P, chunk=4096):
        """D (N, 3), dD/dr (N, 3, 3)."""
        out = self._run(self._tr, c, P, chunk)
        return out[0], out[2]

    def DJ(self, c, P, chunk=1024):
        """D (N, 3), dD/dc (N, 3, K), dD/dr (N, 3, 3)."""
        return self._run(self._tj, c, P, chunk)

    def E(self, c, P, chunk=4096):
        return np.concatenate([np.asarray(self._loc(jnp.asarray(P[c0:c0 + chunk], jnp.float32), jnp.asarray(c, jnp.float32))[0])
                               for c0 in range(0, len(P), chunk)])

    def efield_cols(self, P, chunk=4096):
        """dE/dc (N, 3, K) at P (E is linear in c)."""
        z = jnp.zeros(self.K, jnp.float32)
        return np.concatenate([np.asarray(self._loc(jnp.asarray(P[c0:c0 + chunk], jnp.float32), z)[1])
                               for c0 in range(0, len(P), chunk)])

    def trace_into(self, c, Q, idx, outs, jc, chunk=4096):
        """Device tracer for stage 2: points Q (m, 3) (device float32) -> scatter D, dD/dr, the field E at Q
        (and dD/dc, dE/dc if jc) into the flat device buffers
        outs = [D (M,3), Jr (M,3,3), E (M,3), Jc (M,3,K) or None, Ec (M,3,K) or None] at rows idx (m,),
        in place (donated). Fixed chunk shape: one compilation; padding rows are dropped."""
        f = self._tj if jc else self._tr; m = Q.shape[0]; M = outs[0].shape[0]
        cj = jnp.asarray(c, Q.dtype)
        for c0 in range(0, m, chunk):
            q = Q[c0:c0 + chunk]; ix = idx[c0:c0 + chunk]; k = q.shape[0]
            if k < chunk:
                q = jnp.concatenate([q, jnp.repeat(q[-1:], chunk - k, 0)])
                ix = np.concatenate([ix, np.full(chunk - k, M)])          # out of range: dropped
            D, Jc, Jr = f(cj, q); ixj = jnp.asarray(ix); E, Ec = self._field(cj, q)
            outs[0] = self._scat(outs[0], D, ixj); outs[1] = self._scat(outs[1], Jr, ixj); outs[2] = self._scat(outs[2], E, ixj)
            if jc: outs[3] = self._scat(outs[3], Jc, ixj); outs[4] = self._scat(outs[4], Ec, ixj)
        return outs

    def jr_vjp(self, c, Q, W, chunk=2048):
        """sum_n <W_n, dJr_n/dc> (K,) for device points Q (m, 3) and cotangents W (m, 3, 3) (fixed chunk shape)."""
        cj = jnp.asarray(c, Q.dtype); g = jnp.zeros(self.K, Q.dtype); m = Q.shape[0]
        for c0 in range(0, m, chunk):
            q, w = Q[c0:c0 + chunk], W[c0:c0 + chunk]; k = q.shape[0]
            if k < chunk:
                q = jnp.concatenate([q, jnp.repeat(q[-1:], chunk - k, 0)]); w = jnp.concatenate([w, jnp.zeros((chunk - k, 3, 3), w.dtype)])
            g = g + self._jrv(cj, q, w)
        return g

    def fit_D(self, Dt, P, c0=None, iters=4, log=print):
        """Least-squares projection of a displacement field Dt (N, 3) at points P onto the model:
        Gauss-Newton, each step halved until the sum of squares decreases."""
        c = np.zeros(self.K) if c0 is None else np.array(c0, float)
        D = self.D(c, P); ss = float(np.sum((Dt - D) ** 2))
        for it in range(iters):
            J = self.DJ(c, P)[1]
            dc = np.linalg.lstsq(J.reshape(-1, self.K), (Dt - D).ravel(), rcond=None)[0]
            for _h in range(12):
                D2 = self.D(c + dc, P); ss2 = float(np.sum((Dt - D2) ** 2))
                if np.isfinite(ss2) and ss2 <= ss: break
                dc = dc / 2
            else:
                log(f'  [fit_D] it {it}: no decrease; stopping'); break
            c, D, ss = c + dc, D2, ss2
            log(f'  [fit_D] it {it}: |r| p68 {10 * np.percentile(np.linalg.norm(Dt - D, axis=1), 68):.3f} mm'
                + (f' (step x{0.5 ** _h:g})' if _h else ''))
        return c

    def fit_E(self, Et, P, sd=0.1):
        """Linear least squares of a field Et (N, 3) V/cm at P (E is linear in c): a start for fit_D."""
        A = self.efield_cols(P).reshape(-1, self.K).astype(np.float64) / sd
        r = (np.asarray(Et, float) - [self.E0, 0., 0.]).reshape(-1) / sd
        return np.linalg.solve(A.T @ A, A.T @ r)
