"""Physical SCE truth for closure tests: Poisson E of a space-charge density, traced drift lines.

    nabla^2 phi = -rho,  phi = 0 on all six faces (grounded anode, cathode, field cage),
    E = E0 x^ - grad phi,  D = drift lines of E traced to the anode (calib/trace.py).

``make_field`` solves Poisson on an h-cm grid (DST-I, exact for the discrete Laplacian) for the
textbook density rho ~ x / LX (ions pile up toward the cathode) and writes E. ``Truth`` reads it
as a C2 cubic B-spline and traces D through it in JAX.

Frame F (cm): x from the anode in [0, LX], y in [-LY/2, LY/2], z in [0, LZ].
"""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.fft import dstn, idstn
from scipy.ndimage import spline_filter

from calib.trace import trace
from calib.drift import drift_velocity

# Normalisation of the textbook density: the maximum space-charge potential, in volts, of the
# original closure truth (61^3 solve), kept so existing datasets stay valid.
PHI_MAX_V = 3432.1171448686455


def make_field(path, *, box, E0, h=1.25, phi_max=PHI_MAX_V, rho=None, bc=None):
    """Solve for a truth on an h-cm grid over ``box`` (LX, LY, LZ cm) at nominal field E0 (V/cm) and save
    E (3, nx, ny, nz) V/cm, h, n, E0.

    rho(x, y, z) -> space-charge density (any units; the solution is scaled so its maximum potential
    is phi_max volts); default the textbook x / LX. bc(x, y, z) -> potential (volts, unscaled) on the
    faces, e.g. a field-cage fault; default 0 (ideal electrodes). Coordinates in frame F (cm)."""
    L = np.asarray(box, float)
    n = [int(round(Li / h)) + 1 for Li in L]
    ax = [np.linspace(0, Li, ni) for Li, ni in zip(L, n)]
    hh = [a[1] - a[0] for a in ax]
    k = [np.arange(1, m - 1) for m in n]
    lam = [(2 - 2 * np.cos(np.pi * kk / (m - 1))) / hk ** 2 for kk, m, hk in zip(k, n, hh)]
    den = lam[0][:, None, None] + lam[1][None, :, None] + lam[2][None, None, :]
    X, Y, Z = np.meshgrid(ax[0], ax[1] - L[1] / 2, ax[2], indexing='ij', sparse=True)
    solve = lambda f: idstn(dstn(f, type=1, workers=-1) / den, type=1, workers=-1)   # (-lap)^-1, zero faces
    r = np.broadcast_to(X / L[0], n) if rho is None else np.broadcast_to(rho(X, Y, Z), n)
    phi = np.zeros(n)
    phi[1:-1, 1:-1, 1:-1] = solve(np.ascontiguousarray(r[1:-1, 1:-1, 1:-1], np.float64))
    phi *= phi_max / phi.max()
    if bc is not None:                                 # harmonic part: boundary values moved to the interior rhs
        g = np.zeros(n); g[...] = bc(X, Y, Z)
        g[1:-1, 1:-1, 1:-1] = 0.
        rhs = np.zeros([m - 2 for m in n])
        rhs[0] += g[0, 1:-1, 1:-1] / hh[0] ** 2; rhs[-1] += g[-1, 1:-1, 1:-1] / hh[0] ** 2
        rhs[:, 0] += g[1:-1, 0, 1:-1] / hh[1] ** 2; rhs[:, -1] += g[1:-1, -1, 1:-1] / hh[1] ** 2
        rhs[:, :, 0] += g[1:-1, 1:-1, 0] / hh[2] ** 2; rhs[:, :, -1] += g[1:-1, 1:-1, -1] / hh[2] ** 2
        g[1:-1, 1:-1, 1:-1] = solve(rhs)
        phi += g
    E = -np.stack(np.gradient(phi, *ax, edge_order=2), 0)
    E[0] += E0
    np.savez(path, E=E.astype(np.float32), h=np.array(hh), n=np.array(n), E0=np.float64(E0))
    return path


class Truth:
    """D(r), |E|(r) of a gridded truth field (``make_field`` output), on the JAX default device."""

    def __init__(self, path, box, *, E0, T, steps=256, chunk=2048):
        """box: (LX, LY, LZ) cm of the field's grid; E0: nominal field (V/cm), the one the field was made at (checked
        against the file's E0 where it records one); T: argon temperature (K) of the drift velocity."""
        LX, LY, LZ = box
        z = np.load(path)
        if 'E0' in z and float(z['E0']) != float(E0):
            raise ValueError(f'{path}: truth made at E0 = {float(z["E0"])} V/cm, not {E0}')
        h = np.asarray(z['h'], float)
        span = (np.asarray(z['n']) - 1) * h
        if not np.allclose(span, box, rtol=1e-9, atol=1e-9):
            raise ValueError(f'{path}: grid spans {span.tolist()} cm, not the box {list(box)}')
        self.lo = np.array([0., -LY / 2, 0.]); self.hi = np.array([LX, LY / 2, LZ])
        self.steps, self.chunk, self.v0 = steps, chunk, float(drift_velocity(E0, T))
        co = [spline_filter(np.asarray(z['E'][c], np.float64), order=3, mode='mirror') for c in range(3)]
        CE = jnp.asarray(np.stack([np.pad(c, 2, mode='reflect') for c in co], -1), jnp.float32)
        del co
        org, lo, hi = self.lo, jnp.asarray(self.lo, jnp.float32), jnp.asarray(self.hi, jnp.float32)
        o4 = jnp.arange(4)

        def w4(t):                                            # cubic B-spline weights, t in [0, 1)
            return jnp.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6.

        def base(c):                                          # grid coordinate -> index of tap 0 (padded), weights
            i = jnp.floor(c)
            return i.astype(jnp.int32) + 1, w4(c - i)

        def E(q):                                             # (M, 3) -> (M, 3); outside the box: the face value
            q = jnp.clip(q, lo, hi)
            (ix, wx), (iy, wy), (iz, wz) = (base((q[:, a] - org[a]) / h[a]) for a in range(3))
            g = CE[(ix[:, None] + o4)[:, :, None, None], (iy[:, None] + o4)[:, None, :, None], (iz[:, None] + o4)[:, None, None, :]]
            return jnp.einsum('mabcf,ma,mb,mc->mf', g, wx, wy, wz)

        self._E = jax.jit(E)
        self._emag = jax.jit(lambda q: jnp.linalg.norm(E(q), axis=1))
        self._D = jax.jit(lambda q: trace(lambda p, _w: (E(p), None, None), q, steps, E0, T, side=(lo, hi))[::3])

    def _run(self, f, P):
        P = np.asarray(P, np.float32); out = []
        for c0 in range(0, len(P), self.chunk):
            Pc = P[c0:c0 + self.chunk]; m = len(Pc)
            if m < self.chunk:                                # one shape: one compilation
                Pc = np.concatenate([Pc, np.repeat(Pc[-1:], self.chunk - m, 0)])
            r = f(jnp.asarray(Pc))
            out.append(tuple(np.asarray(x)[:m] for x in r) if isinstance(r, tuple) else np.asarray(r)[:m])
        if isinstance(out[0], tuple):
            return tuple(np.concatenate([o[i] for o in out]) for i in range(len(out[0])))
        return np.concatenate(out)

    def E(self, P):
        return self._run(self._E, P).astype(np.float64)

    def emag(self, P):
        return self._run(self._emag, P).astype(np.float64)

    def Dok(self, P):
        """D (N, 3) cm and ok (N,): the drift line reaches the anode inside the side faces."""
        D, ok = self._run(self._D, P)
        return D.astype(np.float64), ok

    def D(self, P):
        return self.Dok(P)[0]
