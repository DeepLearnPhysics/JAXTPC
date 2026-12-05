"""Frame F of one drift volume and the transverse-frame helpers (one copy for calib and the closure).

Frame F (cm): x = distance from the anode (the simulator's local x_local = drift_direction (x_anode - x_global)),
y centred on the volume, z from the volume's low z edge: the box is [0, Lx] x [-Ly/2, Ly/2] x [0, Lz]. The simulator's
volume-local frame is F with z centred (``to_local``). Built from the volume's geometry in the detector config
(``volumes[i]['geometry']``: ``ranges`` in cm and ``drift_direction``), so no other placement is assumed.
"""
import numpy as np
import jax.numpy as jnp


class Frame:
    def __init__(self, geometry):
        (x0, x1), (y0, y1), (z0, z1) = (tuple(float(v) for v in r) for r in geometry['ranges'])
        dd = int(geometry['drift_direction'])
        if dd not in (-1, 1): raise ValueError(f'drift_direction must be -1 or +1, got {dd}')
        self.dd = dd
        self.x_anode = x1 if dd == 1 else x0          # x_local = dd (x_anode - x) >= 0 inside the volume
        self.yc, self.z0 = 0.5 * (y0 + y1), z0
        self.L = np.array([x1 - x0, y1 - y0, z1 - z0])
        self.lo = np.array([0., -self.L[1] / 2, 0.])
        self.hi = np.array([self.L[0], self.L[1] / 2, self.L[2]])
        self.mm_scale = np.array([-dd / 10., 0.1, 0.1])   # d(frame F, cm) / d(global, mm) per axis
        self.box_mm = (10 * np.array([x0, y0, z0]), 10 * np.array([x1, y1, z1]))   # the volume, global mm (lo, hi)

    def to_global_mm(self, r):
        """frame F (cm), (..., 3) -> simulator global (mm)."""
        r = np.asarray(r)
        return 10 * np.stack([self.x_anode - self.dd * r[..., 0], r[..., 1] + self.yc, r[..., 2] + self.z0], -1)

    def to_F(self, p_mm):
        """simulator global (mm), (..., 3) -> frame F (cm)."""
        p = np.asarray(p_mm) / 10
        return np.stack([self.dd * (self.x_anode - p[..., 0]), p[..., 1] - self.yc, p[..., 2] - self.z0], -1)

    def to_local(self, r):
        """frame F (cm) -> the simulator's volume-local frame (cm; y, z centred)."""
        return F_to_local(r, self.L)


def F_to_local(r, L):
    """frame F (cm) of a box of size L -> the simulator's volume-local frame: the same axes, z centred (F's z starts at the
    volume's low z edge). Placement-free: it holds for any volume."""
    return np.asarray(r) - np.array([0., 0., L[2] / 2])


def perp(u):
    """an orthonormal pair (e1, e2) perpendicular to the unit vector u (numpy, one vector)."""
    a = np.array([1., 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1., 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def perp_v(u):
    """perp for rows of u (n, 3)."""
    a = np.where((np.abs(u[:, 0]) < 0.9)[:, None], [1., 0, 0], [0, 1., 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(u, e1)


def perp_j(u):
    """perp in jnp (traceable), one vector."""
    a = jnp.where(jnp.abs(u[0]) < 0.9, jnp.array([1., 0, 0], u.dtype), jnp.array([0, 1., 0], u.dtype))
    e1 = jnp.cross(u, a); e1 = e1 / jnp.linalg.norm(e1)
    return e1, jnp.cross(u, e1)
