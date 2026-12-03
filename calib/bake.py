"""Bake a fitted field into a simulator SCE map (tools/sce.py), plus the reconstruction inverse.

    D(r)    traced displacement of a deposit at true r (apparent - true)        -> map 'D'
    E(r)    drift field at r                                                       -> map 'E'
    Dinv(a) correction at apparent a: true = a + Dinv(a) (solves a = r + D(r))    -> map 'Dinv'

on a regular grid of spacing ``h`` cm over the box, in the simulator's volume-local frame (x from
the anode, y and z centred): frame F shifted by LZ/2 in z. ``check`` measures the trilinear
interpolation error of the baked map against the exact model at random points.
"""
import numpy as np

from tools import sce as SCE
from tools.efield_distortions import interpolate_map_3d
from calib.drift import drift_velocity


def grid_points(model, h):
    n = [int(np.ceil(L / h)) + 1 for L in model.L]
    ax = [np.linspace(lo, hi, m) for lo, hi, m in zip(model.lo, model.hi, n)]
    P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    return P, n, np.array([a[1] - a[0] for a in ax])


def bake(model, c, path, h=2.5, inverse=True, iters=4, log=print):
    """Write the map of field c (model: calib.potential.PotModel) to path (.npz). Returns path."""
    P, n, step = grid_points(model, h)
    D = model.D(c, P)
    E = model.E(c, P)
    extra = {}
    if inverse:                                        # solve r + D(r) = a by Newton (start r = a - D(a))
        r = P - D
        for it in range(iters):
            Dr, Jr = model.DJr(c, r)
            res = r + Dr - P
            r = r - np.linalg.solve(np.eye(3)[None] + Jr, res[..., None])[..., 0]
            log(f'  [bake] inverse it {it}: max |r + D(r) - a| {10 * np.abs(res).max():.4f} mm')
        extra['Dinv'] = np.moveaxis((r - P).reshape(*n, 3), -1, 0).astype(np.float32)
    lo = model.lo - np.array([0., 0., model.L[2] / 2])            # frame F -> local (z centred)
    SCE.save_map(path, D=np.moveaxis(D.reshape(*n, 3), -1, 0), E=np.moveaxis(E.reshape(*n, 3), -1, 0),
                 lo=lo, step=step, v0=float(drift_velocity(model.E0, model.T)), **extra)
    log(f'  [bake] {path}: grid {n} at {step.round(3).tolist()} cm')
    return path


def check(model, c, path, n=20000, seed=0):
    """Interpolation error of the baked map vs the exact model at uniform random points:
    {'D': |dD| mm (p68, max), 'E': |dE| V/cm (p68, max)}."""
    import jax.numpy as jnp
    z = np.load(path)
    m = {k: jnp.asarray(z[k], jnp.float32) for k in SCE.MAP_KEYS}
    rng = np.random.RandomState(seed)
    P = model.lo + rng.uniform(size=(n, 3)) * model.L
    loc = jnp.asarray(P - [0., 0., model.L[2] / 2], jnp.float32)
    Dm = np.asarray(interpolate_map_3d(loc, m['D'], m['lo'], m['step']))
    Em = np.asarray(interpolate_map_3d(loc, m['E'], m['lo'], m['step']))
    eD = 10 * np.linalg.norm(Dm - model.D(c, P), axis=1)
    eE = np.linalg.norm(Em - model.E(c, P), axis=1)
    return {'D': (float(np.percentile(eD, 68)), float(eD.max())), 'E': (float(np.percentile(eE, 68)), float(eE.max()))}
