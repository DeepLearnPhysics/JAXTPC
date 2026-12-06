"""Electron drift velocity in liquid argon, as LArSoft's DetectorPropertiesStandard::DriftVelocity
(lardataalg, Walkowiak model, ICARUS parameter set) up to 619 V/cm.

Below xFit(T) (~94 V/cm at 87.2 K) the velocity is linear in E (slope uFit(T)); above it the ICARUS
fit of Walkowiak's form. LArSoft blends to the Walkowiak parameter set over 619 - 699 V/cm and uses
it above; that range is not implemented here and raises no error (the ICARUS fit is used).
"""
import jax.numpy as jnp

# ICARUS parameter set (LArSoft P1..P6, T0)
_P1, _P2, _P3, _P4, _P5, _P6, _T0 = -0.04640, 0.01712, 1.88125, 0.99408, 0.01172, 4.20214, 105.749


def drift_velocity(E_Vcm, T):
    """Drift velocity (cm/us) at field magnitude E (V/cm) and temperature T (K). Differentiable;
    0 where E <= 0. Valid up to 619 V/cm (see the module docstring)."""
    E = jnp.asarray(E_Vcm) / 1000.0                                    # kV/cm
    ts = T - 87.203
    x_fit = 0.0938163 - 0.0052563 * ts - 0.0001470 * ts ** 2           # kV/cm
    u_fit = 5.18406 + 0.01448 * ts - 0.003497 * ts ** 2 - 0.000516 * ts ** 3
    Es = jnp.where(E > 0, E, 1.0)
    icarus = ((_P1 * (T - _T0) + 1.0) * (_P3 * Es * jnp.log(1.0 + _P4 / Es) + _P5 * Es ** _P6)
              + _P2 * (T - _T0))
    vd_mm_us = jnp.where(E < x_fit, E * u_fit, icarus)
    return jnp.where(E > 0, vd_mm_us / 10.0, 0.0)
