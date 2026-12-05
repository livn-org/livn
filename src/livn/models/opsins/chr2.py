import math
from collections.abc import Mapping

import jax.numpy as jnp

# ChR2(H134R), Williams et al. (2013)
CHR2_DEFAULTS: dict[str, float] = {
    "gmax": 4e-4,
    "EChR2": 0.0,
    "gamma": 0.1,
    "A": 10.6408,
    "B": -14.6408,
    "C": -42.7671,
    "wavelength": 470.0,
    "hc_J_m": 1.98645e-25,
    "wloss": 1.3,
    "sigma_retinal_m2": 12e-20,
    "tauChR2": 1.3,
    "temp": 22.0,
    "Q10_Gd1": 1.97,
    "Q10_Gd2": 1.77,
    "Q10_Gr": 2.56,
    "Q10_e12dark": 1.1,
    "Q10_e21dark": 1.95,
    "Q10_epsilon1": 1.46,
    "Q10_epsilon2": 2.77,
}

CHR2_INITIAL = (0.0, 0.0, 1.0, 0.0)  # O1, O2, C1, p


def _relaxed(z):
    """``(1 - exp(-z)) / z``, the fraction of ``z = rate * dt`` an exact decay moves per unit."""
    small = jnp.abs(z) < 1e-3
    safe = jnp.where(small, 1.0, z)
    return jnp.where(small, 1.0 - z / 2.0 + z * z / 6.0, -jnp.expm1(-safe) / safe)


def _softpart(u):
    """``logcosh(u) - |u|``."""
    return jnp.log1p(jnp.exp(-2.0 * jnp.abs(u))) - math.log(2.0)


def _mm3(A, B):
    return sum(A[..., :, k, None, :, :] * B[..., None, k, :, :, :] for k in range(3))


def _mv3(A, x):
    return sum(A[..., :, k, :, :] * x[..., None, k, :, :] for k in range(3))


def chr2_dark_recovery(V, P: Mapping[str, float], celsius: float):
    """Dark recovery rate ``Gr(V)`` (1/ms) from C2 to C1."""
    q = (celsius - P["temp"]) / 10.0
    return 0.0000434587 * jnp.exp(-0.0211539274 * V) * P["Q10_Gr"] ** q


def chr2_rates(V, irradiance, P: Mapping[str, float], celsius: float):
    """Williams (2013) ChR2H134R transition rates at membrane potential ``V`` (mV) and
    ``irradiance`` (mW/mm2)."""
    q = (celsius - P["temp"]) / 10.0
    e12dark = 0.011 * P["Q10_e12dark"] ** q
    e21dark = 0.008 * P["Q10_e21dark"] ** q
    epsilon1 = 0.8535 * P["Q10_epsilon1"] ** q
    epsilon2 = 0.14 * P["Q10_epsilon2"] ** q
    Gd1 = (0.075 + 0.043 * jnp.tanh(-(V + 20.0) / 20.0)) * P["Q10_Gd1"] ** q
    Gd2 = 0.05 * P["Q10_Gd2"] ** q
    Gr = chr2_dark_recovery(V, P, celsius)
    # log(1 + I/0.024) for I > 0 and 0 otherwise, without a branch
    logphi0 = jnp.log(1.0 + jnp.maximum(irradiance, 0.0) / 0.024)
    e12 = e12dark + 0.005 * logphi0
    e21 = e21dark + 0.004 * logphi0
    Ephoton = 1e9 * P["hc_J_m"] / P["wavelength"]
    F = 1000.0 * irradiance / Ephoton * P["sigma_retinal_m2"] / (P["wloss"] * 1000.0)
    return Gd1, Gd2, Gr, e12, e21, epsilon1 * F, epsilon2 * F


def chr2_s0_mean(i0, i1):
    """Exact step-mean of the ChR2 light switch ``S0`` over a linear irradiance ramp ``i0 -> i1``."""
    u0 = 120.0 * (100.0 * i0 - 0.1)
    u1 = 120.0 * (100.0 * i1 - 0.1)
    du = u1 - u0
    flat = jnp.abs(du) < 1e-2
    safe = jnp.where(flat, 1.0, du)
    same = jnp.sign(u0) == jnp.sign(u1)
    ramp = jnp.where(same, jnp.sign(u1), (jnp.abs(u1) - jnp.abs(u0)) / safe)
    mean = ramp + (_softpart(u1) - _softpart(u0)) / safe
    mid = jnp.tanh(0.5 * (u0 + u1))
    return 0.5 * (1.0 + jnp.where(flat, mid, mean))


def chr2_step_maps(
    V,
    irradiance,
    p,
    h: float,
    P: Mapping[str, float],
    celsius: float,
    *,
    squarings: int = 4,
):
    """Per-step 3x3 affine maps ``(Phi, psi)`` for ``(O1, O2, C1)`` over step ``h`` (ms)
    using scaling-and-squaring 4th-order ``expm``."""
    Gd1, Gd2, Gr, e12, e21, k1p, k2p = chr2_rates(V, irradiance, P, celsius)
    a1 = k1p * p
    a2 = k2p * p
    zero = jnp.zeros_like(V)
    e21 = e21 + zero
    X = h * jnp.stack(
        [
            jnp.stack([-(Gd1 + e12), e21, a1], -3),
            jnp.stack([e12 - a2, -(Gd2 + e21) - a2, -a2], -3),
            jnp.stack([Gd1 - Gr, -Gr, -a1 - Gr], -3),
        ],
        -4,
    )
    eye = jnp.eye(3, dtype=X.dtype)[:, :, None, None]
    scale = 2.0**squarings
    X = X / scale
    X2 = _mm3(X, X)
    Phi = eye + X + _mm3(X2, eye / 2.0 + X / 6.0 + X2 / 24.0)
    psi_vec = term = (h / scale) * jnp.stack([zero, a2, Gr], -3)
    for k in (2, 3, 4, 5):
        term = _mv3(X, term) / k
        psi_vec = psi_vec + term
    for _ in range(squarings):
        psi_vec = _mv3(Phi, psi_vec) + psi_vec
        Phi = _mm3(Phi, Phi)
    return Phi, psi_vec


def chr2_derivatives(
    states, V, irradiance, P: Mapping[str, float], celsius: float, dt=None
):
    """d(O1, O2, C1, p)/dt of ChR2H134R at membrane potential V (mV).

    With ``dt`` the two light-driven transitions (C1 -> O1, C2 -> O2)
    move what an exact decay over ``dt`` would (Rush-Larsen) so their
    rates grow with irradiance and would otherwise make the explicit
    step unstable in bright light. ``dt = 0`` is the plain rates.
    """
    O1, O2, C1, p = states
    Gd1, Gd2, Gr, e12, e21, k1p, k2p = chr2_rates(V, irradiance, P, celsius)
    S0 = 0.5 * (1.0 + jnp.tanh(120.0 * (100.0 * irradiance - 0.1)))
    k1 = k1p * p  # C1 -> O1
    k2 = k2p * p  # C2 -> O2
    if dt is not None:
        k1 = k1 * _relaxed(k1 * dt)
        k2 = k2 * _relaxed(k2 * dt)
    C2 = 1.0 - C1 - O1 - O2
    dO1 = -(Gd1 + e12) * O1 + e21 * O2 + k1 * C1
    dO2 = -(Gd2 + e21) * O2 + e12 * O1 + k2 * C2
    dC1 = -k1 * C1 + Gd1 * O1 + Gr * C2
    dp = (S0 - p) / P["tauChR2"]
    return jnp.stack([dO1, dO2, dC1, dp])


def chr2_current(states, V, gmax, P: Mapping[str, float]):
    """ChR2H134R current, outward positive, in ``gmax``'s unit times mV
    (S/cm2: mA/cm2; nS: pA)."""
    O1, O2 = states[0], states[1]
    Vs = jnp.where(jnp.abs(V) < 1e-6, jnp.where(V < 0, -1e-6, 1e-6), V)
    rectification = (P["A"] + P["B"] * jnp.exp(V / P["C"])) * (1.0 - P["EChR2"] / Vs)
    return gmax * rectification * (O1 + P["gamma"] * O2)
