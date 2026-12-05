import numpy as np
import pytest

pytest.importorskip("jax")

import jax
import jax.numpy as jnp

from livn.models.opsins.chr2 import (
    CHR2_DEFAULTS,
    CHR2_INITIAL,
    _mm3,
    _mv3,
    chr2_derivatives,
    chr2_s0_mean,
    chr2_step_maps,
)


def test_chr2_step_maps_match_ode_and_s0_mean_matches_quadrature():
    C, B, S, h = 60, 2, 3, 0.1
    V = jnp.full((C, B, S), -65.0, jnp.float32)
    irr = jnp.full((C, B, S), 5.0, jnp.float32)
    p_val = jnp.full((C, B, S), 0.8, jnp.float32)
    Phi, psi_vec = chr2_step_maps(V, irr, p_val, h, CHR2_DEFAULTS, 22.0)

    def compose(left, right):
        return _mm3(right[0], left[0]), _mv3(right[0], left[1]) + right[1]

    F, A = jax.lax.associative_scan(compose, (Phi, psi_vec), axis=0)
    g0 = jnp.broadcast_to(
        jnp.asarray(CHR2_INITIAL[:3], jnp.float32)[:, None, None], (3, B, S)
    )
    traj = np.asarray(_mv3(F, g0[None]) + A)

    st = jnp.asarray([*CHR2_INITIAL[:3], 0.8], jnp.float32)
    sub = 20
    dt = h / sub
    for _ in range(C * sub):
        d = chr2_derivatives(st, -65.0, 5.0, CHR2_DEFAULTS, 22.0)
        st = st.at[:3].add(dt * d[:3])
    np.testing.assert_allclose(traj[-1, :, 0, 0], np.asarray(st[:3]), atol=1e-4)

    # chr2_s0_mean matches midpoint quadrature of S0 over linear ramp
    i0 = jnp.asarray([0.0, 0.0, 0.5], jnp.float32)
    i1 = jnp.asarray([0.0, 0.01, 0.5], jnp.float32)
    got_s0 = np.asarray(chr2_s0_mean(i0, i1))
    ts = np.linspace(0.0, 1.0, 2000)[:, None]
    irrs = np.asarray(i0)[None, :] + ts * (np.asarray(i1) - np.asarray(i0))[None, :]
    ref_s0 = np.mean(0.5 * (1.0 + np.tanh(120.0 * (100.0 * irrs - 0.1))), axis=0)
    np.testing.assert_allclose(got_s0, ref_s0, atol=2e-3)
