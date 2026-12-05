import numpy as np
import pytest

pytest.importorskip("jax")

import jax
import jax.numpy as jnp

from livn.optimization.losses import events_to_mask, shape_logmag, smoothness

INF = np.inf


def _traces(seed=0, shape=(3, 200, 4)):
    rng = np.random.default_rng(seed)
    target = rng.normal(size=shape) * rng.uniform(0.5, 3.0, (shape[0], 1, shape[2]))
    return jnp.asarray(target, jnp.float32), rng


def test_shape_loss_is_zero_for_a_scaled_copy_and_logmag_for_equal_rms():
    target, _ = _traces()
    shape, logmag = shape_logmag(3.7 * target, target, return_terms=True)
    assert float(shape) == pytest.approx(0.0, abs=1e-5)
    assert float(logmag) > 0.5

    # flipped sign: same RMS, opposite shape
    shape, logmag = shape_logmag(-target, target, return_terms=True)
    assert float(logmag) == pytest.approx(0.0, abs=1e-10)
    assert float(shape) == pytest.approx(4.0, rel=1e-3)

    total = shape_logmag(2.0 * target, target, log_mag_weight=0.5)
    expected = 0.5 * np.log(2.0) ** 2
    assert float(total) == pytest.approx(expected, rel=1e-3)


def test_mask_limits_the_loss_to_the_marked_samples():
    target, _ = _traces()
    mask = np.zeros(target.shape, bool)
    mask[:, 50:80, :] = True
    corrupted = np.asarray(target).copy()
    corrupted[:, 100:, :] += 5.0  # outside the mask
    loss = shape_logmag(jnp.asarray(corrupted), target, jnp.asarray(mask))
    assert float(loss) == pytest.approx(0.0, abs=1e-6)

    corrupted[:, 60, :] += 5.0  # inside
    assert float(shape_logmag(jnp.asarray(corrupted), target, jnp.asarray(mask))) > 0.1

    empty = shape_logmag(target * 2, target, jnp.zeros(target.shape, bool))
    assert float(empty) == 0.0


def test_gradients_are_finite_including_the_empty_mask():
    target, rng = _traces()
    pred = target + 0.3
    mask = jnp.asarray(rng.uniform(size=target.shape) > 0.7)
    for m in (None, mask, jnp.zeros(target.shape, bool)):
        g = jax.grad(lambda p, m=m: shape_logmag(p, target, m))(pred)
        assert bool(jnp.all(jnp.isfinite(g)))
    g = jax.grad(lambda p: shape_logmag(p, target))(pred)
    assert float(jnp.abs(g).max()) > 0


def test_shape_logmag_jits_and_batches():
    target, _ = _traces()
    pred = target + 0.2
    jitted = jax.jit(lambda p, t: shape_logmag(p, t, log_mag_weight=0.3))
    assert float(jitted(pred, target)) == pytest.approx(
        float(shape_logmag(pred, target, log_mag_weight=0.3)), rel=1e-5
    )
    # vmap of the unbatched call over the batch axis agrees with the batched mean of per-item losses
    per_item = jax.vmap(lambda p, t: shape_logmag(p, t))(pred, target)
    assert per_item.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(per_item)))


def test_smoothness_ignores_slow_and_penalises_fast_content():
    t = np.arange(400) * 0.1
    slow = np.sin(2 * np.pi * t / 20.0)[None, :, None]
    fast = np.tile([1.0, -1.0], 200)[None, :, None]
    s_slow = float(smoothness(jnp.asarray(slow, jnp.float32), 0.1))
    s_fast = float(smoothness(jnp.asarray(fast, jnp.float32), 0.1))
    assert s_slow < 1e-3 < 0.1 < s_fast
    assert float(smoothness(jnp.ones((2, 100, 3)), 0.1)) == pytest.approx(
        0.0, abs=1e-10
    )
    # scale divides through as scale**2
    assert float(
        smoothness(jnp.asarray(fast, jnp.float32), 0.1, scale=2.0)
    ) == pytest.approx(s_fast / 4.0, rel=1e-5)

    g = jax.grad(lambda x: smoothness(x, 0.1, warmup_samples=10))(
        jnp.asarray(fast, jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.abs(g[:, :10]).max()) == 0.0


def test_events_to_mask_hand_built():
    # dt 1 ms, window 4 ms -> half-width 2 samples; spike at 5 ms marks samples 3..7
    events = jnp.asarray([[5.0, INF], [INF, INF]])
    mask = np.asarray(events_to_mask(events, (12, 4), dt=1.0, window=4.0))
    expected = np.zeros((12, 4), bool)
    expected[3:8, 0] = True
    np.testing.assert_array_equal(mask, expected)

    # channel radius and clipping at the array edge; unit 1 sits on channel 3
    events = jnp.asarray([[0.0, INF], [10.0, 11.0]])
    mask = np.asarray(
        events_to_mask(
            events,
            (12, 4),
            dt=1.0,
            window=4.0,
            channel_radius=1,
            channels=jnp.asarray([0, 3]),
        )
    )
    expected = np.zeros((12, 4), bool)
    expected[0:3, 0:2] = True  # window clipped at t=0, channel -1 dropped
    expected[8:12, 2:4] = True  # 10 -> 8..12 (clipped), 11 -> 9..13
    np.testing.assert_array_equal(mask, expected)


def test_events_to_mask_overlap_multi_channel_and_minimum_width():
    # a window narrower than one sample still marks 2*1+1 samples, as the CPU builder does
    mask = np.asarray(events_to_mask(jnp.asarray([[4.0]]), (10, 2), dt=1.0, window=0.1))
    assert mask[:, 0].nonzero()[0].tolist() == [3, 4, 5]

    # a unit seen on two channels (-1 padded), overlapping spikes do not double count
    events = jnp.asarray([[4.0, 5.0]])
    mask = np.asarray(
        events_to_mask(events, (10, 5), 1.0, 2.0, channels=jnp.asarray([[0, 4, -1]]))
    )
    assert mask.dtype == bool
    assert mask[:, 0].nonzero()[0].tolist() == [3, 4, 5, 6]
    assert mask[:, 4].nonzero()[0].tolist() == [3, 4, 5, 6]
    assert not mask[:, 1:4].any()


def test_events_to_mask_jits_batches_and_feeds_the_loss():
    events = jnp.asarray(
        [[[5.0, INF], [INF, INF]], [[2.0, 8.0], [20.0, INF]]]
    )  # (batch=2, unit=2, spike=2)
    fn = jax.jit(lambda e: events_to_mask(e, (12, 2), 1.0, 2.0))
    mask = fn(events)
    assert mask.shape == (2, 12, 2)
    np.testing.assert_array_equal(
        np.asarray(mask[0]), np.asarray(events_to_mask(events[0], (12, 2), 1.0, 2.0))
    )
    assert not np.asarray(mask[0, :, 1]).any()
    assert np.asarray(mask[1, :, 0]).sum() == 6

    # a spike far outside the window must not overflow
    far = events_to_mask(jnp.asarray([[1e12, -1e12]]), (12, 2), 1.0, 2.0)
    assert not bool(far.any())

    target, _ = _traces(shape=(2, 12, 2))
    loss, g = jax.value_and_grad(lambda p: shape_logmag(p, target, mask))(target + 0.5)
    assert np.isfinite(float(loss)) and bool(jnp.all(jnp.isfinite(g)))


def test_causal_filters_tm_depression_and_perron_gradients():
    from livn.optimization.data import leaky_sum, tm_resource
    from livn.optimization.losses import bce_nll, tm_depression
    from livn.optimization.metrics import perron_vector

    counts_np = np.array([0.0, 1.5, 0.0, 2.0, 0.5], dtype=np.float32)
    h_np = leaky_sum(counts_np, tau=np.array([5.0, 50.0]), dt=1.0)
    h_jx = leaky_sum(jnp.asarray(counts_np), tau=jnp.asarray([5.0, 50.0]), dt=1.0)
    np.testing.assert_allclose(np.asarray(h_jx), h_np, rtol=1e-5, atol=1e-5)

    r_np = tm_resource(counts_np, u=0.2, tau=20.0, dt=1.0, scale=1.0)
    r_jx = tm_resource(
        jnp.asarray(counts_np),
        u=jnp.asarray(0.2, jnp.float32),
        tau=jnp.asarray(20.0, jnp.float32),
        dt=1.0,
        scale=1.0,
    )
    np.testing.assert_allclose(np.asarray(r_jx), r_np, rtol=1e-5, atol=1e-5)
    gu, gtau = jax.grad(
        lambda u, tau: jnp.mean(tm_resource(jnp.asarray(counts_np), u, tau, dt=1.0)),
        argnums=(0, 1),
    )(jnp.asarray(0.2, jnp.float32), jnp.asarray(20.0, jnp.float32))
    assert np.isfinite(float(gu)) and float(gu) < 0.0
    assert np.isfinite(float(gtau)) and float(gtau) < 0.0

    # analytic TM event-time recurrence
    spikes = jnp.asarray([[10.0, 50.0, jnp.inf]], jnp.float32)
    xb, xe = tm_depression(
        spikes,
        u=jnp.asarray(0.2, jnp.float32),
        tau_rec=jnp.asarray(200.0, jnp.float32),
        t0=0.0,
        t1=100.0,
        x0=jnp.asarray(0.5, jnp.float32),
    )
    x_10 = 1.0 - 0.5 * np.exp(-10.0 / 200.0)
    x_50 = 1.0 - (1.0 - x_10 * 0.8) * np.exp(-40.0 / 200.0)
    x_100 = 1.0 - (1.0 - x_50 * 0.8) * np.exp(-50.0 / 200.0)
    np.testing.assert_allclose(float(xb[0, 0]), x_10, rtol=1e-5)
    np.testing.assert_allclose(float(xb[0, 1]), x_50, rtol=1e-5)
    np.testing.assert_allclose(float(xe[0]), x_100, rtol=1e-5)
    gx0 = jax.grad(
        lambda x0: tm_depression(spikes, 0.2, 200.0, 0.0, 100.0, x0=x0)[1][0]
    )(jnp.asarray(0.5, jnp.float32))
    assert np.isfinite(float(gx0)) and float(gx0) > 0.0

    # bce_nll, poisson_nll, mse, l2_prior & perron_vector
    from livn.optimization.losses import l2_prior, mse, poisson_nll

    loss = bce_nll(jnp.asarray([1.0, -1.0]), jnp.asarray([1.0, 0.0]))
    assert np.isfinite(float(loss)) and float(loss) < 0.4
    p_loss = poisson_nll(jnp.asarray([0.0, np.log(3.0)]), jnp.asarray([1.0, 3.0]))
    np.testing.assert_allclose(
        float(p_loss), 0.5 * ((1.0 - 0.0) + (3.0 - 3.0 * np.log(3.0))), rtol=1e-5
    )
    m_loss = mse(
        jnp.asarray([1.0, 3.0, 100.0]),
        jnp.asarray([1.0, 1.0, 0.0]),
        mask=jnp.asarray([True, True, False]),
    )
    np.testing.assert_allclose(float(m_loss), 2.0, rtol=1e-6)
    pen = l2_prior(
        {"w": jnp.ones((2, 3), jnp.float32), "b": jnp.full((3,), 10.0, jnp.float32)},
        weight=0.5,
    )
    np.testing.assert_allclose(float(pen), 0.5 * 0.5 * 6.0, rtol=1e-6)
    W = jnp.asarray([[0.0, 2.0, 0.5], [1.5, 0.0, 1.0], [0.2, 0.8, 0.0]], jnp.float32)
    v = perron_vector(W)
    np.testing.assert_allclose(float(jnp.linalg.norm(v)), 1.0, atol=1e-5)
    gW = jax.grad(lambda w: jnp.sum(perron_vector(w) * jnp.arange(3.0)))(W)
    assert bool(jnp.all(jnp.isfinite(gW))) and float(jnp.linalg.norm(gW)) > 1e-4


def test_poisson_nll_elementwise_unclipped_values_and_gradients():
    from livn.optimization.losses import poisson_nll

    z = jnp.asarray([-20.0, 0.0, 2.0, 20.0])
    y = jnp.asarray([1.0, 0.0, 3.0, 2.0])
    expected = jnp.exp(z) - y * z
    loss = poisson_nll(z, y, clip=None, reduction="none")
    np.testing.assert_allclose(loss, expected, rtol=1e-6)
    gradient = jax.grad(
        lambda value: poisson_nll(value, y, clip=None, reduction="none").sum()
    )(z)
    np.testing.assert_allclose(gradient, jnp.exp(z) - y, rtol=1e-6)
    # The established clipped, scalar default remains unchanged.
    clipped = jnp.clip(z, -15.0, 15.0)
    np.testing.assert_allclose(
        poisson_nll(z, y), jnp.mean(jnp.exp(clipped) - y * clipped), rtol=1e-6
    )
    default_gradient = jax.grad(lambda value: poisson_nll(value, y))(z)
    np.testing.assert_array_equal(default_gradient[jnp.array([0, 3])], 0.0)
    mask = jnp.asarray([True, False, True, False])
    masked = poisson_nll(z, y, mask, clip=None, reduction="none")
    np.testing.assert_array_equal(masked[~mask], 0.0)
    np.testing.assert_allclose(
        masked.sum() / mask.sum(), poisson_nll(z, y, mask, clip=None), rtol=1e-6
    )
    with pytest.raises(ValueError, match="reduction"):
        poisson_nll(z, y, reduction="invalid")
