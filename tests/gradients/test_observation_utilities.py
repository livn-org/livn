import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from scipy.stats import norm, poisson

from livn.optimization.data import leaky_step, leaky_sum, tm_resource, tm_step
from livn.optimization.distributions import (
    normal_log_prob,
    normal_sample,
    poisson_log_prob,
    poisson_sample,
)
from livn.optimization.fit import fit, select


def test_exact_count_density_support_and_integer_target_gradients():
    mean = jnp.array([0.0, 0.5, 2.0, 3.0])
    targets = jnp.array([0, 1, 2, 0])
    np.testing.assert_allclose(
        poisson_log_prob(mean, targets), poisson.logpmf(targets, mean), atol=2e-6
    )
    gradient = jax.jit(jax.grad(lambda value: poisson_log_prob(value, targets).sum()))(
        mean
    )
    np.testing.assert_allclose(gradient, [-1.0, 1.0, 0.0, -1.0])
    assert jnp.isneginf(poisson_log_prob(0.0, 1))
    assert jnp.isneginf(poisson_log_prob(1.0, 0.5))
    assert jnp.isneginf(poisson_log_prob(-1.0, 0))
    assert jnp.isneginf(poisson_log_prob(1.0, jnp.inf))
    np.testing.assert_array_equal(
        poisson_sample(mean, key=jax.random.key(1), sample_shape=(3,)),
        poisson_sample(mean, key=jax.random.key(1), sample_shape=(3,)),
    )


def test_normal_density_and_broadcast_sampling():
    means, variances, target = (
        jnp.array([0.0, 1.0]),
        jnp.array([1.0, 4.0]),
        jnp.array([0.3, 2.0]),
    )
    np.testing.assert_allclose(
        normal_log_prob(means, variances, target),
        norm.logpdf(target, means, np.sqrt(variances)),
        atol=1e-6,
    )
    assert jnp.isneginf(normal_log_prob(0.0, 0.0, 0.0))
    assert normal_sample(
        0.0, variances, key=jax.random.key(0), sample_shape=(3,)
    ).shape == (3, 2)


@pytest.mark.parametrize("resource", [False, True])
def test_streaming_filters_match_chunked_numpy_and_jax_and_differentiate_dt(resource):
    counts = np.array([1.0, 0.0, 2.0, 0.0], dtype=np.float32)
    sequence = (
        (lambda x, **kw: tm_resource(x, 0.2, 10.0, **kw))
        if resource
        else (lambda x, **kw: leaky_sum(x, 10.0, **kw))
    )
    initial = 1.0 if resource else 0.0
    expected = sequence(counts)
    state, first = sequence(jnp.asarray(counts[:2]), init=initial, return_state=True)
    final, second = sequence(jnp.asarray(counts[2:]), init=state, return_state=True)
    np.testing.assert_allclose(jnp.concatenate((first, second)), expected, rtol=1e-6)
    np.testing.assert_allclose(final, expected[-1], rtol=1e-6)

    def outcome(dt):
        step = (
            (lambda s, x: tm_step(s, x, 0.2, 10.0, dt))
            if resource
            else (lambda s, x: leaky_step(s, x, 10.0, dt))
        )
        state = jnp.array(initial)
        for value in counts:
            state = step(state, value)
        return state

    actual = jax.jit(jax.grad(outcome))(jnp.array(1.0))
    epsilon = 0.01
    numerical = (outcome(1.0 + epsilon) - outcome(1.0 - epsilon)) / (2 * epsilon)
    np.testing.assert_allclose(actual, numerical, rtol=2e-3, atol=1e-5)


def test_array_mask_excludes_buffers_from_adamw_without_changing_scalar_default():
    model = {"weight": jnp.array(2.0), "buffer": jnp.array(3.0), "physical": 4.0}
    mask = select(model, arrays_only=True, exclude=lambda m: m["buffer"])
    assert mask == {"weight": True, "buffer": False, "physical": False}
    result = fit(
        model,
        objective=lambda m: m["weight"] ** 2,
        params=mask,
        steps=2,
        optimizer=optax.adamw(0.1, weight_decay=0.5),
    )
    assert result.model["buffer"] == 3.0
    assert result.model["physical"] == 4.0
    assert result.model["weight"] != 2.0
    assert select(model)["physical"]
