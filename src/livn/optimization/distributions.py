from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln


class Moments(NamedTuple):
    """Marginal mean and variance."""

    mean: Any
    variance: Any


def poisson_log_prob(mean, targets):
    """Exact elementwise Poisson log probability, including log-factorials.

    Invalid counts or means give -inf. Integer targets are valid when taking
    derivatives with respect to the mean. Zero mean assigns mass only to zero.
    """
    mean = jnp.asarray(mean, dtype=jnp.result_type(mean, jnp.float32))
    targets = jnp.asarray(targets)
    valid = (targets >= 0) & (targets == jnp.floor(targets)) & jnp.isfinite(targets)
    counts = targets.astype(mean.dtype)
    positive = mean > 0
    value = (
        counts * jnp.log(jnp.where(positive, mean, 1.0)) - mean - gammaln(counts + 1)
    )
    support = valid & jnp.isfinite(mean) & (mean >= 0) & (positive | (counts == 0))
    return jnp.where(support, value, -jnp.inf)


def normal_log_prob(mean, variance, targets):
    """Exact elementwise Gaussian log density; nonpositive variance gives -inf."""
    mean, variance, targets = (
        jnp.asarray(mean),
        jnp.asarray(variance),
        jnp.asarray(targets),
    )
    valid = (variance > 0) & jnp.isfinite(variance)
    safe = jnp.where(valid, variance, 1.0)
    value = -0.5 * (jnp.log(2 * jnp.pi * safe) + (targets - mean) ** 2 / safe)
    return jnp.where(valid, value, -jnp.inf)


def poisson_sample(mean, *, key, sample_shape=()):
    """Draw independent counts with leading ``sample_shape`` axes."""
    mean = jnp.asarray(mean)
    return jax.random.poisson(key, mean, shape=(*sample_shape, *mean.shape))


def normal_sample(mean, variance, *, key, sample_shape=()):
    """Draw independent Gaussian observations, broadcasting mean and variance."""
    mean, variance = jnp.broadcast_arrays(mean, variance)
    dtype = jnp.result_type(mean, variance, jnp.float32)
    noise = jax.random.normal(key, (*sample_shape, *mean.shape), dtype=dtype)
    return mean + jnp.sqrt(variance) * noise
