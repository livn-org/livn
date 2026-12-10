"""Training-only empirical marginal baselines."""

import equinox as eqx
import jax
import jax.numpy as jnp

from livn.optimization.distributions import (
    Moments,
    normal_log_prob,
    normal_sample,
    poisson_log_prob,
    poisson_sample,
)


class EmpiricalNull(eqx.Module):
    mean: jax.Array
    variance: jax.Array
    observation_kind: str = eqx.field(static=True)
    conditional_independent: bool = eqx.field(static=True, default=True)

    def __init__(self, mean, variance=None, observation_kind="count"):
        if observation_kind not in ("count", "continuous"):
            raise ValueError("Unknown observation kind")
        self.mean = jnp.atleast_1d(jnp.asarray(mean, dtype=float))
        self.observation_kind = observation_kind
        self.variance = (
            self.mean
            if observation_kind == "count"
            else jnp.broadcast_to(
                jnp.maximum(jnp.asarray(1.0 if variance is None else variance), 1e-8),
                self.mean.shape,
            )
        )

    @classmethod
    def from_observations(cls, observations, observation_kind="count"):
        observations = jnp.asarray(observations)
        axes = tuple(range(observations.ndim - 1))
        return cls(
            jnp.maximum(jnp.mean(observations, axis=axes), 1e-8)
            if observation_kind == "count"
            else jnp.mean(observations, axis=axes),
            jnp.var(observations, axis=axes),
            observation_kind,
        )

    def predict(self, history, actions):
        del history
        shape = (actions.shape[0], self.mean.shape[0])
        return Moments(
            jnp.broadcast_to(self.mean, shape), jnp.broadcast_to(self.variance, shape)
        )

    def sample(self, history, actions, n_samples, *, key):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        prediction = self.predict(history, actions)
        if self.observation_kind == "count":
            return poisson_sample(prediction.mean, key=key, sample_shape=(n_samples,))
        return normal_sample(
            prediction.mean, prediction.variance, key=key, sample_shape=(n_samples,)
        )

    def score(self, history, actions, observations):
        prediction = self.predict(history, actions)
        return jnp.sum(
            poisson_log_prob(prediction.mean, observations)
            if self.observation_kind == "count"
            else normal_log_prob(prediction.mean, prediction.variance, observations)
        )

    @classmethod
    def make(
        cls,
        n_channels: int,
        n_actions: int = 0,
        *,
        train_obs=None,
        observation_kind: str = "count",
        context: int = 10,
        key=None,
        **kwargs,
    ):
        del n_actions, context, key, kwargs
        if train_obs is not None:
            return cls.from_observations(train_obs, observation_kind=observation_kind)
        return cls(jnp.zeros(n_channels), observation_kind=observation_kind)
