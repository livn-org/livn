"""PETS-inspired history-conditioned probabilistic ensemble.

Method reference: Chua et al. (2018) https://arxiv.org/abs/1805.12114
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax.scipy.special import gammaln

from livn.optimization.distributions import (
    Moments,
)


def mixture_moments(means, variances):
    """Uniform mixture moments; leading axis enumerates ensemble members."""
    mean = jnp.mean(means, axis=0)
    aleatoric = jnp.mean(variances, axis=0)
    epistemic = jnp.mean((means - mean) ** 2, axis=0)
    return Moments(mean, aleatoric + epistemic)


class DynamicsMember(eqx.Module):
    encoder_weight: jax.Array
    encoder_bias: jax.Array
    output_weight: jax.Array
    output_bias: jax.Array
    log_variance: jax.Array
    n_observations: int = eqx.field(static=True)
    n_actions: int = eqx.field(static=True)
    history_length: int = eqx.field(static=True)
    observation_kind: str = eqx.field(static=True)

    def __init__(
        self,
        n_observations,
        n_actions,
        history_length,
        hidden_size,
        observation_kind,
        *,
        key,
    ):
        self.n_observations = n_observations
        self.n_actions = n_actions
        self.history_length = history_length
        self.observation_kind = observation_kind
        encoder_key, output_key = jax.random.split(key)
        width = history_length * (n_observations + n_actions)
        self.encoder_weight = jax.random.normal(
            encoder_key, (hidden_size, width)
        ) / jnp.sqrt(width)
        self.encoder_bias = jnp.zeros(hidden_size)
        self.output_weight = (
            jax.random.normal(output_key, (n_observations, hidden_size + n_actions))
            * 0.1
            / jnp.sqrt(hidden_size + n_actions)
        )
        self.output_bias = jnp.zeros(n_observations)
        self.log_variance = jnp.zeros(n_observations)

    def init_state(self, history):
        def tail(array):
            array = jnp.asarray(array, dtype=self.encoder_weight.dtype)
            padding = max(0, self.history_length - array.shape[0])
            return jnp.pad(array, ((padding, 0), (0, 0)))[-self.history_length :]

        return tail(history.observations), tail(history.actions)

    def conditional(self, state, action):
        action = jnp.asarray(action, dtype=self.encoder_weight.dtype)
        observations, actions = state
        features = jnp.concatenate((observations.reshape(-1), actions.reshape(-1)))
        latent = jnp.tanh(self.encoder_weight @ features + self.encoder_bias)
        output = (
            self.output_weight @ jnp.concatenate((latent, action)) + self.output_bias
        )
        if self.observation_kind == "count":
            mean = jax.nn.softplus(output) + 1e-6
            return Moments(mean, mean)
        return Moments(output, jax.nn.softplus(self.log_variance) + 1e-6)

    @staticmethod
    def advance(state, observation, action):
        observations, actions = state
        observation = jnp.asarray(observation, dtype=observations.dtype)
        action = jnp.asarray(action, dtype=actions.dtype)
        return (
            jnp.concatenate((observations[1:], observation[None, :]), axis=0),
            jnp.concatenate((actions[1:], action[None, :]), axis=0),
        )

    def predict(self, history, actions):
        def step(state, action):
            distribution = self.conditional(state, action)
            return self.advance(state, distribution.mean, action), distribution

        _, distribution = jax.lax.scan(step, self.init_state(history), actions)
        return distribution

    def sample_trajectory(self, history, actions, *, key):
        def step(state, inputs):
            action, draw_key = inputs
            distribution = self.conditional(state, action)
            if self.observation_kind == "count":
                observation = jax.random.poisson(draw_key, distribution.mean).astype(
                    distribution.mean.dtype
                )
            else:
                observation = distribution.mean + jnp.sqrt(
                    distribution.variance
                ) * jax.random.normal(
                    draw_key, distribution.mean.shape, dtype=distribution.mean.dtype
                )
            return self.advance(state, observation, action), observation

        _, observations = jax.lax.scan(
            step,
            self.init_state(history),
            (actions, jax.random.split(key, len(actions))),
        )
        return observations

    def score(self, history, actions, observations):
        def step(state, inputs):
            action, observed = inputs
            distribution = self.conditional(state, action)
            if self.observation_kind == "count":
                terms = (
                    observed * jnp.log(distribution.mean)
                    - distribution.mean
                    - gammaln(observed + 1.0)
                )
                valid = (observed >= 0) & (observed == jnp.floor(observed))
                terms = jnp.where(valid, terms, -jnp.inf)
            else:
                terms = -0.5 * (
                    jnp.log(2.0 * jnp.pi * distribution.variance)
                    + (observed - distribution.mean) ** 2 / distribution.variance
                )
            return self.advance(state, observed, action), jnp.sum(terms)

        _, terms = jax.lax.scan(step, self.init_state(history), (actions, observations))
        return jnp.sum(terms)

    def negative_log_likelihood(self, batch, *, key=None):
        del key
        scores = jax.vmap(self.score)(batch.history, batch.actions, batch.observations)
        return -jnp.mean(scores) / (batch.actions.shape[1] * self.n_observations)


class ProbabilisticEnsemble(eqx.Module):
    members: DynamicsMember
    n_members: int = eqx.field(static=True)
    observation_kind: str = eqx.field(static=True)
    conditional_independent: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        n_observations,
        n_actions,
        n_members=5,
        history_length=8,
        hidden_size=32,
        observation_kind="count",
        *,
        key,
    ):
        if (
            min(n_observations, n_members, history_length, hidden_size) < 1
            or n_actions < 0
        ):
            raise ValueError("Invalid ensemble dimensions")
        if observation_kind not in ("count", "continuous"):
            raise ValueError("Unknown observation kind")
        self.n_members = n_members
        self.observation_kind = observation_kind
        self.members = eqx.filter_vmap(
            lambda member_key: DynamicsMember(
                n_observations,
                n_actions,
                history_length,
                hidden_size,
                observation_kind,
                key=member_key,
            )
        )(jax.random.split(key, n_members))

    def member(self, index):
        return jax.tree_util.tree_map(lambda array: array[index], self.members)

    def predict(self, history, actions):
        distributions = eqx.filter_vmap(
            lambda member: member.predict(history, actions)
        )(self.members)
        return mixture_moments(distributions.mean, distributions.variance)

    def sample(self, history, actions, n_samples, *, key):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        index_key, trajectory_key = jax.random.split(key)
        indices = jax.random.randint(index_key, (n_samples,), 0, self.n_members)
        keys = jax.random.split(trajectory_key, n_samples)
        return jax.vmap(
            lambda index, draw_key: self.member(index).sample_trajectory(
                history, actions, key=draw_key
            )
        )(indices, keys)

    def score(self, history, actions, observations):
        scores = eqx.filter_vmap(
            lambda member: member.score(history, actions, observations)
        )(self.members)
        return jax.scipy.special.logsumexp(scores) - jnp.log(self.n_members)

    def fit_batch(
        self,
        batch,
        *,
        steps=100,
        learning_rate=1e-2,
        key=None,
        objective=None,
        member_batches=None,
        **kwargs,
    ):
        from livn.optimization.fit import fit

        if key is None:
            raise ValueError("Ensemble fitting requires an explicit PRNG key")
        bootstrap_key, fit_key = jax.random.split(key)
        if member_batches is None:
            size = batch.actions.shape[0]
            indices = jax.random.randint(bootstrap_key, (self.n_members, size), 0, size)
            member_batches = jax.tree_util.tree_map(lambda array: array[indices], batch)
        if objective is None:

            def objective(member, data, *, key=None):
                return member.negative_log_likelihood(data, key=key)

        result = fit(
            self.members,
            objective=objective,
            data=member_batches,
            batched=True,
            steps=steps,
            optimizer=kwargs.pop("optimizer", optax.adam(learning_rate)),
            key=fit_key,
            **kwargs,
        )
        fitted_members = [result.model_at(index) for index in range(self.n_members)]
        stacked = jax.tree_util.tree_map(
            lambda *arrays: jnp.stack(arrays), *fitted_members
        )
        fitted = eqx.tree_at(lambda model: model.members, self, stacked)
        return replace(result, model=fitted)

    @classmethod
    def make(
        cls,
        n_channels: int,
        n_actions: int,
        *,
        context: int = 10,
        train_obs=None,
        observation_kind: str = "count",
        key=None,
        **kwargs,
    ):
        del train_obs
        kwargs.setdefault("n_members", 5)
        kwargs.setdefault("history_length", min(context, 8))
        kwargs.setdefault("hidden_size", 32)
        return cls(
            n_channels,
            n_actions,
            observation_kind=observation_kind,
            key=key,
            **kwargs,
        )
