"""Causal coupled Poisson GLM with raised-cosine spike-history features.


Numerical reference: NeMoS PopulationGLM version 0.2.10:
https://github.com/flatironinstitute/nemos
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

from livn.optimization.distributions import Moments


def raised_cosine_basis(history_length, n_basis):
    if history_length < 1 or not 1 <= n_basis <= history_length:
        raise ValueError("Require 1 <= n_basis <= history_length")
    lag = jnp.arange(history_length, dtype=float)
    if n_basis == 1:
        return jnp.ones((history_length, 1)) / history_length
    centres = jnp.linspace(0.0, history_length - 1.0, n_basis)
    spacing = (history_length - 1.0) / (n_basis - 1.0)
    phase = (lag[:, None] - centres[None, :]) * jnp.pi / spacing
    basis = jnp.where(jnp.abs(phase) <= jnp.pi, 0.5 * (1.0 + jnp.cos(phase)), 0.0)
    return basis / jnp.maximum(jnp.sum(basis, axis=0, keepdims=True), 1e-12)


class CoupledGLM(eqx.Module):
    history_weights: jax.Array
    action_weights: jax.Array
    stimulus_weights: jax.Array
    bias: jax.Array
    basis: jax.Array
    n_channels: int = eqx.field(static=True)
    n_actions: int = eqx.field(static=True)
    history_length: int = eqx.field(static=True)
    include_history: bool = eqx.field(static=True, default=True)
    observation_kind: str = eqx.field(static=True, default="count")
    conditional_independent: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        n_channels,
        n_actions,
        history_length=8,
        n_basis=4,
        *,
        include_history: bool = True,
        key=None,
    ):
        del key
        if n_channels < 1 or n_actions < 0:
            raise ValueError("Invalid observation or action dimensions")
        self.n_channels = int(n_channels)
        self.n_actions = int(n_actions)
        self.history_length = int(history_length)
        self.include_history = bool(include_history)
        self.basis = raised_cosine_basis(history_length, n_basis)
        self.history_weights = jnp.zeros((n_channels, n_basis * n_channels))
        self.action_weights = jnp.zeros((n_channels, n_actions))
        self.stimulus_weights = jnp.zeros((n_channels, n_basis * n_actions))
        self.bias = jnp.full((n_channels,), jnp.log(0.1))

    def history_state(self, history):
        observations = jnp.asarray(history.observations, dtype=self.bias.dtype)
        padding = max(0, self.history_length - observations.shape[0])
        return jnp.pad(observations, ((padding, 0), (0, 0)))[-self.history_length :]

    def stimulus_state(self, history):
        actions = jnp.asarray(history.actions, dtype=self.bias.dtype)
        padding = max(0, self.history_length - actions.shape[0])
        return jnp.pad(actions, ((padding, 0), (0, 0)))[-self.history_length :]

    def initial_state(self, history):
        return self.history_state(history), self.stimulus_state(history)

    def features(self, state):
        return (self.basis.T @ state).reshape(-1)

    def log_mean(self, state, action, stimulus_state=None):
        action = jnp.asarray(action, dtype=self.bias.dtype)
        log_mean = self.bias + self.action_weights @ action
        if self.include_history:
            log_mean = log_mean + self.history_weights @ self.features(state)
        if stimulus_state is not None:
            log_mean = log_mean + self.stimulus_weights @ self.features(stimulus_state)
        return log_mean

    @staticmethod
    def advance(state, observation):
        observation = jnp.asarray(observation, dtype=state.dtype)
        return jnp.concatenate((state[1:], observation[None, :]), axis=0)

    def predict(self, history, actions):
        def step(carry, action):
            state, stimulus_state = carry
            mean = jnp.exp(self.log_mean(state, action, stimulus_state))
            return (
                self.advance(state, mean),
                self.advance(stimulus_state, action),
            ), mean

        _, means = jax.lax.scan(step, self.initial_state(history), actions)
        return Moments(means, means)

    def sample(self, history, actions, n_samples, *, key):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")

        def trajectory(trajectory_key):
            keys = jax.random.split(trajectory_key, actions.shape[0])

            def step(carry, inputs):
                state, stimulus_state = carry
                action, sample_key = inputs
                mean = jnp.exp(self.log_mean(state, action, stimulus_state))
                count = jax.random.poisson(sample_key, mean).astype(mean.dtype)
                return (
                    self.advance(state, count),
                    self.advance(stimulus_state, action),
                ), count

            _, observations = jax.lax.scan(
                step, self.initial_state(history), (actions, keys)
            )
            return observations

        return jax.vmap(trajectory)(jax.random.split(key, n_samples))

    def score(self, history, actions, observations):
        def step(carry, inputs):
            state, stimulus_state = carry
            action, observation = inputs
            log_mean = self.log_mean(state, action, stimulus_state)
            terms = (
                observation * log_mean - jnp.exp(log_mean) - gammaln(observation + 1.0)
            )
            valid = (observation >= 0) & (observation == jnp.floor(observation))
            terms = jnp.where(valid, terms, -jnp.inf)
            return (
                self.advance(state, observation),
                self.advance(stimulus_state, action),
            ), jnp.sum(terms)

        _, scores = jax.lax.scan(
            step, self.initial_state(history), (actions, observations)
        )
        return jnp.sum(scores)

    def negative_log_likelihood(self, batch, *, key=None):
        del key
        scores = jax.vmap(self.score)(batch.history, batch.actions, batch.observations)
        return -jnp.mean(scores) / (batch.actions.shape[1] * self.n_channels)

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
        del observation_kind, key
        kwargs.setdefault("history_length", min(context, 8))
        kwargs.setdefault("n_basis", 4)
        model = cls(n_channels, n_actions, **kwargs)
        if train_obs is not None:
            emp_bias = jnp.log(jnp.maximum(jnp.asarray(train_obs.mean(axis=0)), 1e-3))
            model = eqx.tree_at(lambda m: m.bias, model, emp_bias)
        return model

    @staticmethod
    def default_prior(theta):
        """Structured L2 penalty on autoregressive & input weights (leaves bias free)."""
        hw = getattr(theta, "history_weights", None)
        aw = getattr(theta, "action_weights", None)
        sw = getattr(theta, "stimulus_weights", None)
        pen = jnp.asarray(0.0, dtype=jnp.float32)
        if hw is not None:
            pen = pen + 1.0 * jnp.sum(hw**2)
        if aw is not None:
            pen = pen + 1e-2 * jnp.sum(aw**2)
        if sw is not None:
            pen = pen + 1e-2 * jnp.sum(sw**2)
        return pen

    def fit_spec(self):
        if self.include_history:

            def params(model):
                return (
                    model.history_weights,
                    model.action_weights,
                    model.stimulus_weights,
                    model.bias,
                )
        else:

            def params(model):
                return (
                    model.action_weights,
                    model.stimulus_weights,
                    model.bias,
                )

        return {
            "params": params,
            "prior": self.default_prior,
            "max_learning_rate": 3e-3,
        }


class StimulusGLM(CoupledGLM):
    def __init__(self, n_channels, n_actions, history_length=8, n_basis=4, *, key=None):
        super().__init__(
            n_channels,
            n_actions,
            history_length=history_length,
            n_basis=n_basis,
            include_history=False,
            key=key,
        )
