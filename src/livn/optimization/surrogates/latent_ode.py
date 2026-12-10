"""Controlled latent ODE with history-only inference and piecewise-held actions.

Based on Rubanova et al. (2019) https://arxiv.org/abs/1907.03907
Reference implementation: https://github.com/YuliaRubanova/latent_ode
"""

from __future__ import annotations

import diffrax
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


def integrate_interval(field, state, action, duration, *, steps=4):
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, args: field(y, args)),
        diffrax.Tsit5(),
        t0=0.0,
        t1=duration,
        dt0=duration / steps,
        y0=state,
        args=action,
        max_steps=steps + 2,
        adjoint=diffrax.DirectAdjoint(),
        saveat=diffrax.SaveAt(t1=True),
    )
    return solution.ys[0]


class ControlledLatentODE(eqx.Module):
    encoder: eqx.nn.GRUCell
    field: eqx.nn.MLP
    decoder: eqx.nn.Linear
    log_variance: jax.Array
    n_observations: int = eqx.field(static=True)
    n_actions: int = eqx.field(static=True)
    latent_size: int = eqx.field(static=True)
    duration: float = eqx.field(static=True)
    solver_steps: int = eqx.field(static=True)
    observation_kind: str = eqx.field(static=True)

    def __init__(
        self,
        n_observations,
        n_actions,
        *,
        latent_size=16,
        duration=1.0,
        solver_steps=4,
        observation_kind="count",
        key,
    ):
        if duration <= 0 or solver_steps < 1:
            raise ValueError("duration and solver_steps must be positive")
        if observation_kind not in ("count", "continuous"):
            raise ValueError("observation_kind must be count or continuous")
        keys = jax.random.split(key, 3)
        self.n_observations = int(n_observations)
        self.n_actions = int(n_actions)
        self.latent_size = int(latent_size)
        self.duration = float(duration)
        self.solver_steps = int(solver_steps)
        self.observation_kind = observation_kind
        self.encoder = eqx.nn.GRUCell(
            n_observations + n_actions, latent_size, key=keys[0]
        )
        self.field = eqx.nn.MLP(
            latent_size + n_actions,
            latent_size,
            width_size=latent_size,
            depth=1,
            activation=jax.nn.tanh,
            key=keys[1],
        )
        self.decoder = eqx.nn.Linear(latent_size, n_observations, key=keys[2])
        self.log_variance = jnp.zeros(n_observations)

    def encode(self, history):
        inputs = jnp.asarray(
            jnp.concatenate((history.observations, history.actions), axis=-1),
            dtype=self.encoder.weight_ih.dtype,
        )
        state, _ = jax.lax.scan(
            lambda state, x: (self.encoder(x, state), None),
            jnp.zeros(self.latent_size, dtype=self.encoder.weight_ih.dtype),
            inputs,
        )
        return state

    def transition(self, state, action):
        action = jnp.asarray(action, dtype=state.dtype)
        return integrate_interval(
            lambda z, u: self.field(jnp.concatenate((z, u))),
            state,
            action,
            self.duration,
            steps=self.solver_steps,
        )

    def predict(self, history, actions):
        def step(state, action):
            state = self.transition(state, action)
            return state, self.decoder(state)

        _, raw = jax.lax.scan(step, self.encode(history), actions)
        if self.observation_kind == "count":
            mean = jax.nn.softplus(raw) + 1e-5
            return Moments(mean, mean)
        variance = jnp.broadcast_to(
            jax.nn.softplus(self.log_variance) + 1e-5, raw.shape
        )
        return Moments(raw, variance)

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

    def config(self):
        return {
            "n_observations": self.n_observations,
            "n_actions": self.n_actions,
            "latent_size": self.latent_size,
            "duration": self.duration,
            "solver_steps": self.solver_steps,
            "observation_kind": self.observation_kind,
        }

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
        del context, train_obs
        kwargs.setdefault("latent_size", 16)
        kwargs.setdefault("duration", 1.0)
        kwargs.setdefault("solver_steps", 4)
        return cls(
            n_channels,
            n_actions,
            observation_kind=observation_kind,
            key=key,
            **kwargs,
        )
