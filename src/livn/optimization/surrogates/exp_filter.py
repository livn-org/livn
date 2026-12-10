"""Causal exponential history features."""

import equinox as eqx
import jax
import jax.numpy as jnp

from livn.optimization.data import leaky_step


class ExpFilterBank(eqx.Module):
    taus: jax.Array
    duration: float = eqx.field(static=True)
    n_channels: int = eqx.field(static=True)

    def __init__(self, n_channels, taus=(10.0, 100.0, 1000.0), duration=1.0):
        if n_channels < 1 or duration <= 0 or not taus or min(taus) <= 0:
            raise ValueError("Channels, duration and time constants must be positive")
        self.taus = jnp.asarray(taus, dtype=float)
        self.duration = float(duration)
        self.n_channels = int(n_channels)

    def init_state(self):
        return jnp.zeros((len(self.taus), self.n_channels))

    def step(self, state, observation, dt=None):
        duration = self.duration if dt is None else dt
        decay = jnp.exp(-duration / self.taus)[:, None]
        updated = leaky_step(
            state,
            (1.0 - decay) * observation[None, :] / duration,
            self.taus[:, None],
            duration,
        )
        return updated, updated.reshape(-1)

    def encode(self, observations, state=None):
        if state is None:
            state = self.init_state()

        def update(carry, observation):
            return self.step(carry, observation)

        return jax.lax.scan(update, state, observations)

    def __call__(self, history):
        observations = getattr(history, "observations", history)
        state, _ = self.encode(observations)
        return state.reshape(-1)

    @classmethod
    def make(
        cls,
        n_channels: int,
        n_actions: int = 0,
        *,
        context: int = 10,
        train_obs=None,
        observation_kind: str = "count",
        key=None,
        **kwargs,
    ):
        del n_actions, context, train_obs, observation_kind, key
        return cls(n_channels, **kwargs)
