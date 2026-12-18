"""Causal action-conditioned S5 adaptation.

Core equations follow lindermanlab/S5 (bilinear, unidirectional, full complex spectrum):
https://github.com/lindermanlab/S5/blob/3c18fdb6b06414da35e77b94b9cd855f6a95ef17/s5/ssm.py

The residual forecasting head and autoregressive observation feedback are added.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from livn.optimization.distributions import (
    Moments,
    normal_log_prob,
    normal_sample,
    poisson_log_prob,
    poisson_sample,
)


class S5SSM(eqx.Module):
    lambda_re: jax.Array
    lambda_im: jax.Array
    B_re: jax.Array
    B_im: jax.Array
    C_re: jax.Array
    C_im: jax.Array
    D: jax.Array
    log_step: jax.Array

    def __init__(self, width, state_size, *, key):
        if min(width, state_size) < 1:
            raise ValueError("width and state_size must be positive")
        n = np.arange(state_size)
        p = np.sqrt(n + 0.5)
        hippo = -(
            np.tril(np.sqrt(2 * n + 1)[:, None] * np.sqrt(2 * n + 1)[None, :])
            - np.diag(n)
        )
        normal = hippo + p[:, None] * p[None, :]
        frequencies, vectors = np.linalg.eigh(-1j * (normal + 0.5 * np.eye(state_size)))
        kb, kc, kd, kt = jax.random.split(key, 4)
        B = jnp.asarray(vectors.conj().T) @ (
            jax.random.normal(kb, (state_size, width)) / np.sqrt(width)
        )
        C = (
            jax.random.normal(kc, (width, state_size)) / np.sqrt(state_size)
        ) @ jnp.asarray(vectors)
        self.lambda_re = jnp.full((state_size,), -0.5)
        self.lambda_im = jnp.asarray(frequencies, dtype=jnp.float32)
        self.B_re, self.B_im = B.real, B.imag
        self.C_re, self.C_im = C.real, C.imag
        self.D = jax.random.normal(kd, (width,))
        self.log_step = jax.random.uniform(
            kt, (state_size,), minval=np.log(0.001), maxval=np.log(0.1)
        )

    def discretize(self):
        eigenvalues = jnp.minimum(self.lambda_re, -1e-4) + 1j * self.lambda_im
        delta = jnp.exp(self.log_step)
        denominator = 1 - delta * eigenvalues / 2
        A = (1 + delta * eigenvalues / 2) / denominator
        B = (delta / denominator)[:, None] * (self.B_re + 1j * self.B_im)
        return A, B

    def init_state(self):
        return jnp.zeros_like(
            self.lambda_re, dtype=jnp.result_type(self.lambda_re, self.lambda_im, 1j)
        )

    def step(self, state, inputs):
        inputs = jnp.asarray(inputs, dtype=self.D.dtype)
        A, B = self.discretize()
        state = A * state + B @ inputs
        output = ((self.C_re + 1j * self.C_im) @ state).real + self.D * inputs
        return state, output

    def sequence(self, inputs, state=None, *, parallel=True):
        inputs = jnp.asarray(inputs, dtype=self.D.dtype)
        if state is None:
            state = self.init_state()
        if inputs.shape[0] == 0:
            return state, jnp.zeros((0, self.D.shape[0]), dtype=self.D.dtype)
        if not parallel:
            return jax.lax.scan(
                lambda carry, value: self.step(carry, value), state, inputs
            )
        A, B = self.discretize()
        multipliers = jnp.broadcast_to(A, (inputs.shape[0], *A.shape))
        drives = inputs @ B.T

        def compose(left, right):
            a, b = left
            c, d = right
            return c * a, c * b + d

        transitions, drives = jax.lax.associative_scan(compose, (multipliers, drives))
        states = transitions * state + drives
        outputs = (states @ (self.C_re + 1j * self.C_im).T).real + self.D * inputs
        final = states[-1] if inputs.shape[0] else state
        return final, outputs


class S5(eqx.Module):
    ssm: S5SSM
    input_projection: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    output_projection: eqx.nn.Linear
    log_variance: jax.Array
    n_channels: int = eqx.field(static=True)
    observation_kind: str = eqx.field(static=True)

    def __init__(
        self,
        n_channels,
        n_actions,
        state_size=16,
        width=16,
        observation_kind="count",
        *,
        key,
    ):
        if observation_kind not in ("count", "continuous"):
            raise ValueError("unknown observation kind")
        keys = jax.random.split(key, 3)
        self.ssm = S5SSM(width, state_size, key=keys[0])
        self.input_projection = eqx.nn.Linear(
            n_channels + n_actions, width, key=keys[1]
        )
        self.norm = eqx.nn.LayerNorm(width)
        self.output_projection = eqx.nn.Linear(width, n_channels, key=keys[2])
        self.log_variance = jnp.zeros(n_channels)
        self.n_channels, self.observation_kind = n_channels, observation_kind

    def init_state(self):
        return self.ssm.init_state(), jnp.zeros(
            self.n_channels, dtype=self.input_projection.weight.dtype
        )

    def step(self, state, action):
        recurrent, previous = state
        action = jnp.asarray(action, dtype=self.input_projection.weight.dtype)
        previous = jnp.asarray(previous, dtype=self.input_projection.weight.dtype)
        inputs = self.input_projection(jnp.concatenate((previous, action)))
        recurrent, output = self.ssm.step(recurrent, inputs)
        hidden = self.norm(inputs + jax.nn.gelu(output))
        raw = self.output_projection(hidden)
        mean = jax.nn.softplus(raw) + 1e-6 if self.observation_kind == "count" else raw
        variance = (
            mean
            if self.observation_kind == "count"
            else jax.nn.softplus(self.log_variance) + 1e-6
        )
        return (recurrent, mean), Moments(mean, variance)

    def encode(self, history):
        def observe(state, pair):
            action, observation = pair
            return self.observe(state, observation, action), None

        state, _ = jax.lax.scan(
            observe, self.init_state(), (history.actions, history.observations)
        )
        return state

    def observe(self, state, observation, action):
        (recurrent, _), _distribution = self.step(state, action)
        return recurrent, jnp.asarray(observation, dtype=state[1].dtype)

    def condition_state(self, state):
        return ConditionedS5(self, state)

    def prepare(self, history):
        return self.condition_state(self.encode(history))

    def predict(self, history, actions):
        _, distributions = jax.lax.scan(
            lambda carry, action: self.step(carry, action),
            self.encode(history),
            actions,
        )
        return distributions

    def sample(self, history, actions, n_samples, *, key):
        return self.sample_from_state(self.encode(history), actions, n_samples, key=key)

    def sample_from_state(self, initial, actions, n_samples, *, key):
        def trajectory(trajectory_key):
            def advance(state, pair):
                action, sample_key = pair
                (recurrent, _), distribution = self.step(state, action)
                observation = (
                    poisson_sample(distribution.mean, key=sample_key, sample_shape=(1,))
                    if self.observation_kind == "count"
                    else normal_sample(
                        distribution.mean,
                        distribution.variance,
                        key=sample_key,
                        sample_shape=(1,),
                    )
                )[0].astype(distribution.mean.dtype)
                return (recurrent, observation), observation

            _, observations = jax.lax.scan(
                advance,
                initial,
                (actions, jax.random.split(trajectory_key, len(actions))),
            )
            return observations

        return jax.vmap(trajectory)(jax.random.split(key, n_samples))

    def _observed_distributions(self, history, actions, observations):
        def advance(state, pair):
            action, observation = pair
            (recurrent, _), distribution = self.step(state, action)
            return (
                recurrent,
                jnp.asarray(observation, dtype=distribution.mean.dtype),
            ), distribution

        _, distributions = jax.lax.scan(
            advance, self.encode(history), (actions, observations)
        )
        return distributions

    def conditional_means(self, history, actions, observations):
        return self._observed_distributions(history, actions, observations).mean

    def score(self, history, actions, observations):
        distributions = self._observed_distributions(history, actions, observations)
        values = (
            poisson_log_prob(distributions.mean, observations)
            if self.observation_kind == "count"
            else normal_log_prob(
                distributions.mean, distributions.variance, observations
            )
        )
        return jnp.sum(values)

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
        kwargs.setdefault("state_size", 16)
        kwargs.setdefault("width", 16)
        return cls(
            n_channels,
            n_actions,
            observation_kind=observation_kind,
            key=key,
            **kwargs,
        )


class ConditionedS5(eqx.Module):
    model: S5
    state: object

    def sample(self, history, actions, n_samples, *, key):
        del history
        return self.model.sample_from_state(self.state, actions, n_samples, key=key)
