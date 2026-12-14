---
aside: false
---

# Control

Beyond frozen offline evaluation, `livn` connects standardized simulations directly to [Gymnasium](https://gymnasium.farama.org/) and [gymnax](https://github.com/RobertTLange/gymnax) control tasks in two complementary ways:

1. Using `livn`'s differentiable `diffrax` backend, we compute exact analytical stimulus gradients through `sim → decoding → RL task → reward` across three distinct continuous-control tasks (`Pendulum-v1`, `MountainCarContinuous-v0`, and `Reacher-2D`), averaged over four diverse environment states per task and both in-distribution and spatial OOD stimulation probes.
2. Any frozen world in the catalog can be instantiated as a live `GymnasiumEnv` for custom closed-loop or RL experiments.

## Differentiable Surrogate Gradient Alignment

A surrogate can achieve strong observational forward NLL while having poorly aligned or sign-flipped gradients with respect to stimulation `u`, causing gradient-based downstream optimization to fail on the true biophysical system. By holding a differentiable decoder (`linear_spatial` vs. saturating `nonlinear_tanh`) and multi-step task physics fixed across 4 diverse environment states per task (`24` `(state, probe)` evaluations per decoder), this probe cleanly separates surrogate Jacobian fidelity from decoder nonlinearity and RL exploration variance:

- **`Pendulum-v1` (1-D torque):** Dense quadratic swing-up/stabilisation across 4 tilt/velocity states.
- **`MountainCarContinuous-v0` (1-D force):** Underactuated nonlinear hill potential across 4 position/velocity states where optimal force reverses sign to pump momentum.
- **`Reacher-2D` (2-D torque):** Coupled 2-DOF planar arm across 4 quadrant targets, requiring simultaneous `x` and `y` spatial Jacobian accuracy.

Metrics:

- **Gradient Cosine Similarity (`[-1, 1]`, ↑):** Alignment `cos(g_surr, g_true)` between the surrogate's analytical stimulus gradient and the exact `diffrax` simulator gradient.
- **Sign Agreement (`[0, 1]`, ↑):** Fraction of active stimulus coordinates where `sign(g_surr) == sign(g_true)`.
- **First-Order Transfer (↑, `+1.0` = oracle):** Actual reward gain on the *true* `diffrax` simulator when stepping along the surrogate's gradient `u' = u + η · ĝ_surr`, normalised by the oracle gain along `ĝ_true` (`< 0` means the surrogate gradient actively worsens the true system).

<WorldsGradientAlignment />

::: details Running the Gradient Alignment Benchmark

```bash
JAX_PLATFORMS=cpu LIVN_BACKEND=diffrax python -c "
from benchmarks.worlds import run_gradient_alignment_benchmark
report = run_gradient_alignment_benchmark(
    total_cells=80,
    logged_duration=30000,
    steps=150,
    output_path='gradient_alignment.json',
)
"
```

Every surrogate is fitted on the same `diffrax` logged probing session (`sites 0–2` only, chronological 65/15/20 split, continuous `(x, y, amplitude)` actions) and probed at both in-distribution (`sites 0–2`) and held-out spatial OOD (`site 3`) points.
:::

## Wrapping a World as a Live `GymnasiumEnv`

Any world in the catalog can also be wrapped directly as a standard Gymnasium environment using `world.gym_env(...)`:

```python
import gymnasium as gym
import numpy as np
from livn.decoding import Pipe
from livn.env.gymnasium import GymStep
from livn.types import Decoding, Encoding
from benchmarks.worlds import catalog

# 1. Select any standardized world from the catalog
world = (
    catalog()
    .query("family == 'E3I' and regime == 'bursty' and actuation == 'optical'")
    .first()
)

# 2. Define an Encoding (agent action -> world stimulus) and Decoding (spikes -> task action)
class FourSpotEncoding(Encoding):
    @property
    def input_space(self):
        return gym.spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

    def __call__(self, env, t_end, inputs):
        arr = np.repeat(np.asarray(inputs, dtype=np.float32)[None, :], int(t_end), axis=0)
        return env.cell_stimulus(arr)


class RateThresholdDecoder(Decoding):
    def __call__(self, signal, env=None):
        # Map total evoked spikes over the step window to a discrete CartPole action
        return int(len(signal.spike_times) > 20)


decoding = Pipe(
    duration=100,
    stages=[
        RateThresholdDecoder(duration=100),
        GymStep(gym.make("CartPole-v1")),
    ],
)

# 3. Wrap as a standard Gymnasium environment
gym_env = world.gym_env(encoding=FourSpotEncoding(), decoding=decoding)

obs, info = gym_env.reset(seed=0)
for _ in range(20):
    action = gym_env.action_space.sample()
    obs, reward, terminated, truncated, info = gym_env.step(action)
    if terminated or truncated:
        obs, info = gym_env.reset()
gym_env.close()
```

See the [Gymnasium Integration guide](/guide/advanced/gymnasium) for full details on `GymnasiumEnv`.
