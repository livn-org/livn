---
aside: false
---

# Gymnasium example

The [forecasting benchmark](/benchmarks/dynamics) uses saved recordings. To try new actions in a live simulation, use `world.gym_env(...)` with any of the 22 monolayer worlds (`E`, `EI`, `E3I`).

## Wrapping a World as a Live `GymnasiumEnv`

In this example, the agent controls four light spots in an E3I world. Each step simulates 100 ms of activity. A decoder counts the spikes and chooses whether to push the CartPole cart left or right. The task returns the observation and reward to the agent.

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
    def setup(self, env):
        return env.record_spikes()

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
