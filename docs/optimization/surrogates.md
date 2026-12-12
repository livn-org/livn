# Surrogates

`livn.optimization.surrogates` provides reusable, pure-JAX surrogate models, history encoders, and lightweight online baselines, for comparison against or stand-in for mechanistic biophysical models. The collections aims to encompass a broad range of distinct modelling families (classical statistical regression, modern sequence models, uncertainty-aware learned dynamics, continuous-time neural ODEs, and online control).

## Classical statistical regression

### `CoupledGLM`

A classical coupled point-process generalised linear model (Pillow et al., 2008) using raised-cosine basis filters over past network activity and stimulation history. Because the objective is convex and data-efficient, `CoupledGLM` can serve as a primary low-data statistical baseline that tests how much of a system's evoked and recurrent dynamics can be captured by linear-nonlinear regression before introducing latent state or deep nonlinearities.

```python
from livn.optimization.surrogates import CoupledGLM, StimulusGLM

model = CoupledGLM(n_channels=8, n_actions=2, history_length=20, n_basis=4)
stim_only = StimulusGLM(n_channels=8, n_actions=2, history_length=20, n_basis=4)
```

`StimulusGLM` is the stimulus-only ablation (`CoupledGLM(..., include_history=False)`) that retains the intercept, current action, and lagged stimulus basis filters while omitting spike-history terms, isolating how much of the population response is explained by the stimulation schedule alone.

## State-space sequence models

### `S5` and `S5SSM`

A modern linear state-space model (Smith, Warrington & Linderman, 2023) adapted for causal, action-conditioned forecasting. `S5SSM` implements the underlying diagonal state-space recurrence (supporting fast parallel evaluation during training and $O(1)$ per-step streaming updates at inference) while `S5` adds action conditioning, nonlinear residual mixing, and probabilistic count or continuous outputs. It represents long-range, real-time recurrent sequence modelling without explicit biophysical structure.

```python
from livn.optimization.surrogates import S5

model = S5(n_channels=8, n_actions=2, state_size=16, width=16, key=key)
```

## Uncertainty-aware learned dynamics

### `ProbabilisticEnsemble`

A PETS-inspired ensemble of probabilistic dynamics networks (Chua et al., 2018) adapted for partially observed systems with finite history. Rather than committing to a single point-estimate forward model, independently initialised ensemble members capture epistemic uncertainty and propagate it across multi-step rollouts via trajectory sampling. Paired with a planner, it represents generic learned model-based control and provides a direct test of what physical factorisation adds beyond uncertainty-aware black-box dynamics.

```python
from livn.optimization.surrogates import ProbabilisticEnsemble

model = ProbabilisticEnsemble(n_observations=8, n_actions=2, n_members=5, history_length=8, key=key)
```

## Continuous-time neural dynamics

### `ControlledLatentODE`

A history-conditioned neural ordinary differential equation driven by piecewise-constant control inputs (Rubanova et al., 2019).

```python
from livn.optimization.surrogates import ControlledLatentODE

model = ControlledLatentODE(n_observations=8, n_actions=2, latent_size=16, key=key)
```

## Neural population transformers

### `STNDT` and `CausalSTNDT`

A spatiotemporal transformer designed for neural population activity (Le & Shlizerman, 2022) that attends jointly across time and across channels/electrodes. `STNDT` (configured by `STNDTConfig`) provides the core architecture used in neural-latent benchmarks, while `CausalSTNDT` adapts it to history-only, action-conditioned forecasting so attention-based population models can be evaluated on interventional prediction and control.

```python
from livn.optimization.surrogates import CausalSTNDT

model = CausalSTNDT(n_observations=8, n_actions=2, context=7, num_layers=2, num_heads=2, key=key)
```

## Baselines, memory encoders, and online control

### `EmpiricalNull`

A parameter-free reference model estimating channel-wise empirical marginals from training observations alone (independent Poisson counts or Gaussian values).

```python
from livn.optimization.surrogates import EmpiricalNull

model = EmpiricalNull.from_observations(training, observation_kind="count")
```

### `ExpFilterBank`

A bank of causal multi-timescale exponential filters that summarises past activity into a streaming feature vector. It serves as a simple long-memory state representation baseline, letting experiments separate the benefit of generic multi-scale history features from structured biophysical state encoders.

```python
from livn.optimization.surrogates import ExpFilterBank

encoder = ExpFilterBank(n_channels=8, taus=(10.0, 100.0, 1000.0), duration=1.0)
```

### `LinUCB`

A disjoint linear upper-confidence-bound contextual bandit with explicit delayed-feedback accounting. Unlike the forward models above, `LinUCB` makes no dynamics predictions and learns action values directly from observed rewards.

```python
from livn.optimization.surrogates import LinUCB

controller = LinUCB(n_actions=4, n_features=6, alpha=1.0, ridge=1.0)
```
