---
aside: false
pageClass: worlds-baselines-page
---

# Forecasting

This benchmark (`benchmarks.worlds.eval`) enforces a single, leak-free protocol across all surrogate families so that statistical, state-space, neural ODE, and transformer models are compared on identical observations, continuous physical stimulus inputs, and chronological splits.

## Interactive Baselines

Explore reference performance of the built-in `livn.optimization.surrogates` baselines across all worlds, three observation noise conditions, and all evaluation axes:

<WorldsBaselines />

## Evaluation Protocol

<WorldsProtocolDiagram />

### Representation

- **Spatial binning:** Cell-level spike trains are binned at `10 ms` resolution into a `4 × 4` spatial grid (`16` channels) derived from each recording's neuron coordinates via `livn.data.group_sources` and `livn.data.bin_spikes`.
- **Continuous physical stimulus descriptors:** Stimulation inputs are read via `inputs = livn.data.bin_inputs(rec, bin_size, start=warmup)` and encoded by `inputs.spatial(grid.bounds, scale=worlds_scale(inputs))` into a continuous 3-D vector `(x, y, amplitude)` per `10 ms` bin rather than one-hot site indices. Every surrogate receives this exact `[T, 3]` action stream alongside the `[T, 16]` binned spike counts.
- **Strict chronological splitting:** After discarding the initial warmup (`1 s` for monolayers, `2 s` for CA1), each `30 s` logged recording is split chronologically into 65% train / 15% validation / 20% test *before* sliding-window construction (`100 ms` context → `100 ms` horizon, stride `2`) so there is zero temporal overlap across splits.

::: details How `(x, y, amplitude)` is constructed
When stimulation is active in a `10 ms` bin, active site coordinates are amplitude-weighted and linearly mapped onto `[-1, 1]²` using the network's spatial bounding box, with amplitude normalized by the modality's reference scale (`15 mW/mm²` optical, `25 µA` electrical, `1.0` somatic); unstimulated bins are `[0, 0, 0]`. Because the representation is continuous in physical space, the held-out spatial OOD site (`site 3`) lives in the exact same coordinate space as the training sites (`0–2`).
:::

### Metrics Summary

| Metric | Direction | Definition |
|---|---|---|
| **Forward NLL** | ↓ lower is better | Poisson negative log-likelihood per `10 ms` spatial zone-bin on the held-out final 20% of each session. |
| **Counterfactual MAE** | ↓ lower is better | Mean absolute error in evoked spike-count contrast (`Δ_b = E[Σ spikes_stimulated(b)] − E[Σ spikes_quiet]`) across matched biophysical checkpoints. |
| **Decision Regret** | ↓ lower is better (`0` = oracle) | Mean normalised target-matching regret in `[0, 1]` when selecting among the world's candidate interventions to hit `25%`, `50%`, `75%`, and `100%` of the ground-truth contrast range. |
| **Rank τ** | ↑ higher is better (`+1` = exact) | Scale-invariant Kendall rank correlation in `[-1, 1]` between predicted and ground-truth evoked contrasts across all candidate interventions. |

::: details Detailed Metric Definitions & Diagnostics

1. **Forward Forecasting:** On the held-out final 20% test split, each model predicts the next-horizon distribution of zone spike counts conditioned on past activity and future stimulus descriptors, scored by Poisson NLL per zone-bin alongside its gain over the parameter-free `EmpiricalNull` marginal baseline.
2. **Counterfactual Interventions:** At each saved biophysical checkpoint (`t = 16 s` and `t = 31 s` for monolayers; `t = 32 s` for CA1), the model receives the true preceding `100 ms` history and rolls out `250 ms` (`25 × 3`) trajectories (32 Monte Carlo samples per branch) under four structured branch roles:
   - **Quiet:** zero stimulation (control baseline for `Δ_b`).
   - **Matched (ID):** training site `0` with an in-distribution pulse width/amplitude (`25 ms` optical/somatic or `25 µA` biphasic electrical), isolating causal accuracy without distribution shift.
   - **Unseen site (Spatial OOD):** the same `1×` pulse at held-out site `3`, never stimulated during the logged session.
   - **2× dose / duration (Dose OOD):** doubled width (`50 ms`) or doubled biphasic amplitude (`50 µA`) at training site `0`.
   Counterfactual MAE is computed **per checkpoint before averaging across checkpoints** (`scoring_version: "per_checkpoint/1"`): within each checkpoint `k`, simulator contrasts pair active and quiet branches by noise stream ID (`R = 5` streams per monolayer checkpoint, `R = 1` for CA1), and `|Δ̂_{k,a} − Δ_{k,a}|` is averaged over checkpoints so opposite-sign errors cannot cancel (the pooled diagnostic is retained separately as `pooled_contrast_mae`). A 95% bootstrap confidence interval resamples the 32 Monte Carlo model rollouts within each checkpoint with the recorded ground-truth contrasts held fixed. For the stimulus-independent `null` baseline, expected contrasts are evaluated analytically as `0` (`ranking_tau = 0.0`, `top1_acc = 0.0`). Rollouts that overflow numerically (`> 10^6` spikes or non-finite values, e.g. autoregressive `coupled_glm` divergence) are flagged via `diverged: true`, excluded from aggregate MAE means, and reported as failure counts.
3. **Offline Decision Regret & Ranking:** Treating each world's four distinct candidate interventions (`quiet`, `matched`, `ood_site`, and `ood_dose` — repeated across `2` snapshots × `5` matched noise streams = `40` branch runs per monolayer world, or `1` snapshot × `1` noise stream = `4` branch runs per CA1 world) as a discrete intervention menu, each surrogate rolls out every candidate trajectory to obtain scalar predicted contrasts `pred[k, i]` at each checkpoint `k`. At each checkpoint independently (using that checkpoint's own contrast range `span = max(gt_k) − min(gt_k)`), for each quartile target `target ∈ {25%, 50%, 75%, 100%}`, the surrogate selects `i* = argmin(|pred_k − target|)` and incurs normalised regret `(|gt_k[i*] − target| − err_min) / (err_max − err_min)`. Averaging across quartiles and checkpoints yields **Decision Regret** (`0` = oracle, `1` = worst choice), **Rank τ**, and `top1_acc`.
4. **Observation Robustness:** Every world is evaluated under three recording conditions applied consistently to both the logged session and counterfactual branches via `livn.run.Series.degrade`: **Clean (`none`)**, **50% Channel Dropout (`channel_drop_50`)** (deterministic channel selection via `livn.utils.P.stable_uniform`, retaining `8/16` monolayer zones and `3/5` populated CA1 zones), and **50% Spike Thinning (`spike_thin_50`)**.
5. **Representation & Dimensionality Diagnostics:**
   - **Intrinsic Dimensionality (Participation Ratio):** Compares the effective dimensionality `PR = (Σ λ_i)² / Σ (λ_i²)` of simulated population trajectories against ground-truth held-out activity (`pr_ratio` near `1.0` indicates matched dimensionality).
   - **Subthreshold State Recovery (R², deep worlds):** On the three deep worlds recording full-compartment `1 kHz` intracellular membrane potentials (`voltage.zarr`), a ridge linear probe is fitted on each condition's training split from the surrogate's predictive features to the true zone-mean soma membrane potential and scored by held-out test R² (`state_probe_r2`).

:::

## Evaluating a Custom Model

`world.evaluate(models=...)` accepts any combination of:

1. **Built-in baseline names** (`str`, e.g. `"null"`, `"stimulus_glm"`, `"coupled_glm"`, `"s5"`, `"stndt"`).
2. **A custom class or factory callable** — instantiated with `(n_observations, n_actions, context=..., train_obs=..., key=...)` (filtering to whichever keyword arguments it accepts) and fitted on the world's `train_batch` / `dev_batch`. If the class defines a `.fit(train_batch, val_batch=...)` method (e.g. PyTorch, NumPy, or scikit-learn), the harness calls it; otherwise `equinox.Module` models are fitted automatically with `fit_model`.
3. **A pre-trained model instance** — evaluated as-is without re-training (pass a `dict` like `{"my_v1": model}` to assign a custom report key).

Any custom model only needs `observation_kind = "count"`, `conditional_independent = True`, and `predict(history, actions) -> Distribution(mean, variance)` (or custom `score(...)` and `sample(...)` methods):

```python
import numpy as np
from benchmarks.worlds import Distribution, World, catalog

class MyPoissonSurrogate:
    observation_kind = "count"
    conditional_independent = True

    def __init__(self, n_observations: int, n_actions: int):
        self.rates = np.ones(n_observations, dtype=np.float32)

    def fit(self, train_batch, val_batch=None):
        # train_batch.observations: [B, H, 16], train_batch.actions: [B, H, 3]
        self.rates = np.maximum(train_batch.observations.mean(axis=(0, 1)), 1e-4)

    def predict(self, history, actions):
        mean = np.broadcast_to(self.rates, (len(actions), len(self.rates)))
        return Distribution(mean, mean)

world = catalog().query("regime == 'bursty'").first()

# Mix built-in baselines, custom classes, and pre-trained instances
report = world.evaluate(
    models={
        "null": "null",
        "my_surrogate": MyPoissonSurrogate,
        # "pretrained": already_fitted_model,
    },
    degradation="none",
)
```

## Reusable Evaluation (`benchmarks.evaluation`)

All public comparison, uncertainty, diagnostic, and sensitivity procedures are imported directly from `benchmarks.evaluation` (operating on arrays, replicate mappings, or outcome rows) so they can be easily reused.
