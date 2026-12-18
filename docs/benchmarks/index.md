# Benchmarks

The `livn` benchmarks evaluate neural population dynamics models on biophysically grounded, multi-compartmental networks simulated in `livn`. Every world pairs a continuous `30 s` probed session with **counterfactual branches** forked from identical microscopic biophysical states under unseen perturbations — enabling causal evaluations that are physically impossible on real biological recordings.

## Evaluating models

The [forecasting benchmark](/benchmarks/dynamics) compares seven baselines across all 25 worlds. Explore how well each model forecasts activity, predicts the effect of stimulating a new site or doubling the dose, and handles 50% channel dropout or spike thinning.

For custom closed-loop experiments, the [Gymnasium example](/benchmarks/gymnasium) shows how to run a monolayer world as a live environment.

## Explore the Worlds

The release spans **25 biophysical worlds** covering four circuit architectures, four dynamical regimes, and three stimulation modalities. Three deep-recording worlds additionally include full-compartment `1 kHz` intracellular membrane voltage and membrane current traces (`voltage.zarr`, `currents.zarr`) for biophysics-informed modelling.

Use the explorer below to inspect each circuit's 3D spatial layout, stimulation sites (training sites `0–2` vs. held-out spatial OOD site `3`), and real 3-second spike rasters across dynamical regimes:

<WorldsExplorer />

| Circuit | Cells | Regimes | Actuation | Worlds |
|---|---|---|---|---|
| **E** (excitatory monolayer) | 2,600 | bursty, regular, irregular | Optical (`ChR2H134R`, `RhO3c`), Electrical MEA | 8 |
| **EI** (balanced monolayer) | 2,600 | regular, irregular | Optical (`ChR2H134R`, `RhO3c`), Electrical MEA | 6 |
| **E3I** (75/25 E/I monolayer) | 2,600 | bursty, regular, irregular | Optical (`ChR2H134R`, `RhO3c`), Electrical MEA | 8 |
| **CA1** (hippocampal microcircuit) | 8,711 | theta | Somatic current (4 spatial zones) | 3 |

::: details Why circuit counts differ across families
`E` and `E3I` each span all three spontaneous regimes (`2` `ChR2H134R` worlds per regime + `1` `RhO3c` + `1` electrical MEA = `8` worlds). In the balanced `EI` circuit (50% excitatory / 50% inhibitory), inhibition suppresses population-wide bursting so no `bursty` Pareto candidates exist, yielding `2 × 2 + 1 + 1 = 6` worlds.
:::

## Quickstart

Install the `benchmarks` workspace package from a `livn` checkout (`uv sync --package benchmarks`), then browse and filter worlds lazily with `benchmarks.worlds.catalog` (defaulting to the public Hugging Face bucket `hf://buckets/livn-org/worlds` with `components="spikes"`). Pass `components="all"` if you need intracellular `voltage.zarr`, `currents.zarr` or IPC.

```python
from benchmarks.worlds import catalog

# Filter by circuit, dynamical regime, actuation modality, or stability
cat = catalog()  # use catalog(components="all") for voltage, currents, or IPC
world = cat.query("regime == 'bursty' and actuation == 'optical' and stable").first()

# stable filters out E3I_irregular_loc595_chr2, E_bursty_loc1481_chr2, and E_irregular_loc1251_chr2
#  which exhibit non-stationary firing-rate drift

# Open the logged session and counterfactual branches as livn Recordings
logged = world.logged()
quiet_branches = world.branch("quiet")
ood_site_branches = world.branch("ood_site")

# Or instantiate the underlying biophysical simulator directly (22 monolayer worlds)
env = world.env()
```
