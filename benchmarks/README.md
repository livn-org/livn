# livn Benchmarks

v3.2.1 - [Dataset](hf://buckets/livn-org/worlds)

Compare neural population models across 25 simulated worlds (`E`, `EI`, `E3I`, and `CA1`). Each world pairs a 30 s recording with counterfactual branches from saved states. The benchmark evaluates forecasting, responses to unfamiliar inputs and robustness to missing observations.

## Documentation

- [Benchmarks Overview & World Explorer](../docs/benchmarks/index.md)
- [Forecasting Protocol & Interactive Baselines](../docs/benchmarks/dynamics.md)
- [Gymnasium example with a live world](../docs/benchmarks/gymnasium.md)

## Installation

Install the `benchmarks` workspace package from a `livn` checkout:

```bash
uv sync --package benchmarks
```
