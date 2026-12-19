from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import legvander
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

import livn
import livn.data
from benchmarks.worlds.models import History, sample_model

DEFAULT_RIDGE_GRID: tuple[float, ...] = (
    0.0,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1000.0,
)


@dataclass(frozen=True)
class IPCTarget:
    name: str
    family: str
    degree: int
    lags: tuple[int, ...]
    delays: tuple[float, ...]


def legendre_targets(
    max_lag: int = 4, *, symbol_duration: float = 50.0
) -> list[IPCTarget]:
    """Generate the sparse degree-1 and degree-2 Legendre targets over ``0..max_lag``."""
    return [
        *(
            IPCTarget(
                name=f"L1_lag{k}",
                family="linear",
                degree=1,
                lags=(k,),
                delays=(k * symbol_duration,),
            )
            for k in range(max_lag + 1)
        ),
        *(
            IPCTarget(
                name=f"L2_lag{k}",
                family="quadratic",
                degree=2,
                lags=(k,),
                delays=(k * symbol_duration,),
            )
            for k in range(max_lag + 1)
        ),
        *(
            IPCTarget(
                name=f"L1_lag{j}x{k}",
                family="cross",
                degree=2,
                lags=(j, k),
                delays=(j * symbol_duration, k * symbol_duration),
            )
            for j, k in combinations(range(max_lag + 1), 2)
        ),
    ]


def evaluate_targets(
    symbols: np.ndarray,
    targets: Sequence[IPCTarget],
    *,
    washout: int = 0,
) -> np.ndarray:
    u = np.asarray(symbols, dtype=np.float64).ravel()
    max_lag = max((max(t.lags) for t in targets), default=0)
    start = max(int(washout), max_lag)
    n_valid = len(u) - start
    if n_valid <= 0:
        raise ValueError(
            f"Need more than {start} symbols (got {len(u)}) for washout={washout}, max_lag={max_lag}"
        )

    basis = legvander(u, 2)
    linear = math.sqrt(3.0) * basis[:, 1]
    quadratic = math.sqrt(5.0) * basis[:, 2]
    out = np.empty((n_valid, len(targets)), dtype=np.float64)
    for col, t in enumerate(targets):
        if t.family == "linear":
            k = t.lags[0]
            out[:, col] = linear[start - k : len(u) - k]
        elif t.family == "quadratic":
            k = t.lags[0]
            out[:, col] = quadratic[start - k : len(u) - k]
        elif t.family == "cross":
            j, k = t.lags
            out[:, col] = (
                linear[start - j : len(u) - j] * linear[start - k : len(u) - k]
            )
        else:
            raise ValueError(f"Unknown target family {t.family!r}")
    return out


def target_gram_diagnostics(y: np.ndarray) -> dict[str, float]:
    """Check how close the finite-sample target Gram matrix is to identity."""
    gram = (y.T @ y) / max(len(y), 1)
    diag_err = float(np.max(np.abs(np.diag(gram) - 1.0)))
    off = gram - np.diag(np.diag(gram))
    max_offdiag = float(np.max(np.abs(off))) if off.size else 0.0
    return {
        "gram_max_diag_err": round(diag_err, 4),
        "gram_max_offdiag": round(max_offdiag, 4),
    }


def score_readout_capacity(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
) -> dict[str, Any]:
    """Fit ridge readouts with val-selected penalty and return held-out IPC per target.

    ``x_*`` have shape ``(n_samples, n_features)`` (pooling trial replicates);
    ``y_*`` have shape ``(n_samples, n_targets)``.
    """
    test_pred, best_alpha = _predict_readouts(
        x_train, y_train, x_val, y_val, x_test, ridge_grid=ridge_grid
    )
    capacities, valid = _score_capacities(y_test, test_pred)
    return {"capacities": capacities, "valid": valid, "alphas": best_alpha.tolist()}


def _predict_readouts(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    *,
    ridge_grid: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    xtr = np.asarray(x_train, dtype=np.float64)
    xva = np.asarray(x_val, dtype=np.float64)
    xte = np.asarray(x_test, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    yva = np.asarray(y_val, dtype=np.float64)

    scaler = StandardScaler()
    ztr = scaler.fit_transform(xtr)
    zva = scaler.transform(xva)
    zte = scaler.transform(xte)

    n_feat = ztr.shape[1]
    n_targets = ytr.shape[1]
    y_mean = ytr.mean(axis=0, keepdims=True)
    ytr_c = ytr - y_mean

    # Precompute SVD of ztr once for fast exact ridge solves across all alphas
    u_svd, s_svd, vt_svd = np.linalg.svd(ztr, full_matrices=False)
    s2 = s_svd * s_svd
    uty = u_svd.T @ ytr_c  # (r, n_targets)

    best_alpha = np.zeros(n_targets, dtype=np.float64)
    best_val_mse = np.full(n_targets, np.inf, dtype=np.float64)
    best_weights = np.zeros((n_feat, n_targets), dtype=np.float64)

    for alpha in ridge_grid:
        a = float(alpha)
        if a == 0.0:
            filt = np.where(
                s_svd > 1e-10, 1.0 / np.where(s_svd > 1e-10, s_svd, 1.0), 0.0
            )
        else:
            filt = s_svd / (s2 + a)
        w = vt_svd.T @ (filt[:, None] * uty)  # (n_feat, n_targets)
        val_pred = zva @ w + y_mean
        val_mse = mean_squared_error(yva, val_pred, multioutput="raw_values")
        improved = val_mse < best_val_mse
        best_val_mse = np.where(improved, val_mse, best_val_mse)
        best_alpha = np.where(improved, a, best_alpha)
        best_weights[:, improved] = w[:, improved]

    return zte @ best_weights + y_mean, best_alpha


def _score_capacities(
    y_test: np.ndarray, test_pred: np.ndarray
) -> tuple[list[float | None], list[bool]]:
    yte = np.asarray(y_test, dtype=np.float64)
    # IPC measures error against the target's energy around zero.
    sse = np.sum((yte - test_pred) ** 2, axis=0)
    energy = np.sum(yte * yte, axis=0)

    capacities: list[float | None] = []
    valid: list[bool] = []
    for i in range(len(energy)):
        if energy[i] <= 1e-12:
            capacities.append(None)
            valid.append(False)
        else:
            capacities.append(float(1.0 - sse[i] / energy[i]))
            valid.append(True)

    return capacities, valid


def _symbol_response_vectors(
    counts: np.ndarray,
    *,
    n_symbols: int,
    bins_per_symbol: int,
    start_symbol: int,
) -> np.ndarray:
    """Pool spike counts across each ``bins_per_symbol`` window from ``start_symbol`` onward."""
    needed = n_symbols * bins_per_symbol
    if len(counts) < needed:
        raise ValueError(
            f"Count trace length {len(counts)} too short for {n_symbols} symbols "
            f"({bins_per_symbol} bins/symbol)"
        )
    reshaped = np.asarray(counts[:needed], dtype=np.float64).reshape(
        n_symbols, bins_per_symbol, -1
    )
    return reshaped[start_symbol:].sum(axis=1)


def summarize_ipc_profile(
    targets: Sequence[IPCTarget],
    culture_caps: Sequence[float | None],
    surrogate_caps: Sequence[float | None],
    chance_caps: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Build per-target, per-family, and paired fidelity summary."""
    per_target: list[dict[str, Any]] = []
    fam_culture: dict[str, float] = {"linear": 0.0, "quadratic": 0.0, "cross": 0.0}
    fam_surrogate: dict[str, float] = {"linear": 0.0, "quadratic": 0.0, "cross": 0.0}
    abs_diffs: list[float] = []

    for i, t in enumerate(targets):
        c_val = culture_caps[i]
        s_val = surrogate_caps[i]
        ch_val = None if chance_caps is None else chance_caps[i]
        diff = None if (c_val is None or s_val is None) else (s_val - c_val)
        if c_val is not None:
            fam_culture[t.family] += c_val
        if s_val is not None:
            fam_surrogate[t.family] += s_val
        if diff is not None:
            abs_diffs.append(abs(diff))
        per_target.append(
            {
                "name": t.name,
                "family": t.family,
                "degree": t.degree,
                "lags": list(t.lags),
                "delays": list(t.delays),
                "culture": None if c_val is None else round(c_val, 5),
                "surrogate": None if s_val is None else round(s_val, 5),
                "diff": None if diff is None else round(diff, 5),
                "chance": None if ch_val is None else round(ch_val, 5),
            }
        )

    fam_culture["total"] = sum(fam_culture[k] for k in ("linear", "quadratic", "cross"))
    fam_surrogate["total"] = sum(
        fam_surrogate[k] for k in ("linear", "quadratic", "cross")
    )
    return {
        "livn_version": livn.__version__,
        "n_targets": len(targets),
        "ipc_mae": round(float(np.mean(abs_diffs)), 5) if abs_diffs else None,
        "culture_sums": {k: round(v, 5) for k, v in fam_culture.items()},
        "surrogate_sums": {k: round(v, 5) for k, v in fam_surrogate.items()},
        "targets": per_target,
    }


def evaluate_paired_ipc(
    ipc_dir: str | Path,
    surrogates: Mapping[str, Any],
    *,
    grid_x: int = 4,
    grid_y: int = 4,
    bin_size: float = 10.0,
    context: int = 10,
    max_lag: int = 4,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    keep_channels: Sequence[int] | None = None,
    spike_thin: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    from livn.io import SpatialPartition

    root = Path(ipc_dir)
    manifest = json.loads((root / "ipc_manifest.json").read_text())
    symbol_duration = float(manifest["symbol_duration"])
    washout = int(manifest["washout_symbols"])
    bins_per_symbol = round(symbol_duration / bin_size)
    if not math.isclose(bins_per_symbol * bin_size, symbol_duration, abs_tol=1e-6):
        raise ValueError(
            f"symbol_duration={symbol_duration} must be an integer multiple of bin_size={bin_size}"
        )

    targets = legendre_targets(max_lag=max_lag, symbol_duration=symbol_duration)
    start_symbol = max(washout, max_lag)

    grid: SpatialPartition | None = None
    split_culture_x: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_targets_y: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_streams: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    keep_idx = (
        np.asarray(list(keep_channels), dtype=np.int64)
        if keep_channels is not None
        else None
    )
    thin_rng = np.random.default_rng(seed + 7919)
    for rec_entry in manifest["streams"]:
        split = str(rec_entry["split"])
        rsf_path = root / rec_entry["path"]
        rec = livn.data.open(str(rsf_path))
        if grid is None:
            g = livn.data.group_sources(rec, (grid_x, grid_y))
            assert isinstance(g, SpatialPartition)
            grid = g
        binned = livn.data.bin_spikes(rec, bin_size, groups=grid)
        if spike_thin is not None and spike_thin > 0.0:
            binned = binned.degrade(spike_thin=spike_thin, rng=thin_rng)
        obs = np.asarray(binned.values, dtype=np.float32).T
        if keep_idx is not None:
            obs = obs[:, keep_idx]
        assert grid.bounds is not None
        rec_inputs = livn.data.bin_inputs(rec, bin_size)
        from benchmarks.worlds.inputs import worlds_scale

        act = rec_inputs.spatial(grid.bounds, scale=worlds_scale(rec_inputs))
        symbols = np.asarray(rec_entry["symbols"], dtype=np.float64)

        x_sym = _symbol_response_vectors(
            obs,
            n_symbols=len(symbols),
            bins_per_symbol=bins_per_symbol,
            start_symbol=start_symbol,
        )
        y_sym = evaluate_targets(symbols, targets, washout=washout)
        split_culture_x[split].append(x_sym)
        split_targets_y[split].append(y_sym)
        split_streams[split].append({"obs": obs, "act": act, "symbols": symbols})

    x_tr = np.concatenate(split_culture_x["train"], axis=0)
    y_tr = np.concatenate(split_targets_y["train"], axis=0)
    x_va = np.concatenate(split_culture_x["val"], axis=0)
    y_va = np.concatenate(split_targets_y["val"], axis=0)
    x_te = np.concatenate(split_culture_x["test"], axis=0)
    y_te = np.concatenate(split_targets_y["test"], axis=0)

    culture_pred, _ = _predict_readouts(
        x_tr, y_tr, x_va, y_va, x_te, ridge_grid=ridge_grid
    )
    culture_caps, _ = _score_capacities(y_te, culture_pred)

    chance_rng = np.random.default_rng(seed + 99_991)
    y_chance_parts = [
        evaluate_targets(
            chance_rng.uniform(-1.0, 1.0, size=len(st["symbols"])),
            targets,
            washout=washout,
        )
        for st in split_streams["test"]
    ]
    y_chance = np.concatenate(y_chance_parts, axis=0)
    chance_caps, _ = _score_capacities(y_chance, culture_pred)

    identity_summary = summarize_ipc_profile(
        targets,
        culture_caps,
        culture_caps,
        chance_caps,
    )

    from benchmarks.worlds.eval import _model_seed

    master_key = jax.random.key(seed + 1337)
    model_reports: dict[str, Any] = {}
    for mname, model in surrogates.items():
        m_key = jax.random.fold_in(master_key, _model_seed(mname))
        surr_x: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
        for s_idx, split in enumerate(("train", "val", "test")):
            for r_idx, st in enumerate(split_streams[split]):
                r_key = jax.random.fold_in(m_key, s_idx * 1000 + r_idx)
                obs = st["obs"]
                act = st["act"]
                symbols = st["symbols"]
                ctx = min(context, len(obs) - 1)
                hist = History(
                    observations=jnp.asarray(obs[:ctx], dtype=jnp.float32),
                    actions=jnp.asarray(act[:ctx], dtype=jnp.float32),
                )
                fut_act = jnp.asarray(act[ctx:], dtype=jnp.float32)
                rollout = np.asarray(
                    sample_model(model, hist, fut_act, 1, key=r_key)[0],
                    dtype=np.float32,
                )
                full_sim = np.concatenate([obs[:ctx], rollout], axis=0)
                surr_x[split].append(
                    _symbol_response_vectors(
                        full_sim,
                        n_symbols=len(symbols),
                        bins_per_symbol=bins_per_symbol,
                        start_symbol=start_symbol,
                    )
                )
        s_res = score_readout_capacity(
            np.concatenate(surr_x["train"], axis=0),
            y_tr,
            np.concatenate(surr_x["val"], axis=0),
            y_va,
            np.concatenate(surr_x["test"], axis=0),
            y_te,
            ridge_grid=ridge_grid,
        )
        model_reports[mname] = summarize_ipc_profile(
            targets,
            culture_caps,
            s_res["capacities"],
            chance_caps,
        )

    return {
        "livn_version": livn.__version__,
        "ipc_dir": str(root),
        "symbol_duration": symbol_duration,
        "bin_size": bin_size,
        "washout_symbols": washout,
        "max_lag": max_lag,
        "n_targets": len(targets),
        "gram_test": target_gram_diagnostics(y_te),
        "identity_control": {
            "ipc_mae": identity_summary["ipc_mae"],
            "culture_sums": identity_summary["culture_sums"],
        },
        "chance_control": {
            "total": round(float(sum(v for v in chance_caps if v is not None)), 5)
        },
        "models": model_reports,
    }


__all__ = [
    "DEFAULT_RIDGE_GRID",
    "IPCTarget",
    "evaluate_paired_ipc",
    "evaluate_targets",
    "legendre_targets",
    "score_readout_capacity",
    "summarize_ipc_profile",
    "target_gram_diagnostics",
]
