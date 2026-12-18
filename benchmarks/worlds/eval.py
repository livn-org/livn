from __future__ import annotations

import hashlib
import inspect
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from sklearn.linear_model import Ridge

import livn.data
from benchmarks.worlds.models import (
    ForecastBatch,
    History,
    fit_model,
    sample_model,
    score_model,
)
from livn.optimization import surrogates


def decision_metrics(contrasts: dict[str, dict[str, float]]) -> dict[str, float]:
    names = ["quiet", *sorted(contrasts)]
    gt = np.array(
        [0.0, *[float(contrasts[k]["gt_contrast"]) for k in names[1:]]],
        dtype=np.float64,
    )
    pred = np.array(
        [0.0, *[float(contrasts[k]["pred_contrast"]) for k in names[1:]]],
        dtype=np.float64,
    )
    gt_min = float(np.min(gt))
    gt_max = float(np.max(gt))
    span = gt_max - gt_min
    if span <= 1e-6 or len(gt) < 2:
        return {"decision_regret": 0.0, "ranking_tau": 0.0, "top1_acc": 1.0}

    regrets: list[float] = []

    # target-matching selection (25%, 50%, 75%, 100%)
    for frac in (0.25, 0.50, 0.75, 1.00):
        target = gt_min + frac * span
        chosen = int(np.argmin(np.abs(pred - target)))
        errs = np.abs(gt - target)
        err_min = float(np.min(errs))
        err_max = float(np.max(errs))
        denom = err_max - err_min
        if denom > 1e-6:
            regrets.append(float((errs[chosen] - err_min) / denom))

    # kendall's tau
    concordant = 0
    discordant = 0
    pairs = 0
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            dg = gt[i] - gt[j]
            dp = pred[i] - pred[j]
            if abs(dg) <= 1e-9:
                continue
            pairs += 1
            if abs(dp) <= 1e-9:
                continue
            if dg * dp > 0:
                concordant += 1
            else:
                discordant += 1
    tau = float((concordant - discordant) / pairs) if pairs > 0 else 0.0
    all_tied = float(np.max(pred) - np.min(pred)) <= 1e-9
    top1 = (
        0.0
        if all_tied
        else (1.0 if int(np.argmax(pred)) == int(np.argmax(gt)) else 0.0)
    )
    return {
        "decision_regret": round(float(np.mean(regrets)), 4),
        "ranking_tau": round(tau, 4),
        "top1_acc": top1,
    }


def participation_ratio(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        return 0.0
    centred = arr - arr.mean(axis=0, keepdims=True)
    cov = (centred.T @ centred) / max(len(centred) - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    total = float(eig.sum())
    denom = float(np.sum(eig * eig))
    return float((total * total) / denom) if total > 1e-12 and denom > 1e-18 else 0.0


def _deep_world_zone_voltage(
    logged_rec: Any,
    wdir: Path,
    grid: Any,
    *,
    warmup: float,
    bin_size: float,
    n_bins: int,
) -> np.ndarray | None:
    vpath = wdir / "logged.rsf" / "ground_truth" / "voltage.zarr"
    if not vpath.exists():
        return None
    series = logged_rec.ground_truth("voltage")
    vals = np.asarray(series.values, dtype=np.float32)
    gids = np.asarray(series.ids, dtype=np.int64)
    sections = series.sections
    dt = float(series.dt)

    if sections is not None:
        sec_arr = np.asarray(sections)
        if sec_arr.dtype.kind in ("U", "S", "O"):
            soma_mask = np.array([str(s) == "soma" for s in sec_arr], dtype=bool)
            if soma_mask.any():
                vals, gids = vals[soma_mask], gids[soma_mask]
        elif np.any(sec_arr == 0):
            soma_mask = sec_arr == 0
            vals, gids = vals[soma_mask], gids[soma_mask]

    start_idx = max(0, round(warmup / dt))
    step = max(1, round(bin_size / dt))
    end_idx = start_idx + n_bins * step
    if vals.shape[1] < end_idx:
        return None
    sliced = vals[:, start_idx:end_idx].reshape(len(gids), n_bins, step).mean(axis=2)

    n_groups = int(grid.n_groups)
    out = np.zeros((n_bins, n_groups), dtype=np.float32)
    valid = (gids >= 0) & (gids < len(grid.group_of_gid))
    gids_v = gids[valid]
    sliced_v = sliced[valid]
    grp = grid.group_of_gid[gids_v]
    for z in range(n_groups):
        mask = grp == z
        if mask.any():
            out[:, z] = sliced_v[mask].mean(axis=0)
    return out


def _ridge_probe_r2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    alpha: float = 1.0,
) -> float:
    probe = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    probe.fit(x_train, y_train)
    pred = probe.predict(x_test)
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _degradation_kwargs(degradation: str) -> dict[str, float]:
    if degradation == "none":
        return {}
    if degradation == "channel_drop_50":
        return {"channel_drop": 0.5}
    if degradation == "spike_thin_50":
        return {"spike_thin": 0.5}
    raise ValueError(
        f"Unknown degradation {degradation!r}; expected 'none', 'channel_drop_50', or 'spike_thin_50'"
    )


def _call_with_accepted_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **accepted)


def _iter_model_specs(
    models: Sequence[Any] | Mapping[str, Any],
) -> list[tuple[str, Any]]:
    if isinstance(models, Mapping):
        return [(str(k), v) for k, v in models.items()]
    entries: list[tuple[str, Any]] = []
    for spec in models:
        if isinstance(spec, str):
            name = spec
        elif isinstance(spec, type) or callable(spec):
            name = getattr(spec, "__name__", type(spec).__name__)
        else:
            name = type(spec).__name__
        entries.append((name, spec))
    return entries


def _is_model_instance(obj: Any) -> bool:
    return not isinstance(obj, (str, type)) and (
        hasattr(obj, "score") or hasattr(obj, "predict") or hasattr(obj, "sample")
    )


def _batch_nll(model: Any, batch: Any, *, horizon: int, n_channels: int) -> float:
    if isinstance(model, eqx.Module):
        scores = jax.vmap(lambda h, a, y, m=model: score_model(m, h, a, y))(
            batch.history, batch.actions, batch.observations
        )
        return float(-jnp.mean(scores) / (horizon * n_channels))
    scores_list = [
        float(
            score_model(
                model,
                History(batch.history.observations[i], batch.history.actions[i]),
                batch.actions[i],
                batch.observations[i],
            )
        )
        for i in range(len(batch.observations))
    ]
    return float(-np.mean(scores_list) / (horizon * n_channels))


SCORING_VERSION = "per_checkpoint/1"


def _match_streams(
    b_streams: Mapping[int, float],
    q_streams: Mapping[int, float],
    *,
    t_snap: float,
    bname: str,
) -> tuple[list[int], list[float]]:
    b_keys = set(b_streams)
    q_keys = set(q_streams)
    if not b_keys or not q_keys or b_keys != q_keys:
        missing = sorted(q_keys - b_keys)
        extra = sorted(b_keys - q_keys)
        raise ValueError(
            f"Unmatched simulator stream IDs at t={t_snap:g} for branch {bname!r}: "
            f"missing={missing}, extra={extra}"
        )
    common = sorted(b_keys)
    return common, [float(b_streams[r]) - float(q_streams[r]) for r in common]


def score_checkpoint_contrasts(
    gt_by_ckpt: Mapping[float, Mapping[str, Mapping[int, float]]],
    pred_by_ckpt: Mapping[float, Mapping[str, float]],
    roles: Mapping[str, str],
    *,
    is_null: bool = False,
) -> dict[str, Any]:
    """Score counterfactual contrasts per checkpoint before averaging across checkpoints.

    Pairs simulator replicates strictly by stream ID within each checkpoint so the
    score is invariant to stream ordering, rejects unmatched streams, and cannot
    cancel opposite-sign errors across checkpoints.
    """
    snap_times = sorted(gt_by_ckpt)
    active_names = [b for b in gt_by_ckpt[snap_times[0]] if b != "quiet"]

    gt_per_ckpt: dict[float, dict[str, dict[str, Any]]] = {}
    per_checkpoint: dict[str, dict[str, Any]] = {}
    dec_per_ckpt: list[dict[str, float]] = []

    for t_snap in snap_times:
        q_streams = gt_by_ckpt[t_snap]["quiet"]
        gt_per_ckpt[t_snap] = {}
        ckpt_contrasts: dict[str, dict[str, Any]] = {}
        pred_q = float(pred_by_ckpt[t_snap]["quiet"])

        for bname in active_names:
            b_streams = gt_by_ckpt[t_snap][bname]
            common, diffs = _match_streams(
                b_streams, q_streams, t_snap=t_snap, bname=bname
            )
            gt_c = float(np.mean(diffs))
            gt_se = (
                float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
                if len(diffs) > 1
                else None
            )
            gt_per_ckpt[t_snap][bname] = {
                "gt_contrast": gt_c,
                "gt_se": gt_se,
                "n_streams": len(common),
                "stream_ids": common,
                "paired_diffs": [float(d) for d in diffs],
            }
            pred_c = 0.0 if is_null else float(pred_by_ckpt[t_snap][bname]) - pred_q
            ckpt_contrasts[bname] = {
                "role": roles[bname],
                "pred_contrast": pred_c,
                "gt_contrast": gt_c,
                "abs_err": abs(pred_c - gt_c),
            }

        dec_k = decision_metrics(ckpt_contrasts)
        dec_per_ckpt.append(dec_k)
        per_checkpoint[f"{t_snap:g}"] = {
            **ckpt_contrasts,
            "_decision": dec_k,
        }

    contrast_errors: dict[str, dict[str, Any]] = {}
    for bname in active_names:
        pred_cs = [per_checkpoint[f"{t:g}"][bname]["pred_contrast"] for t in snap_times]
        gt_cs = [per_checkpoint[f"{t:g}"][bname]["gt_contrast"] for t in snap_times]
        abs_errs = [per_checkpoint[f"{t:g}"][bname]["abs_err"] for t in snap_times]
        mean_pred_c = float(np.mean(pred_cs))
        mean_gt_c = float(np.mean(gt_cs))
        contrast_errors[bname] = {
            "role": roles[bname],
            "pred_contrast": mean_pred_c,
            "gt_contrast": mean_gt_c,
            "abs_err": float(np.mean(abs_errs)),
            "pooled_abs_err": abs(mean_pred_c - mean_gt_c),
        }

    mean_mae = float(np.mean([v["abs_err"] for v in contrast_errors.values()]))
    pooled_mae = float(np.mean([v["pooled_abs_err"] for v in contrast_errors.values()]))
    dec_avg = {
        k: round(float(np.mean([d[k] for d in dec_per_ckpt])), 4)
        for k in ("decision_regret", "ranking_tau", "top1_acc")
    }
    return {
        "gt_per_ckpt": gt_per_ckpt,
        "per_checkpoint": per_checkpoint,
        "contrasts": contrast_errors,
        "mean_contrast_mae": mean_mae,
        "pooled_contrast_mae": pooled_mae,
        "decision_metrics": dec_avg,
    }


def _model_seed(name: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest(), "little"
    ) % (2**31 - 1)


def evaluate_world(
    world: Any,
    *,
    models: Sequence[Any] | Mapping[str, Any] = (
        "null",
        "stimulus_glm",
        "coupled_glm",
        "s5",
        "pets_ensemble",
        "latent_ode",
        "stndt",
    ),
    bin_size: float = 10.0,
    grid_x: int = 4,
    grid_y: int = 4,
    context: int = 10,
    horizon: int = 10,
    steps: int = 200,
    eval_every: int = 25,
    learning_rate: float = 1e-2,
    n_samples: int = 32,
    degradation: str = "none",
    train_budget: float | None = None,
    checkpoint_dir: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    from benchmarks.worlds.catalog import World
    from livn.io import SpatialPartition

    w = world if isinstance(world, World) else World.from_directory(world)
    wdir = w.dir
    manifest = w.manifest
    warmup = float(manifest.get("logged", {}).get("warmup", 1000.0))
    deg_seed = seed + 7919
    deg_rng = np.random.default_rng(deg_seed)

    logged_rec = w.logged()
    grid = livn.data.group_sources(logged_rec, (grid_x, grid_y))
    assert isinstance(grid, SpatialPartition)
    deg = _degradation_kwargs(degradation)
    deg_arg: Any = deg_seed if degradation == "channel_drop_50" else deg_rng
    logged_series = livn.data.bin_spikes(
        logged_rec, bin_size, groups=grid, start=warmup
    ).degrade(**deg, rng=deg_arg)
    obs = np.asarray(logged_series.values, dtype=np.float32).T
    kept_channels = (
        [int(i) for i in logged_series.ids.tolist()]
        if logged_series.ids is not None
        else list(range(obs.shape[-1]))
    )
    act = livn.data.bin_inputs(
        logged_rec,
        bin_size,
        spatial=True,
        bounds=grid.bounds,
        start=warmup,
        modality=w.entry.actuation,
    )
    n_obs_channels = obs.shape[-1]

    n_total = len(obs)
    i_train = int(0.65 * n_total)
    i_dev = int(0.80 * n_total)
    i_train_end = (
        min(i_train, max(context + horizon + 2, round(train_budget / bin_size)))
        if train_budget is not None
        else i_train
    )
    train_obs, train_act = obs[:i_train_end], act[:i_train_end]
    dev_obs, dev_act = obs[i_train:i_dev], act[i_train:i_dev]
    test_obs, test_act = obs[i_dev:], act[i_dev:]

    train_batch = ForecastBatch.from_arrays(
        train_obs, train_act, context=context, horizon=horizon, stride=2
    )
    dev_batch = ForecastBatch.from_arrays(
        dev_obs, dev_act, context=context, horizon=horizon, stride=2
    )
    test_batch = ForecastBatch.from_arrays(
        test_obs, test_act, context=context, horizon=horizon, stride=2
    )

    snaps_by_t: dict[float, dict[str, dict[str, Any]]] = {}
    for row in w.branches().to_dict("records"):
        t_snap = float(row["snapshot_t"])
        b_rec = livn.data.open(str(row["path"]))
        b_obs = np.asarray(
            livn.data.bin_spikes(b_rec, bin_size, groups=grid)
            .degrade(**deg, rng=deg_arg)
            .values,
            dtype=np.float32,
        ).T
        b_act = livn.data.bin_inputs(
            b_rec,
            bin_size,
            spatial=True,
            bounds=grid.bounds,
            modality=w.entry.actuation,
        )
        snap_bucket = snaps_by_t.setdefault(t_snap, {})
        entry = snap_bucket.setdefault(
            str(row["name"]),
            {
                "role": str(row["role"]),
                "actions": b_act,
                "totals": [],
                "by_stream": {},
                "obs": [],
            },
        )
        tot_val = float(b_obs.sum())
        stream_id = int(row.get("noise_stream", len(entry["totals"])))
        if stream_id in entry["by_stream"]:
            raise ValueError(
                f"Duplicate simulator stream_id={stream_id} at t={t_snap:g} for branch {row['name']!r}"
            )
        entry["totals"].append(tot_val)
        entry["by_stream"][stream_id] = tot_val
        entry["obs"].append(b_obs)

    snap_times = sorted(snaps_by_t)
    snap_histories: dict[float, History] = {}
    for t_snap in snap_times:
        end_bin = int(np.clip(round((t_snap - warmup) / bin_size), context, len(obs)))
        snap_histories[t_snap] = History(
            jnp.asarray(obs[end_bin - context : end_bin], dtype=jnp.float32),
            jnp.asarray(act[end_bin - context : end_bin], dtype=jnp.float32),
        )

    branch_names = list(snaps_by_t[snap_times[0]].keys())
    gt_summary: dict[str, dict[str, float]] = {}
    for bname in branch_names:
        all_totals = [
            tot for t_snap in snap_times for tot in snaps_by_t[t_snap][bname]["totals"]
        ]
        gt_summary[bname] = {
            "mean_total": float(np.mean(all_totals)),
            "std_total": float(np.std(all_totals)),
        }
    gt_by_ckpt: dict[float, dict[str, dict[int, float]]] = {
        t_snap: {
            bname: dict(snaps_by_t[t_snap][bname]["by_stream"])
            for bname in branch_names
        }
        for t_snap in snap_times
    }
    roles_by_name = {
        bname: str(snaps_by_t[snap_times[0]][bname]["role"]) for bname in branch_names
    }
    gt_per_ckpt_summary: dict[str, dict[str, Any]] = {}
    for t_snap in snap_times:
        q_s = gt_by_ckpt[t_snap]["quiet"]
        ckpt_gt: dict[str, Any] = {}
        for bname in branch_names:
            if bname == "quiet":
                continue
            b_s = gt_by_ckpt[t_snap][bname]
            common, diffs = _match_streams(b_s, q_s, t_snap=t_snap, bname=bname)
            ckpt_gt[bname] = {
                "gt_contrast": float(np.mean(diffs)),
                "gt_se": (
                    float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
                    if len(diffs) > 1
                    else None
                ),
                "n_streams": len(common),
                "stream_ids": common,
                "paired_diffs": [float(d) for d in diffs],
            }
        gt_per_ckpt_summary[f"{t_snap:g}"] = ckpt_gt
    gt_contrasts = {
        bname: float(
            np.mean(
                [
                    gt_per_ckpt_summary[f"{t:g}"][bname]["gt_contrast"]
                    for t in snap_times
                ]
            )
        )
        for bname in branch_names
        if bname != "quiet"
    }

    gt_pr = participation_ratio(test_obs)
    zone_voltage = _deep_world_zone_voltage(
        logged_rec, wdir, grid, warmup=warmup, bin_size=bin_size, n_bins=n_total
    )

    master_key = jax.random.key(seed)
    results: dict[str, Any] = {}
    fitted_models: dict[str, Any] = {}
    for mname, spec in _iter_model_specs(models):
        model_seed = _model_seed(mname)
        init_key, fit_key, sample_key = jax.random.split(
            jax.random.fold_in(master_key, model_seed), 3
        )
        if isinstance(spec, str):
            model = surrogates.make(
                spec,
                n_obs_channels,
                act.shape[-1],
                context=context,
                train_obs=train_obs,
                key=init_key,
            )
            should_fit = spec != "null"
        elif _is_model_instance(spec):
            model = spec
            should_fit = False
        elif isinstance(spec, type) or callable(spec):
            factory = (
                spec.make if hasattr(spec, "make") and callable(spec.make) else spec
            )
            model = _call_with_accepted_kwargs(
                factory,
                n_obs_channels,
                act.shape[-1],
                context=context,
                train_obs=train_obs,
                key=init_key,
            )
            should_fit = True
        else:
            raise TypeError(
                f"Unsupported model spec {spec!r}; pass a registered name, "
                "a class/factory callable, or a fitted surrogate instance."
            )

        t0 = time.perf_counter()
        if not should_fit:
            best_dev = _batch_nll(
                model, dev_batch, horizon=horizon, n_channels=n_obs_channels
            )
            best_step = 0
        elif hasattr(model, "fit") and callable(model.fit):
            fitted = _call_with_accepted_kwargs(
                model.fit,
                train_batch,
                val_batch=dev_batch,
                steps=steps,
                learning_rate=learning_rate,
                key=fit_key,
            )
            if fitted is not None:
                model = fitted
            best_dev = _batch_nll(
                model, dev_batch, horizon=horizon, n_channels=n_obs_channels
            )
            best_step = int(getattr(model, "step", steps))
        else:
            fit_res = fit_model(
                model,
                train_batch,
                val_batch=dev_batch,
                eval_every=eval_every,
                steps=steps,
                learning_rate=learning_rate,
                key=fit_key,
            )
            model = fit_res.model
            best_dev = _batch_nll(
                model, dev_batch, horizon=horizon, n_channels=n_obs_channels
            )
            best_step = int(getattr(getattr(fit_res, "state", None), "step", steps))
        t_fit = time.perf_counter() - t0
        if checkpoint_dir is not None and isinstance(model, eqx.Module):
            cdir = Path(checkpoint_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            eqx.tree_serialise_leaves(cdir / f"{mname}.eqx", model)
        test_nll = _batch_nll(
            model, test_batch, horizon=horizon, n_channels=n_obs_channels
        )

        is_null = isinstance(model, surrogates.EmpiricalNull) or bool(
            getattr(model, "is_stimulus_independent", False)
        )
        per_snap_pred: dict[float, dict[str, np.ndarray]] = {}
        rollout_prs: list[float] = []
        for s_idx, t_snap in enumerate(snap_times):
            per_snap_pred[t_snap] = {}
            for b_idx, bname in enumerate(branch_names):
                if is_null and bname != "quiet":
                    continue
                b_key = jax.random.fold_in(sample_key, s_idx * 100 + b_idx)
                b_act = jnp.asarray(
                    snaps_by_t[t_snap][bname]["actions"], dtype=jnp.float32
                )
                samples = sample_model(
                    model, snap_histories[t_snap], b_act, n_samples, key=b_key
                )
                samples_np = np.asarray(samples, dtype=np.float64)
                per_snap_pred[t_snap][bname] = np.sum(samples_np, axis=(-2, -1))
                if bname == "quiet" and samples_np.ndim == 3:
                    for traj in samples_np[: min(8, len(samples_np))]:
                        pr_val = participation_ratio(traj)
                        if pr_val > 0.0:
                            rollout_prs.append(pr_val)
            if is_null and "quiet" in per_snap_pred[t_snap]:
                for bname in branch_names:
                    if bname != "quiet":
                        per_snap_pred[t_snap][bname] = per_snap_pred[t_snap]["quiet"]

        pred_branches = {
            bname: {
                "mean_total": float(
                    np.mean([per_snap_pred[t][bname].mean() for t in snap_times])
                ),
                "std_total": float(
                    np.mean([per_snap_pred[t][bname].std() for t in snap_times])
                ),
            }
            for bname in branch_names
        }
        pred_by_ckpt = {
            t_snap: {
                bname: float(per_snap_pred[t_snap][bname].mean())
                for bname in branch_names
            }
            for t_snap in snap_times
        }
        scored = score_checkpoint_contrasts(
            gt_by_ckpt, pred_by_ckpt, roles_by_name, is_null=is_null
        )
        contrast_errors = scored["contrasts"]
        per_checkpoint = scored["per_checkpoint"]
        mean_mae = scored["mean_contrast_mae"]
        pooled_mae = scored["pooled_contrast_mae"]
        dec_metrics = scored["decision_metrics"]

        if is_null:
            ci_lo, ci_hi = mean_mae, mean_mae
        else:
            boot_rng = np.random.default_rng(seed + model_seed + 13)
            boot_maes = []
            for _ in range(200):
                # Reuse one resampled quiet mean per checkpoint across all active contrasts
                q_boot = {
                    t_snap: float(
                        per_snap_pred[t_snap]["quiet"][
                            boot_rng.integers(0, n_samples, size=n_samples)
                        ].mean()
                    )
                    for t_snap in snap_times
                }
                errs = []
                for bname in gt_contrasts:
                    ckpt_errs = []
                    for t_snap in snap_times:
                        bi = boot_rng.integers(0, n_samples, size=n_samples)
                        pred_c_k = (
                            float(per_snap_pred[t_snap][bname][bi].mean())
                            - q_boot[t_snap]
                        )
                        gt_c_k = float(
                            gt_per_ckpt_summary[f"{t_snap:g}"][bname]["gt_contrast"]
                        )
                        ckpt_errs.append(abs(pred_c_k - gt_c_k))
                    errs.append(float(np.mean(ckpt_errs)))
                boot_maes.append(float(np.mean(errs)))
            ci_lo, ci_hi = np.percentile(boot_maes, [2.5, 97.5])

        diverged = bool(
            not np.isfinite(mean_mae)
            or mean_mae > 1e6
            or any(
                not np.all(np.isfinite(per_snap_pred[t][b]))
                or float(np.max(np.abs(per_snap_pred[t][b]))) > 1e6
                for t in snap_times
                for b in branch_names
            )
        )
        pred_pr = float(np.mean(rollout_prs)) if rollout_prs else None
        pr_ratio = (
            round(pred_pr / gt_pr, 3) if pred_pr is not None and gt_pr > 1e-6 else None
        )

        state_probe_r2: float | None = None
        if zone_voltage is not None and len(train_batch.observations) > 0:

            def _first_step_features(
                batch: Any, key_seed: int, m: Any = model
            ) -> np.ndarray:
                k = jax.random.key(key_seed)
                if isinstance(m, eqx.Module):
                    return np.asarray(
                        jax.vmap(
                            lambda h, a, _m=m: sample_model(_m, h, a, 1, key=k)[0, 0]
                        )(batch.history, batch.actions),
                        dtype=np.float64,
                    )
                return np.asarray(
                    [
                        np.asarray(
                            sample_model(
                                m,
                                History(
                                    batch.history.observations[i],
                                    batch.history.actions[i],
                                ),
                                batch.actions[i],
                                1,
                                key=k,
                            )[0, 0],
                            dtype=np.float64,
                        )
                        for i in range(len(batch.observations))
                    ],
                    dtype=np.float64,
                )

            tr_feat = _first_step_features(train_batch, seed)
            te_feat = _first_step_features(test_batch, seed + 1)
            tr_v = np.asarray(
                zone_voltage[context : context + 2 * len(tr_feat) : 2][: len(tr_feat)],
                dtype=np.float64,
            )
            te_v = np.asarray(
                zone_voltage[i_dev + context : i_dev + context + 2 * len(te_feat) : 2][
                    : len(te_feat)
                ],
                dtype=np.float64,
            )
            if (
                len(tr_v) == len(tr_feat)
                and len(te_v) == len(te_feat)
                and len(te_v) > 2
            ):
                state_probe_r2 = round(_ridge_probe_r2(tr_feat, tr_v, te_feat, te_v), 4)

        fitted_models[mname] = model
        results[mname] = {
            "fit_s": round(t_fit, 2),
            "best_step": best_step,
            "dev_nll_per_bin_ch": round(best_dev, 5),
            "test_nll_per_bin_ch": round(test_nll, 5),
            "dev_nll_raw": float(best_dev),
            "test_nll_raw": float(test_nll),
            "branches": pred_branches,
            "contrasts": contrast_errors,
            "per_checkpoint": per_checkpoint,
            "rollout_totals": {
                f"{t_snap:g}": {
                    bname: [float(x) for x in per_snap_pred[t_snap][bname].tolist()]
                    for bname in branch_names
                }
                for t_snap in snap_times
            },
            "mean_contrast_mae": round(mean_mae, 2),
            "pooled_contrast_mae": round(pooled_mae, 2),
            "mae_ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
            "diverged": diverged,
            **dec_metrics,
            "pred_pr": round(pred_pr, 3) if pred_pr is not None else None,
            "pr_ratio": pr_ratio,
            "state_probe_r2": state_probe_r2,
            "ipc_mae": None,
            "ipc_culture_total": None,
            "ipc_surrogate_total": None,
        }

    ipc_controls: dict[str, Any] | None = None
    if w.ipc_dir is not None and fitted_models:
        from benchmarks.worlds.ipc import evaluate_paired_ipc

        ipc_report = evaluate_paired_ipc(
            w.ipc_dir,
            fitted_models,
            grid_x=grid_x,
            grid_y=grid_y,
            bin_size=bin_size,
            context=context,
            keep_channels=kept_channels if degradation == "channel_drop_50" else None,
            spike_thin=deg.get("spike_thin"),
            seed=seed,
        )
        ipc_controls = {
            "identity_mae": ipc_report["identity_control"]["ipc_mae"],
            "chance_total": ipc_report["chance_control"]["total"],
            "n_targets": ipc_report["n_targets"],
        }
        for mname, mrep in ipc_report["models"].items():
            if mname in results:
                results[mname]["ipc_mae"] = mrep["ipc_mae"]
                results[mname]["ipc_culture_total"] = mrep["culture_sums"]["total"]
                results[mname]["ipc_surrogate_total"] = mrep["surrogate_sums"]["total"]
                results[mname]["ipc_sums"] = {
                    "culture": mrep["culture_sums"],
                    "surrogate": mrep["surrogate_sums"],
                }

    fam_clean = str(manifest["family"]).replace("_regimes", "")
    return {
        "scoring_version": SCORING_VERSION,
        "world_dir": str(wdir),
        "family": manifest["family"],
        "loc": manifest["loc"],
        "circuit_id": f"{fam_clean}_loc{manifest['loc']}",
        "degradation": degradation,
        "kept_channels": kept_channels,
        "n_populated_channels": int(np.sum(obs.sum(axis=0) > 0)),
        "train_budget": (
            float(i_train_end * bin_size)
            if train_budget is not None
            else float(i_train * bin_size)
        ),
        "snapshot_times": snap_times,
        "bin_size": bin_size,
        "n_groups": n_obs_channels,
        "gt_pr": round(gt_pr, 3),
        "centroids": grid.centers.tolist(),
        "gt_branches": gt_summary,
        "gt_contrasts": gt_contrasts,
        "gt_per_checkpoint": gt_per_ckpt_summary,
        "gt_stream_totals": {
            f"{t_snap:g}": {
                bname: {
                    str(r): float(v)
                    for r, v in sorted(gt_by_ckpt[t_snap][bname].items())
                }
                for bname in branch_names
            }
            for t_snap in snap_times
        },
        "ipc_controls": ipc_controls,
        "models": results,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate forward forecasting, counterfactual interventions, and "
            "observation robustness over a frozen world."
        )
    )
    parser.add_argument("--world-dir", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=32)
    parser.add_argument(
        "--degradation",
        choices=("none", "channel_drop_50", "spike_thin_50"),
        default="none",
    )
    parser.add_argument(
        "--train-budget",
        type=float,
        default=None,
        help="Optional cap on training prefix duration for data-scaling curves",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional directory to save trained surrogate checkpoints (.eqx)",
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_world(
        args.world_dir,
        steps=args.steps,
        n_samples=args.n_samples,
        degradation=args.degradation,
        train_budget=args.train_budget,
        checkpoint_dir=args.checkpoint_dir,
    )
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
