from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.evaluation import SensitivityResult, score_predictions


def random_directions(size: int, count: int, seed: int) -> np.ndarray:
    """Sample unit vectors uniformly on the sphere in activity space."""
    if min(size, count) < 1:
        raise ValueError("The dimension and number of probes must be positive")
    directions = np.random.default_rng(seed).standard_normal((count, size))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def compare_gradients(
    simulator: np.ndarray,
    surrogate: np.ndarray,
    sensitivity: np.ndarray,
    predicted_sensitivity: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compare rows of v @ J. Each Jacobian is outputs by stimulus coordinates."""
    if simulator.shape != surrogate.shape or simulator.ndim != 2:
        raise ValueError("Expected matching output-by-input Jacobians")
    if sensitivity.ndim != 2 or sensitivity.shape[1] != simulator.shape[0]:
        raise ValueError("Expected one weight per output")
    if predicted_sensitivity is None:
        predicted_sensitivity = sensitivity
    if sensitivity.shape != predicted_sensitivity.shape:
        raise ValueError("Expected paired output directions")
    target = np.asarray(sensitivity, dtype=np.float64) @ simulator
    prediction = np.asarray(predicted_sensitivity, dtype=np.float64) @ surrogate
    if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
        raise ValueError("Non-finite stimulus gradient")
    nt = np.linalg.norm(target, axis=1)
    npred = np.linalg.norm(prediction, axis=1)
    valid = (nt > 1e-12) & (npred > 1e-12)
    cosine = np.full(len(target), np.nan)
    cosine[valid] = np.sum(target[valid] * prediction[valid], axis=1) / (
        nt[valid] * npred[valid]
    )
    active = np.abs(target) > 1e-12
    same = np.sign(target) == np.sign(prediction)
    agreement = np.full_like(cosine, np.nan)
    np.divide(
        (active & same).sum(axis=1),
        active.sum(axis=1),
        out=agreement,
        where=valid & active.any(axis=1),
    )
    return {
        "grad_cosine": cosine,
        "sign_agreement": agreement,
        "norm_simulator": nt,
        "norm_surrogate": npred,
    }


def _summary(metrics, index):
    cosine = metrics["grad_cosine"][index]
    valid = np.isfinite(cosine)
    signs = metrics["sign_agreement"][index]
    return {
        "n": len(cosine),
        "valid": int(valid.sum()),
        "grad_cosine": float(cosine[valid].mean()) if valid.any() else None,
        "sign_agreement": float(np.nanmean(signs))
        if np.isfinite(signs).any()
        else None,
        "zero_simulator": int((metrics["norm_simulator"][index] <= 1e-12).sum()),
        "zero_surrogate": int((metrics["norm_surrogate"][index] <= 1e-12).sum()),
    }


def score_jacobians(
    directory: Path, *, count: int = 1024, seed: int = 2027
) -> list[dict]:
    """Score a matched probe bank and every task, decoder and initial state."""
    manifest = json.loads((directory / "manifest.json").read_text())
    stimuli = manifest["stimuli"]
    tasks = manifest["task_keys"]
    with np.load(directory / "simulator.npz") as data:
        reference = dict(data)
    size = reference[next(iter(stimuli)) + "_response"].size
    probes = random_directions(size, count, seed)
    rows = []
    for name, fit in manifest["models"].items():
        with np.load(directory / f"{name}.npz") as data:
            for stimulus, info in stimuli.items():
                jac = reference[stimulus + "_jacobian"]
                pred = data[stimulus + "_jacobian"]
                v = reference[stimulus + "_sensitivity"]
                v_pred = data[stimulus + "_sensitivity"]
                if len(tasks) != len(v) or jac.shape != (size, np.size(info["input"])):
                    raise ValueError(f"Manifest does not match {stimulus}")
                common = {
                    "model": name,
                    "forward_nll": fit["forward_nll"],
                    "stimulus": stimulus,
                    "split": info["split"],
                }
                random_scores = compare_gradients(jac, pred, probes)
                rows.append(
                    {
                        **common,
                        "comparison": "random",
                        "task": "",
                        "decoder": "",
                        "state": "",
                        "probe_seed": seed,
                        **_summary(random_scores, slice(None)),
                    }
                )
                for label, weights in (("shared", None), ("end_to_end", v_pred)):
                    result = compare_gradients(jac, pred, v, weights)
                    for i, (task, decoder, state) in enumerate(tasks):
                        rows.append(
                            {
                                **common,
                                "comparison": label,
                                "task": task,
                                "decoder": decoder,
                                "state": state,
                                "probe_seed": "",
                                **_summary(result, slice(i, i + 1)),
                            }
                        )
    return rows


def stream_subset_sensitivity(
    studies: Mapping[str, Mapping[str, Any]],
    *,
    subset_ids: Sequence[int],
    full_ids: Sequence[int] | None = None,
    reference_key: str = "quiet",
    world_filter: Callable[[str, Mapping[str, Any]], bool] | None = None,
) -> SensitivityResult:
    """Compare a replicate-ID subset against the full set on saved Worlds studies."""
    subset = [int(i) for i in subset_ids]
    if not subset or len(set(subset)) != len(subset):
        raise ValueError(
            f"subset_ids must be a non-empty list of distinct ints, got {subset!r}"
        )
    full_list = [int(i) for i in full_ids] if full_ids is not None else None
    if full_list is not None:
        if len(set(full_list)) != len(full_list):
            raise ValueError(f"Duplicate IDs in full_ids: {full_list!r}")
        if not set(subset).issubset(set(full_list)):
            raise ValueError(
                f"subset_ids {subset!r} is not a subset of full_ids {full_list!r}"
            )

    selected_worlds = [
        (wid, st)
        for wid, st in sorted(studies.items())
        if world_filter is None or world_filter(wid, st)
    ]
    if not selected_worlds:
        return SensitivityResult(
            name="stream_subset_sensitivity",
            available=False,
            changed={"subset_ids": subset},
            fixed={"checkpoints": "fixed", "fits": "fixed", "rollouts": "fixed"},
            reason="No worlds matched world_filter",
        )

    for wid, st in selected_worlds:
        if "gt_stream_totals" not in st:
            return SensitivityResult(
                name="stream_subset_sensitivity",
                available=False,
                changed={"subset_ids": subset},
                fixed={"checkpoints": "fixed", "fits": "fixed", "rollouts": "fixed"},
                reason=f"World {wid!r} does not contain saved gt_stream_totals",
            )
        for mname, mres in st.get("models", {}).items():
            if "rollout_totals" not in mres:
                return SensitivityResult(
                    name="stream_subset_sensitivity",
                    available=False,
                    changed={"subset_ids": subset},
                    fixed={
                        "checkpoints": "fixed",
                        "fits": "fixed",
                        "rollouts": "fixed",
                    },
                    reason=f"World {wid!r} model {mname!r} does not contain saved rollout_totals",
                )

    per_model_signed: dict[str, list[float]] = {}
    per_model_base: dict[str, list[float]] = {}
    per_model_var: dict[str, list[float]] = {}
    per_world: dict[str, dict[str, Any]] = {}
    n_worlds_evaluable = 0
    n_winner_changes = 0

    for wid, st in selected_worlds:
        raw_gt = st["gt_stream_totals"]
        full_gt: dict[float, dict[str, dict[int, float]]] = {}
        sub_gt: dict[float, dict[str, dict[int, float]]] = {}
        for ckpt_s, branches in raw_gt.items():
            ckpt = float(ckpt_s)
            full_gt[ckpt] = {}
            sub_gt[ckpt] = {}
            for bname, smap in branches.items():
                int_map = {int(k): float(v) for k, v in smap.items()}
                if full_list is not None:
                    full_gt[ckpt][bname] = {
                        k: int_map[k] for k in full_list if k in int_map
                    }
                else:
                    full_gt[ckpt][bname] = int_map
                sub_gt[ckpt][bname] = {k: int_map[k] for k in subset if k in int_map}

        w_base: dict[str, float] = {}
        w_var: dict[str, float] = {}
        for mname, mres in st["models"].items():
            if mres.get("diverged"):
                continue
            is_null = mname == "null"
            pred_by_u = {
                float(ckpt_s): {
                    bname: float(np.mean(vals)) for bname, vals in branches.items()
                }
                for ckpt_s, branches in mres["rollout_totals"].items()
            }
            s_full = score_predictions(
                full_gt,
                pred_by_u,
                reference_key=reference_key,
                analytic_zero=is_null,
                expected_ids=full_list,
            )
            s_sub = score_predictions(
                sub_gt,
                pred_by_u,
                reference_key=reference_key,
                analytic_zero=is_null,
                expected_ids=subset,
            )
            mae_f = s_full["mean_contrast_mae"]
            mae_s = s_sub["mean_contrast_mae"]
            per_model_base.setdefault(mname, []).append(mae_f)
            per_model_var.setdefault(mname, []).append(mae_s)
            per_model_signed.setdefault(mname, []).append(mae_s - mae_f)
            if not is_null:
                w_base[mname] = mae_f
                w_var[mname] = mae_s

        if w_base and w_var:
            n_worlds_evaluable += 1
            b_win = min(w_base, key=lambda k: (w_base[k], k))
            v_win = min(w_var, key=lambda k: (w_var[k], k))
            changed_w = b_win != v_win
            if changed_w:
                n_winner_changes += 1
            per_world[wid] = {
                "evaluable": True,
                "baseline_winner": b_win,
                "variant_winner": v_win,
                "winner_changed": changed_w,
            }
        else:
            per_world[wid] = {
                "evaluable": False,
                "baseline_winner": None,
                "variant_winner": None,
                "winner_changed": None,
            }

    baseline_med = {m: float(np.median(v)) for m, v in per_model_base.items()}
    variant_med = {m: float(np.median(v)) for m, v in per_model_var.items()}
    median_signed_delta = {m: float(np.median(v)) for m, v in per_model_signed.items()}
    median_abs_delta = {
        m: float(np.median(np.abs(v))) for m, v in per_model_signed.items()
    }
    return SensitivityResult(
        name="stream_subset_sensitivity",
        available=True,
        changed={
            "subset_ids": subset,
            "full_ids": full_list if full_list is not None else "all",
        },
        fixed={"checkpoints": "fixed", "fits": "fixed", "rollouts": "fixed"},
        baseline=baseline_med,
        variant=variant_med,
        paired_deltas=median_signed_delta,
        n_eligible_baseline=n_worlds_evaluable,
        n_eligible_variant=n_worlds_evaluable,
        n_paired=n_worlds_evaluable,
        winner_changed=(n_winner_changes > 0) if n_worlds_evaluable > 0 else None,
        reason=(
            f"{n_winner_changes}/{n_worlds_evaluable} evaluable worlds changed winning model"
        ),
        details={
            "n_worlds_selected": len(selected_worlds),
            "n_worlds_evaluable": n_worlds_evaluable,
            "n_winner_changes": n_winner_changes,
            "median_abs_delta": median_abs_delta,
            "per_world": per_world,
        },
    )


def target_scale_comparison(
    studies_by_condition: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    reference_condition: str = "none",
) -> dict[str, Any]:
    """Report target contrast scale changes across observation conditions."""
    if reference_condition not in studies_by_condition:
        raise ValueError(f"Missing reference condition {reference_condition!r}")
    ref_studies = studies_by_condition[reference_condition]

    def _null_mae(study: Mapping[str, Any]) -> float:
        contrasts = study["models"]["null"]["contrasts"]
        return float(np.mean([float(v["abs_err"]) for v in contrasts.values()]))

    ref_scales = {w: _null_mae(st) for w, st in ref_studies.items()}
    summary: dict[str, Any] = {}
    for cond, st_map in studies_by_condition.items():
        ratios = []
        scales = []
        for w, st in sorted(st_map.items()):
            sc = _null_mae(st)
            scales.append(sc)
            if w in ref_scales and ref_scales[w] > 1e-12:
                ratios.append(sc / ref_scales[w])
        summary[cond] = {
            "n_worlds": len(scales),
            "n_worlds_with_ratio": len(ratios),
            "median_target_scale": float(np.median(scales)) if scales else None,
            "median_ratio_to_reference": (float(np.median(ratios)) if ratios else None),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    rows = score_jacobians(args.directory, count=args.count, seed=args.seed)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
