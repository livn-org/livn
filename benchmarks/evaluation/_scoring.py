from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from benchmarks.evaluation._matching import EffectSummary, _validate_unit_action_grid

__all__ = [
    "SelectionOutcome",
    "SelectionSummary",
    "decision_metrics",
    "score_predictions",
]

_DEFAULT_TIE_TOL = 1e-9
_DEFAULT_RANGE_TOL = 1e-9


@dataclasses.dataclass(frozen=True)
class SelectionOutcome:
    selected: str
    selected_valid: bool
    selected_select_score: float
    selected_eval_score: float | None
    best: str | None
    best_eval_score: float | None
    regret: float | None
    eligible: tuple[str, ...]
    excluded: tuple[str, ...]
    select_ties: tuple[str, ...]
    eval_ties: tuple[str, ...]

    @classmethod
    def from_candidates(
        cls,
        candidates: Mapping[str, Mapping[str, Any]],
        *,
        select_key: str,
        eval_key: str | Callable[[Mapping[str, Any]], float | None],
        lower_is_better_select: bool = True,
        lower_is_better_eval: bool = True,
        valid_fn: Callable[[Mapping[str, Any]], bool] | None = None,
        atol: float = 1e-12,
    ) -> SelectionOutcome:
        if not candidates:
            raise ValueError("candidates must be non-empty")

        sel_sign = 1.0 if lower_is_better_select else -1.0
        sel_scores: dict[str, float] = {}
        for name, rec in candidates.items():
            val = rec.get(select_key)
            if val is None or not np.isfinite(float(val)):
                raise ValueError(
                    f"Missing or non-finite selection score {select_key!r} for {name!r}"
                )
            sel_scores[name] = float(val)

        best_sel_obj = min(sel_scores[n] * sel_sign for n in sel_scores)
        select_ties = tuple(
            sorted(
                n
                for n, v in sel_scores.items()
                if abs(v * sel_sign - best_sel_obj) <= atol
            )
        )
        selected = select_ties[0]

        def _eval_of(rec: Mapping[str, Any]) -> float | None:
            raw: Any = rec.get(eval_key) if isinstance(eval_key, str) else eval_key(rec)
            if raw is None:
                return None
            val = float(raw)
            return val if np.isfinite(val) else None

        eligible: list[str] = []
        excluded: list[str] = []
        eval_scores: dict[str, float] = {}
        for name in sorted(candidates):
            rec = candidates[name]
            ok = True if valid_fn is None else bool(valid_fn(rec))
            ev = _eval_of(rec) if ok else None
            if ok and ev is not None:
                eligible.append(name)
                eval_scores[name] = ev
            else:
                excluded.append(name)

        eval_sign = 1.0 if lower_is_better_eval else -1.0
        if not eval_scores:
            return cls(
                selected=selected,
                selected_valid=False,
                selected_select_score=sel_scores[selected],
                selected_eval_score=None,
                best=None,
                best_eval_score=None,
                regret=None,
                eligible=(),
                excluded=tuple(excluded),
                select_ties=select_ties,
                eval_ties=(),
            )

        best_eval_obj = min(eval_scores[n] * eval_sign for n in eval_scores)
        eval_ties = tuple(
            sorted(
                n
                for n, v in eval_scores.items()
                if abs(v * eval_sign - best_eval_obj) <= atol
            )
        )
        best = eval_ties[0]
        best_eval = eval_scores[best]

        chosen_eval = eval_scores.get(selected)
        selected_valid = chosen_eval is not None
        if chosen_eval is None:
            regret: float | None = None
        else:
            raw_regret = (
                float(chosen_eval - best_eval)
                if lower_is_better_eval
                else float(best_eval - chosen_eval)
            )
            regret = 0.0 if abs(raw_regret) <= atol else raw_regret

        return cls(
            selected=selected,
            selected_valid=selected_valid,
            selected_select_score=sel_scores[selected],
            selected_eval_score=chosen_eval,
            best=best,
            best_eval_score=best_eval,
            regret=regret,
            eligible=tuple(eligible),
            excluded=tuple(excluded),
            select_ties=select_ties,
            eval_ties=eval_ties,
        )


@dataclasses.dataclass(frozen=True)
class SelectionSummary:
    n_total: int
    n_evaluable: int
    n_failures: int
    n_misses: int
    miss_rate: float | None
    mean_regret_all: float | None
    median_regret_all: float | None
    mean_regret_misses: float | None
    median_regret_misses: float | None
    iqr_regret_misses: tuple[float, float] | None

    @classmethod
    def from_outcomes(
        cls,
        outcomes: Sequence[SelectionOutcome],
    ) -> SelectionSummary:
        n_total = len(outcomes)
        valid_regrets = [o.regret for o in outcomes if o.regret is not None]
        n_evaluable = len(valid_regrets)
        n_failures = n_total - n_evaluable
        miss_regrets = [r for r in valid_regrets if r > 0.0]
        n_misses = len(miss_regrets)

        if n_evaluable == 0:
            return cls(
                n_total=n_total,
                n_evaluable=0,
                n_failures=n_failures,
                n_misses=0,
                miss_rate=None,
                mean_regret_all=None,
                median_regret_all=None,
                mean_regret_misses=None,
                median_regret_misses=None,
                iqr_regret_misses=None,
            )

        arr_all = np.asarray(valid_regrets, dtype=np.float64)
        if miss_regrets:
            arr_miss = np.asarray(miss_regrets, dtype=np.float64)
            q1, med_m, q3 = np.percentile(arr_miss, [25, 50, 75])
            mean_m: float | None = float(np.mean(arr_miss))
            iqr_m: tuple[float, float] | None = (float(q1), float(q3))
            med_miss: float | None = float(med_m)
        else:
            mean_m = None
            med_miss = None
            iqr_m = None

        return cls(
            n_total=n_total,
            n_evaluable=n_evaluable,
            n_failures=n_failures,
            n_misses=n_misses,
            miss_rate=float(n_misses / n_evaluable),
            mean_regret_all=float(np.mean(arr_all)),
            median_regret_all=float(np.median(arr_all)),
            mean_regret_misses=mean_m,
            median_regret_misses=med_miss,
            iqr_regret_misses=iqr_m,
        )


def decision_metrics(
    contrasts: Mapping[str, Mapping[str, Any]],
    *,
    reference_value: float = 0.0,
    objective: str = "maximize",
    target_fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    tie_tol: float = _DEFAULT_TIE_TOL,
    range_tol: float = _DEFAULT_RANGE_TOL,
) -> dict[str, Any]:
    if objective not in ("maximize", "minimize", "target_matching"):
        raise ValueError(
            f"objective must be 'maximize', 'minimize', or 'target_matching', got {objective!r}"
        )
    active_keys = sorted(contrasts.keys())
    names = ["_reference", *active_keys]
    gt_raw = np.asarray(
        [
            float(reference_value),
            *[float(contrasts[k]["gt_contrast"]) for k in active_keys],
        ],
        dtype=np.float64,
    )
    pred_raw = np.asarray(
        [
            float(reference_value),
            *[float(contrasts[k]["pred_contrast"]) for k in active_keys],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(gt_raw)):
        raise ValueError("Non-finite ground-truth contrast in decision_metrics")
    if not np.all(np.isfinite(pred_raw)):
        raise ValueError("Non-finite predicted contrast in decision_metrics")

    sign = -1.0 if objective == "minimize" else 1.0
    gt = gt_raw * sign
    pred = pred_raw * sign

    best_gt = float(np.max(gt))
    worst_gt = float(np.min(gt))
    span = best_gt - worst_gt

    gt_optima = [
        names[i]
        for i in range(len(gt))
        if np.isclose(gt[i], best_gt, rtol=0.0, atol=tie_tol)
    ]
    best_pred = float(np.max(pred))
    tied_pred = [
        i
        for i in range(len(pred))
        if np.isclose(pred[i], best_pred, rtol=0.0, atol=tie_tol)
    ]

    if span <= range_tol or len(gt) < 2:
        return {
            "decision_regret": 0.0,
            "ranking_tau": 0.0,
            "top1_acc": 1.0,
            "target_range": float(span),
            "is_informative": False,
            "gt_optima": tuple(gt_optima),
            "pred_optima": tuple(names[i] for i in tied_pred),
        }

    if objective == "target_matching":
        regrets: list[float] = []
        for frac in target_fractions:
            target = worst_gt + float(frac) * span
            chosen = int(np.argmin(np.abs(pred - target)))
            errs = np.abs(gt - target)
            err_min = float(np.min(errs))
            err_max = float(np.max(errs))
            denom = err_max - err_min
            if denom > range_tol:
                regrets.append(float((errs[chosen] - err_min) / denom))
        regret = float(np.mean(regrets)) if regrets else 0.0
    else:
        chosen_gt = float(np.mean(gt[tied_pred]))
        regret = float((best_gt - chosen_gt) / span)

    all_tied = float(np.max(pred) - np.min(pred)) <= tie_tol
    if all_tied:
        top1 = 0.0
    else:
        n_opt_tied = sum(
            1 for i in tied_pred if np.isclose(gt[i], best_gt, rtol=0.0, atol=tie_tol)
        )
        top1 = float(n_opt_tied / len(tied_pred))

    concordant = 0
    discordant = 0
    n_pairs = 0
    n = len(gt)
    for i in range(n):
        for j in range(i + 1, n):
            dg = gt[i] - gt[j]
            dp = pred[i] - pred[j]
            if abs(dg) <= tie_tol:
                continue
            n_pairs += 1
            if abs(dp) <= tie_tol:
                continue
            if dg * dp > 0:
                concordant += 1
            else:
                discordant += 1
    tau = float((concordant - discordant) / n_pairs) if n_pairs > 0 else 0.0

    return {
        "decision_regret": float(regret),
        "ranking_tau": float(tau),
        "top1_acc": float(top1),
        "target_range": float(span),
        "is_informative": True,
        "gt_optima": tuple(gt_optima),
        "pred_optima": tuple(names[i] for i in tied_pred),
    }


def score_predictions(
    gt_by_unit: Mapping[Any, Mapping[str, Mapping[Any, float]]],
    pred_by_unit: Mapping[Any, Mapping[str, float]],
    *,
    roles: Mapping[str, str] | None = None,
    reference_key: str = "quiet",
    analytic_zero: bool = False,
    expected_ids: Sequence[Any] | None = None,
    objective: str = "target_matching",
) -> dict[str, Any]:
    units, active_names = _validate_unit_action_grid(
        gt_by_unit, reference_key=reference_key, label="gt_by_unit"
    )
    if set(pred_by_unit.keys()) != set(units):
        missing = sorted(set(units) - set(pred_by_unit.keys()))
        extra = sorted(set(pred_by_unit.keys()) - set(units))
        raise ValueError(
            f"Prediction units disagree with ground-truth units: "
            f"missing={missing!r}, extra={extra!r}"
        )
    if not analytic_zero:
        pred_units, pred_active = _validate_unit_action_grid(
            pred_by_unit, reference_key=reference_key, label="pred_by_unit"
        )
        if pred_units != units or pred_active != active_names:
            raise ValueError(
                f"Prediction action grid disagrees with ground-truth action grid: "
                f"expected={active_names!r}, got={pred_active!r}"
            )

    per_unit: dict[Any, dict[str, dict[str, Any]]] = {}
    unit_decisions: dict[Any, dict[str, Any]] = {}
    gt_per_unit: dict[Any, dict[str, dict[str, Any]]] = {}

    for unit in units:
        q_gt = gt_by_unit[unit][reference_key]
        pred_q = float(pred_by_unit[unit][reference_key])
        if not analytic_zero and not np.isfinite(pred_q):
            raise ValueError(
                f"Non-finite reference prediction for unit {unit!r}: {pred_q!r}"
            )
        unit_contrasts: dict[str, dict[str, Any]] = {}
        gt_per_unit[unit] = {}

        for name in active_names:
            eff = EffectSummary.from_replicates(
                gt_by_unit[unit][name],
                q_gt,
                mode="paired",
                expected_ids=expected_ids,
            )
            gt_per_unit[unit][name] = {
                "gt_contrast": eff.difference,
                "gt_se": eff.se,
                "gt_sd": eff.sd,
                "n_streams": eff.n_paired,
                "stream_ids": list(eff.matched_ids),
                "paired_diffs": list(eff.paired_differences or ()),
            }
            if analytic_zero:
                pred_c = 0.0
            else:
                pred_v = float(pred_by_unit[unit][name])
                if not np.isfinite(pred_v):
                    raise ValueError(
                        f"Non-finite prediction for unit {unit!r}, action {name!r}: {pred_v!r}"
                    )
                pred_c = pred_v - pred_q
            row: dict[str, Any] = {
                "pred_contrast": pred_c,
                "gt_contrast": eff.difference,
                "abs_err": abs(pred_c - eff.difference),
            }
            if roles is not None and name in roles:
                row["role"] = roles[name]
            unit_contrasts[name] = row

        per_unit[unit] = unit_contrasts
        unit_decisions[unit] = decision_metrics(unit_contrasts, objective=objective)

    contrast_errors: dict[str, dict[str, Any]] = {}
    for name in active_names:
        pred_cs = [per_unit[u][name]["pred_contrast"] for u in units]
        gt_cs = [per_unit[u][name]["gt_contrast"] for u in units]
        abs_errs = [per_unit[u][name]["abs_err"] for u in units]
        mean_pred_c = float(np.mean(pred_cs))
        mean_gt_c = float(np.mean(gt_cs))
        entry: dict[str, Any] = {
            "pred_contrast": mean_pred_c,
            "gt_contrast": mean_gt_c,
            "abs_err": float(np.mean(abs_errs)),
            "pooled_abs_err": abs(mean_pred_c - mean_gt_c),
        }
        if roles is not None and name in roles:
            entry["role"] = roles[name]
        contrast_errors[name] = entry

    mean_mae = float(np.mean([v["abs_err"] for v in contrast_errors.values()]))
    pooled_mae = float(np.mean([v["pooled_abs_err"] for v in contrast_errors.values()]))

    informative = [
        unit_decisions[u] for u in units if unit_decisions[u]["is_informative"]
    ]
    if informative:
        dec_avg: dict[str, Any] = {
            k: float(np.mean([d[k] for d in informative]))
            for k in ("decision_regret", "ranking_tau", "top1_acc")
        }
        dec_avg["is_informative"] = True
    else:
        dec_avg = {
            "decision_regret": 0.0,
            "ranking_tau": 0.0,
            "top1_acc": 1.0,
            "is_informative": False,
        }
    dec_avg["n_informative_units"] = len(informative)
    dec_avg["n_units"] = len(units)

    return {
        "gt_per_unit": gt_per_unit,
        "per_unit": per_unit,
        "unit_decisions": unit_decisions,
        "contrasts": contrast_errors,
        "mean_contrast_mae": mean_mae,
        "pooled_contrast_mae": pooled_mae,
        "decision_metrics": dec_avg,
    }
