from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

__all__ = [
    "SensitivityResult",
]


def _extract_finite(
    mapping: Mapping[str, Any],
    score_key: str | None,
) -> tuple[dict[str, float], tuple[str, ...]]:
    valid: dict[str, float] = {}
    excluded: list[str] = []
    for k in sorted(mapping.keys()):
        raw = (
            mapping[k].get(score_key)
            if score_key is not None and isinstance(mapping[k], Mapping)
            else mapping[k]
        )
        if isinstance(raw, (bool, np.bool_)):
            excluded.append(k)
            continue
        if isinstance(raw, (int, float, np.number)) and np.isfinite(float(raw)):
            valid[k] = float(raw)
        else:
            excluded.append(k)
    return valid, tuple(excluded)


@dataclasses.dataclass(frozen=True)
class SensitivityResult:
    name: str
    available: bool
    changed: dict[str, Any]
    fixed: dict[str, Any]
    baseline: Any = None
    variant: Any = None
    paired_deltas: dict[str, float] = dataclasses.field(default_factory=dict)
    n_eligible_baseline: int = 0
    n_eligible_variant: int = 0
    n_paired: int = 0
    baseline_excluded: tuple[str, ...] = ()
    variant_excluded: tuple[str, ...] = ()
    baseline_winner: str | None = None
    variant_winner: str | None = None
    winner_changed: bool | None = None
    common_winner_changed: bool | None = None
    reason: str = ""
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def run(
        cls,
        outcomes: Any,
        baseline_fn: Callable[[Any], Mapping[str, Any]],
        variant_fn: Callable[[Any], Mapping[str, Any]],
        *,
        name: str,
        changed: Mapping[str, Any],
        fixed: Mapping[str, Any] | None = None,
        score_key: str | None = None,
        lower_is_better: bool = True,
    ) -> SensitivityResult:
        fixed_dict = dict(fixed or {})
        changed_dict = dict(changed)
        try:
            base_raw = dict(baseline_fn(outcomes))
            var_raw = dict(variant_fn(outcomes))
        except KeyError as exc:
            return cls(
                name=name,
                available=False,
                changed=changed_dict,
                fixed=fixed_dict,
                reason=f"Required saved observation unavailable: {exc}",
            )

        base_valid, base_excl = _extract_finite(base_raw, score_key)
        var_valid, var_excl = _extract_finite(var_raw, score_key)
        common = sorted(set(base_valid) & set(var_valid))
        deltas = {k: float(var_valid[k] - base_valid[k]) for k in common}

        sign = 1.0 if lower_is_better else -1.0
        base_win = (
            min(base_valid, key=lambda k: (base_valid[k] * sign, k))
            if base_valid
            else None
        )
        var_win = (
            min(var_valid, key=lambda k: (var_valid[k] * sign, k))
            if var_valid
            else None
        )
        winner_changed = (
            base_win != var_win
            if (base_win is not None or var_win is not None)
            else None
        )
        common_win_changed: bool | None = None
        if common:
            c_base = min(common, key=lambda k: (base_valid[k] * sign, k))
            c_var = min(common, key=lambda k: (var_valid[k] * sign, k))
            common_win_changed = c_base != c_var

        return cls(
            name=name,
            available=True,
            changed=changed_dict,
            fixed=fixed_dict,
            baseline=base_raw,
            variant=var_raw,
            paired_deltas=deltas,
            n_eligible_baseline=len(base_valid),
            n_eligible_variant=len(var_valid),
            n_paired=len(common),
            baseline_excluded=base_excl,
            variant_excluded=var_excl,
            baseline_winner=base_win,
            variant_winner=var_win,
            winner_changed=winner_changed,
            common_winner_changed=common_win_changed,
        )
