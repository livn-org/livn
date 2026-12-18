from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "EffectSummary",
    "MatchResult",
    "PairedSummary",
]


def _sample_sd(samples: np.ndarray) -> float | None:
    return float(np.std(samples, ddof=1)) if len(samples) > 1 else None


def _as_id_map(
    obs: Mapping[Any, float] | Sequence[tuple[Any, float]],
    *,
    label: str,
) -> dict[Any, float]:
    items = list(obs.items()) if isinstance(obs, Mapping) else list(obs)
    out: dict[Any, float] = {}
    duplicates: list[Any] = []
    for k, v in items:
        if k in out:
            duplicates.append(k)
        fv = float(v)
        if not np.isfinite(fv):
            raise ValueError(f"Non-finite value {v!r} for replicate {k!r} in {label}")
        out[k] = fv
    if duplicates:
        raise ValueError(f"Duplicate replicate ID(s) in {label}: {duplicates!r}")
    return out


def _validate_unit_action_grid(
    by_unit: Mapping[Any, Mapping[str, Any]],
    *,
    reference_key: str,
    label: str,
) -> tuple[list[Any], list[str]]:
    units = sorted(by_unit.keys())
    if not units:
        raise ValueError(f"{label} must contain at least one unit")
    first_keys = set(by_unit[units[0]].keys())
    if reference_key not in first_keys:
        raise ValueError(
            f"Reference condition {reference_key!r} missing from {label} unit {units[0]!r}"
        )
    for unit in units[1:]:
        u_keys = set(by_unit[unit].keys())
        if u_keys != first_keys:
            missing = sorted(first_keys - u_keys)
            extra = sorted(u_keys - first_keys)
            raise ValueError(
                f"Inconsistent action set in {label} for unit {unit!r}: "
                f"missing={missing!r}, extra={extra!r}"
            )
    active = sorted(k for k in first_keys if k != reference_key)
    if not active:
        raise ValueError(f"{label} must contain at least one non-reference condition")
    return units, active


@dataclasses.dataclass(frozen=True)
class MatchResult:
    mode: str
    treatment_ids: tuple[Any, ...]
    reference_ids: tuple[Any, ...]
    matched_ids: tuple[Any, ...]
    missing_in_treatment: tuple[Any, ...]
    missing_in_reference: tuple[Any, ...]
    extra_ids: tuple[Any, ...]
    treatment_values: np.ndarray
    reference_values: np.ndarray

    @classmethod
    def from_replicates(
        cls,
        treatment: Mapping[Any, float] | Sequence[tuple[Any, float]],
        reference: Mapping[Any, float] | Sequence[tuple[Any, float]],
        *,
        mode: str = "paired",
        expected_ids: Sequence[Any] | None = None,
        allow_partial: bool = False,
    ) -> MatchResult:
        if mode not in ("paired", "independent"):
            raise ValueError(f"mode must be 'paired' or 'independent', got {mode!r}")

        t_map = _as_id_map(treatment, label="treatment")
        r_map = _as_id_map(reference, label="reference")
        if not t_map:
            raise ValueError("Treatment replicate set is empty")
        if not r_map:
            raise ValueError("Reference replicate set is empty")

        t_keys = set(t_map)
        r_keys = set(r_map)
        missing_t: tuple[Any, ...] = tuple(sorted(r_keys - t_keys))
        missing_r: tuple[Any, ...] = tuple(sorted(t_keys - r_keys))
        extra: tuple[Any, ...] = ()

        if expected_ids is not None:
            exp_list = list(expected_ids)
            if len(set(exp_list)) != len(exp_list):
                raise ValueError(f"Duplicate keys in expected_ids: {exp_list!r}")
            exp_set = set(exp_list)
            extra = tuple(sorted((t_keys | r_keys) - exp_set))
            missing_exp_t = tuple(sorted(exp_set - t_keys))
            missing_exp_r = tuple(sorted(exp_set - r_keys))
            if extra:
                raise ValueError(
                    f"Unexpected replicate ID(s) not in expected_ids: {extra!r}"
                )
            if not allow_partial and (missing_exp_t or missing_exp_r):
                raise ValueError(
                    f"Missing expected replicate ID(s): "
                    f"treatment missing {missing_exp_t!r}, reference missing {missing_exp_r!r}"
                )

        if mode == "paired":
            matched = tuple(sorted(t_keys & r_keys))
            if not allow_partial and (missing_t or missing_r):
                raise ValueError(
                    f"Unmatched replicate IDs in paired comparison: "
                    f"missing in treatment={missing_t!r}, missing in reference={missing_r!r}"
                )
            if not matched:
                raise ValueError(
                    f"Disjoint replicate IDs in paired comparison: "
                    f"treatment={sorted(t_keys)!r}, reference={sorted(r_keys)!r}"
                )
            return cls(
                mode=mode,
                treatment_ids=tuple(sorted(t_keys)),
                reference_ids=tuple(sorted(r_keys)),
                matched_ids=matched,
                missing_in_treatment=missing_t,
                missing_in_reference=missing_r,
                extra_ids=extra,
                treatment_values=np.asarray(
                    [t_map[k] for k in matched], dtype=np.float64
                ),
                reference_values=np.asarray(
                    [r_map[k] for k in matched], dtype=np.float64
                ),
            )

        t_sorted = tuple(sorted(t_keys))
        r_sorted = tuple(sorted(r_keys))
        return cls(
            mode=mode,
            treatment_ids=t_sorted,
            reference_ids=r_sorted,
            matched_ids=(),
            missing_in_treatment=missing_t,
            missing_in_reference=missing_r,
            extra_ids=extra,
            treatment_values=np.asarray([t_map[k] for k in t_sorted], dtype=np.float64),
            reference_values=np.asarray([r_map[k] for k in r_sorted], dtype=np.float64),
        )


@dataclasses.dataclass(frozen=True)
class PairedSummary:
    n: int
    mean: float
    sd: float | None
    se: float | None
    differences: tuple[float, ...]

    @classmethod
    def from_differences(
        cls,
        diffs_or_treatment: Sequence[float] | Mapping[Any, float],
        reference: Mapping[Any, float] | None = None,
        *,
        expected_ids: Sequence[Any] | None = None,
    ) -> PairedSummary:
        if reference is not None:
            if not isinstance(diffs_or_treatment, Mapping):
                raise TypeError(
                    "When reference is provided, treatment must be a mapping of replicate IDs"
                )
            m = MatchResult.from_replicates(
                diffs_or_treatment,
                reference,
                mode="paired",
                expected_ids=expected_ids,
            )
            diffs = m.treatment_values - m.reference_values
        elif isinstance(diffs_or_treatment, Mapping):
            keys = set(diffs_or_treatment.keys())
            if expected_ids is not None:
                exp = set(expected_ids)
                if keys != exp:
                    raise ValueError(
                        f"Precomputed difference keys mismatch: "
                        f"missing={sorted(exp - keys)!r}, extra={sorted(keys - exp)!r}"
                    )
            diffs = np.asarray(
                [float(diffs_or_treatment[k]) for k in sorted(keys)],
                dtype=np.float64,
            )
        else:
            diffs = np.asarray(diffs_or_treatment, dtype=np.float64).ravel()

        n = len(diffs)
        if n == 0:
            raise ValueError("Cannot summarise an empty sequence of paired differences")
        if not np.all(np.isfinite(diffs)):
            raise ValueError("Non-finite value in paired differences")
        sd = _sample_sd(diffs)
        se = float(sd / np.sqrt(n)) if sd is not None else None
        return cls(
            n=n,
            mean=float(np.mean(diffs)),
            sd=sd,
            se=se,
            differences=tuple(float(d) for d in diffs),
        )


@dataclasses.dataclass(frozen=True)
class EffectSummary:
    mode: str
    n_treatment: int
    n_reference: int
    n_paired: int
    matched_ids: tuple[Any, ...]
    difference: float
    sd: float | None
    se: float | None
    relative_effect: float | None
    paired_differences: tuple[float, ...] | None

    @classmethod
    def from_replicates(
        cls,
        treatment: Mapping[Any, float] | Sequence[tuple[Any, float]],
        reference: Mapping[Any, float] | Sequence[tuple[Any, float]],
        *,
        mode: str = "paired",
        expected_ids: Sequence[Any] | None = None,
        allow_partial: bool = False,
        relative: bool = False,
        zero_reference: str = "none",
    ) -> EffectSummary:
        if zero_reference not in ("none", "nan", "raise"):
            raise ValueError(
                f"zero_reference must be 'none', 'nan', or 'raise', got {zero_reference!r}"
            )

        matched = MatchResult.from_replicates(
            treatment,
            reference,
            mode=mode,
            expected_ids=expected_ids,
            allow_partial=allow_partial,
        )
        if mode == "paired":
            ps = PairedSummary.from_differences(
                matched.treatment_values - matched.reference_values
            )
            diff_mean = ps.mean
            sd = ps.sd
            se = ps.se
            paired_tuple: tuple[float, ...] | None = ps.differences
        else:
            t_vals = matched.treatment_values
            r_vals = matched.reference_values
            diff_mean = float(np.mean(t_vals) - np.mean(r_vals))
            n_t, n_r = len(t_vals), len(r_vals)
            if n_t > 1 and n_r > 1:
                vt = float(np.var(t_vals, ddof=1))
                vr = float(np.var(r_vals, ddof=1))
                se = float(np.sqrt(vt / n_t + vr / n_r))
                sd = float(np.sqrt(vt + vr))
            else:
                sd = None
                se = None
            paired_tuple = None

        rel_val: float | None = None
        if relative:
            ref_mean = float(np.mean(matched.reference_values))
            if abs(ref_mean) <= 1e-12:
                if zero_reference == "raise":
                    raise ZeroDivisionError(
                        "Reference mean is zero; relative effect is undefined"
                    )
                rel_val = float("nan") if zero_reference == "nan" else None
            else:
                rel_val = float(diff_mean / abs(ref_mean))

        return cls(
            mode=mode,
            n_treatment=len(matched.treatment_values),
            n_reference=len(matched.reference_values),
            n_paired=len(matched.matched_ids),
            matched_ids=matched.matched_ids,
            difference=diff_mean,
            sd=sd,
            se=se,
            relative_effect=rel_val,
            paired_differences=paired_tuple,
        )
