from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import numpy as np

__all__ = [
    "CheckStatus",
    "DiagnosticRecord",
]


class CheckStatus(StrEnum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"
    INAPPLICABLE = "inapplicable"


def _canonical_events(events: Sequence[Any] | np.ndarray) -> list[tuple[Any, ...]]:
    if isinstance(events, np.ndarray):
        if events.size == 0:
            return []
        if events.ndim == 1:
            return [(x.item() if isinstance(x, np.generic) else x,) for x in events]
        return [
            tuple(x.item() if isinstance(x, np.generic) else x for x in row)
            for row in events
        ]
    out: list[tuple[Any, ...]] = []
    for item in events:
        if isinstance(item, np.ndarray):
            out.append(
                tuple(
                    x.item() if isinstance(x, np.generic) else x for x in item.ravel()
                )
            )
        elif isinstance(item, (tuple, list)):
            out.append(
                tuple(x.item() if isinstance(x, np.generic) else x for x in item)
            )
        else:
            out.append((item.item() if isinstance(item, np.generic) else item,))
    return out


def _compare_events(
    a: list[tuple[Any, ...]],
    b: list[tuple[Any, ...]],
    *,
    ordered: bool = False,
) -> tuple[int, int]:
    if ordered:
        n_shared = min(len(a), len(b))
        pos_diffs = sum(
            1 for x, y in zip(a[:n_shared], b[:n_shared], strict=True) if x != y
        )
        missing = pos_diffs + max(0, len(a) - len(b))
        extra = pos_diffs + max(0, len(b) - len(a))
        return missing, extra
    ca = Counter(a)
    cb = Counter(b)
    missing = sum((ca - cb).values())
    extra = sum((cb - ca).values())
    return missing, extra


@dataclasses.dataclass(frozen=True)
class DiagnosticRecord:
    check: str
    group: str
    status: CheckStatus
    measurement: Any = None
    units: str = ""
    reference: Any = None
    tolerance: Any = None
    n_samples: int = 0
    reason: str = ""
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "group": self.group,
            "status": str(self.status),
            "measurement": self.measurement,
            "units": self.units,
            "reference": self.reference,
            "tolerance": self.tolerance,
            "n_samples": self.n_samples,
            "reason": self.reason,
            "details": dict(self.details),
        }

    @classmethod
    def replay_matching(
        cls,
        *,
        logged_events: Sequence[Any] | np.ndarray | None = None,
        quiet_events: Sequence[Any] | np.ndarray | None = None,
        branch_prepulse_events: Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        stream_ids_by_branch: Mapping[str, Sequence[Any]] | None = None,
        expected_stream_ids: Sequence[Any] | None = None,
        ordered: bool = False,
        group: str = "",
    ) -> list[DiagnosticRecord]:
        records: list[DiagnosticRecord] = []

        if logged_events is None or quiet_events is None:
            records.append(
                cls(
                    check="replay_log_continuation",
                    group=group,
                    status=CheckStatus.UNAVAILABLE,
                    reason="Missing logged or quiet continuation events",
                )
            )
        else:
            log_list = _canonical_events(logged_events)
            quiet_list = _canonical_events(quiet_events)
            missing, extra = _compare_events(log_list, quiet_list, ordered=ordered)
            total_diff = missing + extra
            records.append(
                cls(
                    check="replay_log_continuation",
                    group=group,
                    status=CheckStatus.PASS if total_diff == 0 else CheckStatus.FAIL,
                    measurement=total_diff,
                    units="events",
                    reference=0,
                    tolerance=0,
                    n_samples=max(len(log_list), len(quiet_list)),
                    reason=(
                        ""
                        if total_diff == 0
                        else f"Quiet continuation differs from logged history (missing={missing}, extra={extra})"
                    ),
                    details={
                        "missing_events": missing,
                        "extra_events": extra,
                        "ordered": ordered,
                    },
                )
            )

        if branch_prepulse_events is not None:
            names = sorted(branch_prepulse_events.keys())
            if len(names) < 2:
                records.append(
                    cls(
                        check="replay_branch_prepulse",
                        group=group,
                        status=CheckStatus.INAPPLICABLE,
                        n_samples=len(names),
                        reason="Fewer than two branches to compare pre-pulse events",
                    )
                )
            else:
                ref_name = names[0]
                ref_ev = _canonical_events(branch_prepulse_events[ref_name])
                bad: dict[str, dict[str, int]] = {}
                for n in names[1:]:
                    cur_ev = _canonical_events(branch_prepulse_events[n])
                    m_cnt, e_cnt = _compare_events(ref_ev, cur_ev, ordered=ordered)
                    if m_cnt or e_cnt:
                        bad[n] = {"missing": m_cnt, "extra": e_cnt}
                records.append(
                    cls(
                        check="replay_branch_prepulse",
                        group=group,
                        status=CheckStatus.PASS if not bad else CheckStatus.FAIL,
                        measurement=len(bad),
                        units="branches",
                        reference=0,
                        tolerance=0,
                        n_samples=len(names),
                        reason=(
                            ""
                            if not bad
                            else f"Pre-pulse events differ from {ref_name!r} in branches: {sorted(bad)!r}"
                        ),
                        details={
                            "reference_branch": ref_name,
                            "mismatched_branches": bad,
                            "ordered": ordered,
                        },
                    )
                )

        if stream_ids_by_branch is not None:
            if not stream_ids_by_branch:
                records.append(
                    cls(
                        check="replicate_stream_membership",
                        group=group,
                        status=CheckStatus.UNAVAILABLE,
                        n_samples=0,
                        reason="No branch stream memberships supplied",
                    )
                )
            else:
                exp = (
                    set(expected_stream_ids)
                    if expected_stream_ids is not None
                    else None
                )
                problems: dict[str, Any] = {}
                ref_streams: set[Any] | None = None
                for bname, sids in sorted(stream_ids_by_branch.items()):
                    s_list = list(sids)
                    s_set = set(s_list)
                    if not s_list:
                        problems[bname] = "empty stream list"
                        continue
                    if len(s_set) != len(s_list):
                        problems[bname] = "duplicate stream IDs"
                        continue
                    if exp is not None and s_set != exp:
                        problems[bname] = {
                            "missing": sorted(exp - s_set),
                            "extra": sorted(s_set - exp),
                        }
                    elif ref_streams is None:
                        ref_streams = s_set
                    elif s_set != ref_streams:
                        problems[bname] = {
                            "missing": sorted(ref_streams - s_set),
                            "extra": sorted(s_set - ref_streams),
                        }
                records.append(
                    cls(
                        check="replicate_stream_membership",
                        group=group,
                        status=CheckStatus.PASS if not problems else CheckStatus.FAIL,
                        measurement=len(problems),
                        units="branches",
                        reference=0,
                        tolerance=0,
                        n_samples=len(stream_ids_by_branch),
                        reason=(
                            ""
                            if not problems
                            else f"Stream membership mismatch: {problems!r}"
                        ),
                        details={"problems": problems},
                    )
                )

        return records

    @classmethod
    def baseline_drift(
        cls,
        observed: float | None,
        reference: float | None,
        *,
        max_ratio: float = 3.0,
        min_ratio: float | None = None,
        units: str = "Hz",
        group: str = "",
    ) -> DiagnosticRecord:
        if observed is None or reference is None:
            return cls(
                check="baseline_drift",
                group=group,
                status=CheckStatus.UNAVAILABLE,
                units=units,
                reason="Missing observed or reference baseline activity",
            )
        obs_f = float(observed)
        ref_f = float(reference)
        if not (np.isfinite(obs_f) and np.isfinite(ref_f)):
            return cls(
                check="baseline_drift",
                group=group,
                status=CheckStatus.FAIL,
                measurement=obs_f,
                units=units,
                reference=ref_f,
                reason="Non-finite baseline activity",
            )
        if abs(ref_f) <= 1e-12:
            return cls(
                check="baseline_drift",
                group=group,
                status=CheckStatus.WARNING,
                measurement=obs_f,
                units=units,
                reference=ref_f,
                reason="Zero calibration reference; ratio undefined",
            )
        ratio = obs_f / ref_f
        low_ok = True if min_ratio is None else ratio >= min_ratio
        high_ok = ratio <= max_ratio
        ok = low_ok and high_ok
        return cls(
            check="baseline_drift",
            group=group,
            status=CheckStatus.PASS if ok else CheckStatus.WARNING,
            measurement=obs_f,
            units=units,
            reference=ref_f,
            tolerance={"min_ratio": min_ratio, "max_ratio": max_ratio},
            n_samples=1,
            reason="" if ok else f"Baseline ratio {ratio:.3f} outside allowed bounds",
            details={"ratio": ratio, "delta": obs_f - ref_f},
        )

    @classmethod
    def input_delivery(
        cls,
        requested: np.ndarray | Sequence[float] | None,
        delivered: np.ndarray | Sequence[float] | None,
        *,
        atol: float = 1e-6,
        units: str = "",
        group: str = "",
    ) -> DiagnosticRecord:
        if requested is None or delivered is None:
            return cls(
                check="input_delivery",
                group=group,
                status=CheckStatus.UNAVAILABLE,
                units=units,
                reason="Missing requested or delivered command trace",
            )
        req = np.asarray(requested, dtype=np.float64)
        deliv = np.asarray(delivered, dtype=np.float64)
        if req.size == 0 or deliv.size == 0:
            return cls(
                check="input_delivery",
                group=group,
                status=CheckStatus.UNAVAILABLE,
                units=units,
                n_samples=0,
                reason="Empty requested or delivered command trace",
            )
        if req.shape != deliv.shape:
            return cls(
                check="input_delivery",
                group=group,
                status=CheckStatus.FAIL,
                measurement=None,
                units=units,
                tolerance=atol,
                reason=f"Shape mismatch: requested {req.shape} vs delivered {deliv.shape}",
            )
        max_diff = float(np.max(np.abs(req - deliv)))
        ok = np.isfinite(max_diff) and max_diff <= atol
        return cls(
            check="input_delivery",
            group=group,
            status=CheckStatus.PASS if ok else CheckStatus.FAIL,
            measurement=max_diff,
            units=units,
            reference=0.0,
            tolerance=atol,
            n_samples=int(req.size),
            reason="" if ok else f"Delivered command differs by max {max_diff:.3e}",
        )

    @classmethod
    def dose_response_distinctness(
        cls,
        outcomes_by_dose: Mapping[float, float | Sequence[float]],
        *,
        atol: float = 1e-9,
        units: str = "",
        group: str = "",
    ) -> DiagnosticRecord:
        doses = sorted(outcomes_by_dose.keys())
        if len(doses) < 2:
            return cls(
                check="dose_response_distinctness",
                group=group,
                status=CheckStatus.INAPPLICABLE,
                n_samples=len(doses),
                reason="Fewer than two distinct doses",
            )

        identical_pairs: list[tuple[float, float]] = []
        for i in range(len(doses)):
            for j in range(i + 1, len(doses)):
                d1, d2 = doses[i], doses[j]
                v1 = np.asarray(outcomes_by_dose[d1], dtype=np.float64)
                v2 = np.asarray(outcomes_by_dose[d2], dtype=np.float64)
                if v1.shape == v2.shape and np.allclose(v1, v2, atol=atol, rtol=0.0):
                    identical_pairs.append((float(d1), float(d2)))

        return cls(
            check="dose_response_distinctness",
            group=group,
            status=CheckStatus.WARNING if identical_pairs else CheckStatus.PASS,
            measurement=len(identical_pairs),
            units="pairs",
            reference=0,
            tolerance=atol,
            n_samples=len(doses),
            reason=(
                ""
                if not identical_pairs
                else f"Identical outcomes observed at distinct doses: {identical_pairs!r}; verify delivery before interpreting as saturation"
            ),
            details={"identical_dose_pairs": identical_pairs},
        )

    @classmethod
    def observation_coverage(
        cls,
        kept_channels: Sequence[int],
        populated_channels: Sequence[int],
        *,
        reference_mask: Sequence[int] | None = None,
        event_count: int | None = None,
        min_populated: int = 1,
        group: str = "",
    ) -> DiagnosticRecord:
        kept = sorted({int(c) for c in kept_channels})
        populated = sorted({int(c) for c in populated_channels})
        retained_pop = sorted(set(kept) & set(populated))

        mask_mismatch = False
        if reference_mask is not None:
            ref = sorted({int(c) for c in reference_mask})
            mask_mismatch = kept != ref

        if mask_mismatch:
            status = CheckStatus.FAIL
            reason = "Retained channel mask disagrees with reference mask"
        elif len(retained_pop) < min_populated:
            status = CheckStatus.FAIL
            reason = (
                f"Retained only {len(retained_pop)} populated channel(s) "
                f"(minimum required: {min_populated})"
            )
        elif event_count is not None and event_count == 0:
            status = CheckStatus.WARNING
            reason = "Zero observed events on retained channels"
        else:
            status = CheckStatus.PASS
            reason = ""

        return cls(
            check="observation_coverage",
            group=group,
            status=status,
            measurement=len(retained_pop),
            units="channels",
            reference=len(populated),
            tolerance=min_populated,
            n_samples=len(kept),
            reason=reason,
            details={
                "kept_channels": kept,
                "populated_channels": populated,
                "retained_populated_channels": retained_pop,
                "event_count": event_count,
                "mask_mismatch": mask_mismatch,
            },
        )

    @classmethod
    def prediction_validity(
        cls,
        values: Mapping[str, float | None] | Sequence[float | None],
        *,
        max_abs: float = 1e6,
        metric: str = "prediction",
        group: str = "",
    ) -> DiagnosticRecord:
        items = (
            list(values.items())
            if isinstance(values, Mapping)
            else [(str(i), v) for i, v in enumerate(values)]
        )

        if not items:
            return cls(
                check=f"prediction_validity:{metric}",
                group=group,
                status=CheckStatus.UNAVAILABLE,
                reason="No prediction values supplied",
            )

        bad: dict[str, Any] = {}
        max_observed = 0.0
        for k, v in items:
            if v is None:
                bad[k] = "missing"
                continue
            fv = float(v)
            if not np.isfinite(fv):
                bad[k] = "non-finite"
                continue
            max_observed = max(max_observed, abs(fv))
            if abs(fv) > max_abs:
                bad[k] = fv

        return cls(
            check=f"prediction_validity:{metric}",
            group=group,
            status=CheckStatus.PASS if not bad else CheckStatus.FAIL,
            measurement=max_observed if not bad else len(bad),
            units=metric if not bad else "violations",
            reference=0,
            tolerance=max_abs,
            n_samples=len(items),
            reason="" if not bad else f"Invalid or divergent {metric} entries: {bad!r}",
            details={"violations": bad},
        )

    @classmethod
    def decision_informativeness(
        cls,
        outcomes: Mapping[str, float],
        *,
        paired_se: float | None = None,
        min_range: float = 1e-9,
        units: str = "",
        group: str = "",
    ) -> DiagnosticRecord:
        if len(outcomes) < 2:
            return cls(
                check="decision_informativeness",
                group=group,
                status=CheckStatus.INAPPLICABLE,
                n_samples=len(outcomes),
                reason="Fewer than two alternatives",
            )
        vals = np.asarray(list(outcomes.values()), dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            return cls(
                check="decision_informativeness",
                group=group,
                status=CheckStatus.FAIL,
                n_samples=len(vals),
                reason="Non-finite alternative outcomes",
            )
        span = float(np.max(vals) - np.min(vals))
        best = float(np.max(vals))
        n_ties = int(np.sum(np.isclose(vals, best, rtol=0.0, atol=min_range)))
        if span <= min_range:
            status = CheckStatus.WARNING
            reason = "Zero outcome range; objective cannot distinguish alternatives"
        elif paired_se is not None and paired_se > 0 and span < 2.0 * paired_se:
            status = CheckStatus.WARNING
            reason = f"Outcome range ({span:.3g}) is smaller than 2*SE ({2.0 * paired_se:.3g})"
        else:
            status = CheckStatus.PASS
            reason = ""
        return cls(
            check="decision_informativeness",
            group=group,
            status=status,
            measurement=span,
            units=units,
            tolerance=min_range,
            n_samples=len(vals),
            reason=reason,
            details={"n_tied_optima": n_ties, "paired_se": paired_se},
        )

    @staticmethod
    def release_passed(
        records: Sequence[DiagnosticRecord],
        *,
        required_checks: Sequence[str] | None = None,
        expected_groups: Sequence[str] | None = None,
    ) -> bool:
        by_group_check: dict[tuple[str, str], list[DiagnosticRecord]] = {}
        by_check: dict[str, list[DiagnosticRecord]] = {}
        for rec in records:
            by_check.setdefault(rec.check, []).append(rec)
            by_group_check.setdefault((rec.group, rec.check), []).append(rec)
            if rec.status == CheckStatus.FAIL:
                return False

        bad_required = (
            CheckStatus.FAIL,
            CheckStatus.UNAVAILABLE,
            CheckStatus.INAPPLICABLE,
        )
        if required_checks is not None:
            if expected_groups is not None:
                for grp in expected_groups:
                    for name in required_checks:
                        recs = by_group_check.get((grp, name), [])
                        if not recs or any(r.status in bad_required for r in recs):
                            return False
            else:
                for name in required_checks:
                    recs = by_check.get(name, [])
                    if not recs or any(r.status in bad_required for r in recs):
                        return False
        return True
