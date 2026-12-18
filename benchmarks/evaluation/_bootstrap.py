from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from benchmarks.evaluation._matching import _sample_sd

__all__ = [
    "ClusterBootstrapResult",
    "RolloutBootstrapResult",
]


def _percentile_ci(samples: np.ndarray, ci: float) -> tuple[float, float]:
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci!r}")
    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.percentile(samples, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (float(lo), float(hi))


@dataclasses.dataclass(frozen=True)
class RolloutBootstrapResult:
    point: float
    se: float | None
    ci: tuple[float, float]
    n_boot: int
    seed: int

    @classmethod
    def run(
        cls,
        gt_contrasts_by_unit: Mapping[Any, Mapping[str, float]],
        rollout_totals_by_unit: Mapping[
            Any, Mapping[str, Sequence[float] | np.ndarray]
        ],
        *,
        reference_key: str = "quiet",
        n_boot: int = 200,
        ci: float = 0.95,
        seed: int = 0,
        analytic_zero: bool = False,
    ) -> RolloutBootstrapResult:
        units = sorted(gt_contrasts_by_unit.keys())
        if not units:
            raise ValueError("gt_contrasts_by_unit must be non-empty")
        first_actions = set(gt_contrasts_by_unit[units[0]].keys())
        if not first_actions:
            raise ValueError(
                "gt_contrasts_by_unit must contain at least one active action"
            )
        for u in units[1:]:
            u_actions = set(gt_contrasts_by_unit[u].keys())
            if u_actions != first_actions:
                raise ValueError(
                    f"Inconsistent action set in gt_contrasts_by_unit for unit {u!r}: "
                    f"missing={sorted(first_actions - u_actions)!r}, "
                    f"extra={sorted(u_actions - first_actions)!r}"
                )
        active_names = sorted(first_actions)

        for u in units:
            for a in active_names:
                if not np.isfinite(float(gt_contrasts_by_unit[u][a])):
                    raise ValueError(
                        f"Non-finite ground-truth contrast for unit {u!r}, action {a!r}"
                    )

        if analytic_zero:
            point = float(
                np.mean(
                    [
                        np.mean([abs(float(gt_contrasts_by_unit[u][a])) for u in units])
                        for a in active_names
                    ]
                )
            )
            return cls(point=point, se=0.0, ci=(point, point), n_boot=0, seed=seed)

        if n_boot < 2:
            raise ValueError(
                f"n_boot must be at least 2 to estimate sampling uncertainty, got {n_boot!r}"
            )

        required_rollout_keys = {reference_key, *active_names}
        arrays: dict[Any, dict[str, np.ndarray]] = {}
        for u in units:
            if u not in rollout_totals_by_unit:
                raise ValueError(f"Missing rollout totals for unit {u!r}")
            present = set(rollout_totals_by_unit[u].keys())
            missing = sorted(required_rollout_keys - present)
            if missing:
                raise ValueError(f"Missing rollout totals for unit {u!r}: {missing!r}")
            unit_arrs: dict[str, np.ndarray] = {}
            for k in (reference_key, *active_names):
                arr = np.asarray(rollout_totals_by_unit[u][k], dtype=np.float64).ravel()
                if len(arr) == 0:
                    raise ValueError(
                        f"Empty rollout totals for unit {u!r}, action {k!r}"
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"Non-finite rollout totals for unit {u!r}, action {k!r}"
                    )
                unit_arrs[k] = arr
            arrays[u] = unit_arrs

        point_errs = []
        for a in active_names:
            per_u = []
            for u in units:
                pred_c = float(arrays[u][a].mean() - arrays[u][reference_key].mean())
                per_u.append(abs(pred_c - float(gt_contrasts_by_unit[u][a])))
            point_errs.append(float(np.mean(per_u)))
        point = float(np.mean(point_errs))

        rng = np.random.default_rng(seed)
        boot_maes = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            q_boot = {
                u: float(
                    rng.choice(
                        arrays[u][reference_key],
                        size=len(arrays[u][reference_key]),
                        replace=True,
                    ).mean()
                )
                for u in units
            }
            action_maes = []
            for a in active_names:
                per_u = []
                for u in units:
                    b_arr = arrays[u][a]
                    b_mean = float(
                        rng.choice(b_arr, size=len(b_arr), replace=True).mean()
                    )
                    per_u.append(
                        abs((b_mean - q_boot[u]) - float(gt_contrasts_by_unit[u][a]))
                    )
                action_maes.append(float(np.mean(per_u)))
            boot_maes[b] = float(np.mean(action_maes))

        return cls(
            point=point,
            se=_sample_sd(boot_maes),
            ci=_percentile_ci(boot_maes, ci),
            n_boot=n_boot,
            seed=seed,
        )


@dataclasses.dataclass(frozen=True)
class ClusterBootstrapResult:
    point: dict[str, float]
    se: dict[str, float]
    ci: dict[str, tuple[float, float]]
    ci_level: float
    n_clusters: int
    n_units: int
    n_boot: int
    seed: int
    draws: dict[str, np.ndarray]

    @classmethod
    def run(
        cls,
        clusters: Sequence[Sequence[Any]] | Mapping[Any, Sequence[Any]],
        statistic_fn: Callable[[list[Any]], Mapping[str, float]],
        *,
        n_boot: int = 10_000,
        seed: int = 2027,
        ci: float = 0.95,
    ) -> ClusterBootstrapResult:
        if n_boot < 2:
            raise ValueError(
                f"n_boot must be at least 2 to estimate sampling SE, got {n_boot!r}"
            )
        if isinstance(clusters, Mapping):
            cluster_list = [list(clusters[k]) for k in sorted(clusters.keys(), key=str)]
        else:
            cluster_list = [list(c) for c in clusters]
        if not cluster_list:
            raise ValueError("clusters must be non-empty")
        if any(len(c) == 0 for c in cluster_list):
            raise ValueError("Each cluster must contain at least one unit")

        all_units = [u for c in cluster_list for u in c]
        point_raw = dict(statistic_fn(all_units))
        keys = list(point_raw.keys())
        point = {k: float(point_raw[k]) for k in keys}

        n_clusters = len(cluster_list)
        rng = np.random.default_rng(seed)
        idx_draws = rng.integers(n_clusters, size=(n_boot, n_clusters))
        est = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

        for i, draw in enumerate(idx_draws):
            sample = [u for j in draw for u in cluster_list[int(j)]]
            res = statistic_fn(sample)
            for k in keys:
                est[k][i] = float(res[k])

        se: dict[str, float] = {}
        ci_map: dict[str, tuple[float, float]] = {}
        for k in keys:
            vals = est[k]
            sd = _sample_sd(vals)
            assert sd is not None
            se[k] = sd
            ci_map[k] = _percentile_ci(vals, ci)

        return cls(
            point=point,
            se=se,
            ci=ci_map,
            ci_level=ci,
            n_clusters=n_clusters,
            n_units=len(all_units),
            n_boot=n_boot,
            seed=seed,
            draws=est,
        )

    def paired_difference(self, key_a: str, key_b: str) -> dict[str, Any]:
        pt = float(self.point[key_a] - self.point[key_b])
        diffs = self.draws[key_a] - self.draws[key_b]
        sd = _sample_sd(diffs)
        return {
            "point": pt,
            "se": 0.0 if sd is None else sd,
            "ci": _percentile_ci(diffs, self.ci_level),
            "n_boot": self.n_boot,
        }
