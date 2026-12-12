from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RegimeEnvelope:
    """Feature bands and physical validity constraints defining a dynamical regime."""

    name: str
    feature_bands: Mapping[str, tuple[float, float]]
    required_constraints: tuple[str, ...] = (
        "not_runaway",
        "not_quiescent",
        "is_stable",
    )

    def discrepancies(self, features: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, (lo, hi) in self.feature_bands.items():
            if hi < lo:
                raise ValueError(f"Invalid band for {key!r}: ({lo}, {hi})")
            value = float(features.get(key, float("nan")))
            if not np.isfinite(value):
                out[key] = float("inf")
                continue
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            if half == 0.0:
                out[key] = 0.0 if value == mid else float("inf")
            else:
                out[key] = abs(value - mid) / half
        return out

    def max_discrepancy(self, features: Mapping[str, float]) -> float:
        return max(self.discrepancies(features).values(), default=0.0)

    def admits(
        self,
        features: Mapping[str, float],
        constraints: Mapping[str, float] | None = None,
    ) -> bool:
        if constraints is not None:
            for name in self.required_constraints:
                if name in constraints:
                    val = float(constraints[name])
                    if not np.isfinite(val) or val < 0.0:
                        return False
        disc = self.discrepancies(features)
        return all(np.isfinite(v) and v <= 1.0 for v in disc.values())


BURSTY = RegimeEnvelope(
    name="bursty",
    feature_bands={
        "mfr": (0.2, 5.0),
        "burst_rate": (0.25, 4.0),
        "isi_cv": (0.85, 4.0),
        "pop_autocorr_tau": (40.0, 1500.0),
    },
)

REGULAR = RegimeEnvelope(
    name="regular",
    feature_bands={
        "mfr": (0.2, 5.0),
        "burst_rate": (0.0, 0.05),
        "isi_cv": (0.1, 0.55),
        "pop_autocorr_tau": (9.5, 25.0),
    },
)

IRREGULAR = RegimeEnvelope(
    name="irregular",
    feature_bands={
        "mfr": (0.2, 5.0),
        "burst_rate": (0.0, 0.15),
        "isi_cv": (0.6, 1.2),
        "pop_autocorr_tau": (9.5, 35.0),
    },
)

REGIMES: dict[str, RegimeEnvelope] = {
    env.name: env for env in (BURSTY, REGULAR, IRREGULAR)
}


def load_archive(
    h5_path: str | Path,
    meta_json_path: str | Path | None = None,
    *,
    family: str | None = None,
) -> list[dict[str, Any]]:
    """Read all evaluated candidates from a dmosopt HDF5 archive."""
    import h5py

    path = Path(h5_path)
    if family is None:
        family = path.name.removesuffix(".dmosopt.h5").removesuffix(".h5")
    if meta_json_path is None:
        sibling = path.with_name(f"{family}.json")
        if sibling.exists():
            meta_json_path = sibling

    meta: dict[str, Any] = {}
    if meta_json_path is not None:
        meta_path = Path(meta_json_path)
        raw_meta = json.loads(meta_path.read_text())
        meta = {
            "system": raw_meta.get("system"),
            "model": raw_meta.get("model"),
            "target": raw_meta.get("target"),
            "meta_path": str(meta_path),
        }

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    provenance = {
        "archive_path": str(path),
        "archive_sha256": h.hexdigest(),
        **meta,
    }
    with h5py.File(path, "r") as f:
        group = f["default/0"]
        params = group["parameters"][:]
        features = group["features"][:]
        constraints = group["constraints"][:]
        objectives = group["objectives"][:]
        epochs = group["epochs"][:] if "epochs" in group else np.zeros(len(params), int)

    def _row(row: np.void) -> dict[str, float]:
        return {name: float(row[name]) for name in row.dtype.names or ()}

    return [
        {
            "family": family,
            "index": idx,
            "epoch": int(epochs[idx]),
            "params": _row(params[idx]),
            "features": _row(features[idx]),
            "constraints": _row(constraints[idx]),
            "objectives": _row(objectives[idx]),
            "provenance": provenance,
        }
        for idx in range(len(params))
    ]


def select_compatible(
    candidates: Sequence[dict[str, Any]],
    envelope: RegimeEnvelope,
    *,
    max_per_family: int | None = None,
    diversify: bool = True,
) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        if not envelope.admits(cand["features"], cand.get("constraints")):
            continue
        disc = envelope.discrepancies(cand["features"])
        entry = {
            **cand,
            "regime": envelope.name,
            "discrepancies": disc,
            "max_discrepancy": max(disc.values(), default=0.0),
        }
        by_family.setdefault(cand["family"], []).append(entry)

    selected: list[dict[str, Any]] = []
    for family in sorted(by_family):
        group = sorted(
            by_family[family],
            key=lambda c: (c["max_discrepancy"], c["index"]),
        )
        if max_per_family is not None:
            if max_per_family < 1:
                raise ValueError("max_per_family must be positive")
            if diversify and len(group) > max_per_family:
                keys = sorted(group[0]["params"].keys())
                matrix = np.array(
                    [[c["params"][key] for key in keys] for c in group],
                    dtype=np.float64,
                )
                lo = np.nanmin(matrix, axis=0)
                hi = np.nanmax(matrix, axis=0)
                span = np.where(hi > lo, hi - lo, 1.0)
                normed = np.nan_to_num((matrix - lo) / span, nan=0.0)
                first = min(
                    range(len(group)),
                    key=lambda i: (group[i]["max_discrepancy"], group[i]["index"]),
                )
                chosen = [first]
                min_dist = np.full(len(group), np.inf, dtype=np.float64)
                for _ in range(max_per_family - 1):
                    dist = np.linalg.norm(normed - normed[chosen[-1]], axis=1)
                    min_dist = np.minimum(min_dist, dist)
                    min_dist[chosen] = -1.0
                    chosen.append(int(np.argmax(min_dist)))
                group = [group[i] for i in chosen]
            else:
                group = group[:max_per_family]
        selected.extend(group)
    return selected
