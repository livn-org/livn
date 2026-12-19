"""Controlled ablation studies for Appendix D.6 (REVIEW5 / REVIEW6).

Structured into four independently verifiable stages without rerunning
biophysical simulations or modifying ``benchmarks/data``:

1. **Preparation** (``run_prepare_stage`` / ``prepare``): shared recording
   reader via ``livn.data.bin_inputs(..., return_info=True)``, encoding
   transforms (``coordinates``, ``site_channels``, ``spatial_map``),
   normalised command roles (``quiet``, ``matched``, ``ood_site``,
   ``ood_dose``), command-split & stream-consistency validation, and
   ``prep.json`` + ``PREP_COMPLETE``.
2. **Fitting** (``run_fit_stage`` / ``fit``): continuous trajectory through
   ``max(budgets)``, unpenalised train/val learning curves, endpoint and
   earliest-tie validation-selected checkpoints via
   ``livn.optimization.checkpoint.save_model``, optional resumable recovery,
   and ``fit_report.json`` + ``FIT_COMPLETE``.
3. **Scoring** (``run_score_stage`` / ``score``): reloads verified Stage 2
   checkpoints via ``load_model``, runs shared frozen-model evaluation
   (Analyses A/B) and optional Analysis C horizon/feedback/input-shift
   diagnostics using identical free trajectories and shared checkpoint-aligned
   windows (``[0, 5)``, ``[0, 10)``, ``[0, 25)``, ``[5, 10)``, ``[5, 25)``),
   writing ``score_report.json`` + ``SCORE_COMPLETE`` (and
   ``analysis_c.json`` + ``ANALYSIS_C_COMPLETE``).
4. **Aggregation** (``run_aggregate_stage`` / ``aggregate``): verifies Stage 2
   and Stage 3 outputs across worlds/models/encodings/seeds, pairs within
   world and seed (averaging common seeds per world so multi-seed worlds count
   once), evaluates selection via ``SelectionOutcome`` / ``SelectionSummary``,
   runs 10,000-draw circuit bootstraps (``seed=2027``), and emits
   ``summary.json``, ``figure_d4_curves.csv``, ``table_d5_blocks.json``, and
   ``AGGREGATE_COMPLETE``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import livn.data
from benchmarks.evaluation import (
    ClusterBootstrapResult,
    RolloutBootstrapResult,
    SelectionOutcome,
    SelectionSummary,
    score_predictions,
)
from benchmarks.worlds.catalog import World, _normalize_role
from benchmarks.worlds.eval import _batch_nll, _model_seed
from benchmarks.worlds.inputs import (
    align_branch_inputs,
    record_branch_stream,
    worlds_scale,
)
from benchmarks.worlds.models import (
    ForecastBatch,
    History,
    fit_model,
    sample_model,
    score_model,
)
from livn.data.transforms import BinnedInputs, spatial_project
from livn.io import SpatialPartition
from livn.optimization import surrogates
from livn.optimization.checkpoint import load_model, save_model
from livn.optimization.fit import parameter_summary
from livn.utils import canonical_hash

EncodingName = Literal["coordinates", "site_channels", "spatial_map"]
StageName = Literal["prep", "fit", "score", "analysis_c", "aggregate"]

SCHEMA_VERSION = "ablation/2"
SCORING_VERSION = "per_checkpoint/1"
RELEASE_MANIFEST_SHA256 = (
    "6db0f4b80ab412adf440e6c712c023c3d4838f3e0a01335666ca9e77fcde26da"
)
CANONICAL_ROLES: tuple[str, ...] = ("quiet", "matched", "ood_site", "ood_dose")
BUDGETS: tuple[int, ...] = (50, 100, 200, 400, 800, 1600)
ALT_ENCODING_BUDGETS: tuple[int, ...] = (200,)
ANALYSIS_A_MODELS: tuple[str, ...] = (
    "stimulus_glm",
    "coupled_glm",
    "s5",
    "pets_ensemble",
    "latent_ode",
    "stndt",
)
ANALYSIS_B_MODELS: tuple[str, ...] = ("s5", "latent_ode", "stndt")
ANALYSIS_C_MODELS: tuple[str, ...] = ("s5", "latent_ode", "stndt")
ENCODINGS: tuple[EncodingName, ...] = ("coordinates", "site_channels", "spatial_map")

STAGE_MARKERS: dict[StageName, str] = {
    "prep": "PREP_COMPLETE",
    "fit": "FIT_COMPLETE",
    "score": "SCORE_COMPLETE",
    "analysis_c": "ANALYSIS_C_COMPLETE",
    "aggregate": "AGGREGATE_COMPLETE",
}


# ---------------------------------------------------------------------------
# Provenance, JSON safety, and study design enforcement
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_digest() -> str:
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in ("ablations.py", "models.py", "eval.py", "catalog.py"):
        p = root / name
        if p.exists():
            h.update(name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _lockfile_digest() -> str | None:
    repo_root = Path(__file__).resolve().parents[2]
    lock = repo_root / "uv.lock"
    return _sha256_file(lock) if lock.is_file() else None


def _resolve_release_manifest(
    world_path: Path, manifest_path: Path | None = None
) -> tuple[Path | None, str | None]:
    if manifest_path is not None:
        mp = Path(manifest_path).resolve()
        if not mp.is_file():
            raise FileNotFoundError(f"Release manifest not found: {mp}")
        return mp, _sha256_file(mp)
    candidate = world_path.resolve().parent.parent / "release_manifest.json"
    if candidate.is_file():
        return candidate, _sha256_file(candidate)
    return None, None


def _assert_safe_output_dir(out_dir: Path, world_path: Path | None = None) -> None:
    """Refuse writing into benchmarks/data or any release/world data tree."""
    resolved = out_dir.resolve()
    repo_data = (Path(__file__).resolve().parents[1] / "data").resolve()

    if resolved == repo_data or repo_data in resolved.parents:
        raise ValueError(
            f"Refusing to write ablation outputs inside benchmarks/data: {resolved}"
        )
    if world_path is not None:
        world_resolved = world_path.resolve()
        if resolved == world_resolved or world_resolved in resolved.parents:
            raise ValueError(
                f"Refusing to write ablation outputs inside world directory: {resolved}"
            )
    for anc in (resolved, *resolved.parents):
        if (anc / "release_manifest.json").is_file() or (
            anc / "world_manifest.json"
        ).is_file():
            raise ValueError(
                f"Refusing to write ablation outputs inside release tree ({anc}): {resolved}"
            )


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for strict RFC-8259 JSON."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_strict_json(path: Path, payload: Any) -> str:
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stage_identity(payload: dict[str, Any]) -> str:
    return canonical_hash({"schema": SCHEMA_VERSION, **payload})


def verify_stage(stage_dir: Path | str, stage: StageName) -> dict[str, Any]:
    """Validate a stage completion marker, schema version, and file digests."""
    sdir = Path(stage_dir)
    marker_name = STAGE_MARKERS[stage]
    marker = sdir / marker_name
    if not marker.is_file():
        raise FileNotFoundError(f"Missing {marker_name} marker in {sdir}")
    meta = json.loads(marker.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema in {marker}: {meta.get('schema')!r} != {SCHEMA_VERSION!r}"
        )
    files = meta.get("files", {})
    if not files:
        raise ValueError(f"{marker_name} in {sdir} lists no files")
    for rel, expected in files.items():
        fp = sdir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing artefact {rel!r} listed in {marker}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(
                f"Digest mismatch for {rel!r} in {sdir}: {actual} != {expected}"
            )
    return meta


def validate_study_job(
    model_name: str,
    encoding: EncodingName,
    budgets: Sequence[int],
    eval_every: int,
    *,
    allow_custom: bool = False,
) -> list[int]:
    """Validate model, encoding, budgets, and eval_every alignment upfront."""
    if encoding not in ENCODINGS:
        raise ValueError(
            f"Unknown encoding {encoding!r}; expected one of {ENCODINGS!r}"
        )
    if int(eval_every) <= 0:
        raise ValueError(f"eval_every must be positive, got {eval_every!r}")
    budget_list = sorted({int(b) for b in budgets})
    if not budget_list or budget_list[0] < 0:
        raise ValueError(f"Invalid budgets: {budgets!r}")
    off_grid = [b for b in budget_list if b % int(eval_every) != 0]
    if off_grid:
        raise ValueError(
            f"Requested budgets {off_grid!r} are not aligned with eval_every={eval_every}"
        )

    if not allow_custom:
        if encoding == "coordinates":
            if model_name not in ANALYSIS_A_MODELS:
                raise ValueError(
                    f"Model {model_name!r} is not in ANALYSIS_A_MODELS {ANALYSIS_A_MODELS!r}"
                )
        else:
            if model_name not in ANALYSIS_B_MODELS:
                raise ValueError(
                    f"Encoding {encoding!r} is restricted to ANALYSIS_B_MODELS "
                    f"{ANALYSIS_B_MODELS!r}; got {model_name!r}"
                )
            if budget_list[-1] > 200:
                raise ValueError(
                    f"Encoding {encoding!r} is capped at 200 updates; got budgets {budget_list!r}"
                )
    return budget_list


def plan_jobs(
    world_ids: Sequence[str],
    *,
    seeds: Sequence[int] = (0,),
) -> dict[str, list[dict[str, Any]]]:
    """Generate the canonical Appendix D.6 job matrix (Analyses A, B, and C)."""
    fit_jobs: list[dict[str, Any]] = []
    analysis_c_jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for wid in world_ids:
            fit_jobs.extend(
                {
                    "analysis": "A",
                    "world": wid,
                    "model": model,
                    "encoding": "coordinates",
                    "seed": int(seed),
                    "budgets": list(BUDGETS),
                }
                for model in ANALYSIS_A_MODELS
            )
            for encoding in ("site_channels", "spatial_map"):
                fit_jobs.extend(
                    {
                        "analysis": "B",
                        "world": wid,
                        "model": model,
                        "encoding": encoding,
                        "seed": int(seed),
                        "budgets": list(ALT_ENCODING_BUDGETS),
                    }
                    for model in ANALYSIS_B_MODELS
                )
            analysis_c_jobs.extend(
                {
                    "analysis": "C",
                    "world": wid,
                    "model": model,
                    "encoding": "coordinates",
                    "seed": int(seed),
                    "budget": 200,
                }
                for model in ANALYSIS_C_MODELS
            )
    return {"fit_jobs": fit_jobs, "analysis_c_jobs": analysis_c_jobs}


def derive_keys(seed: int, model_name: str) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Canonical (init_key, fit_key, sample_key) matching ``eval.py``."""
    model_seed = _model_seed(model_name)
    init_key, fit_key, sample_key = jax.random.split(
        jax.random.fold_in(jax.random.key(seed), model_seed), 3
    )
    return init_key, fit_key, sample_key


def branch_rollout_key(
    sample_key: jax.Array, snap_idx: int, branch_idx: int
) -> jax.Array:
    """Canonical branch rollout key matching ``eval.py`` across A, B, and C."""
    return jax.random.fold_in(sample_key, snap_idx * 100 + branch_idx)


def effective_learning_rate(model: Any, learning_rate: float) -> float:
    """Effective optimiser learning rate after applying ``fit_spec`` cap."""
    lr = float(learning_rate)
    if hasattr(model, "fit_spec"):
        spec = model.fit_spec()
        if "max_learning_rate" in spec:
            lr = min(lr, float(spec["max_learning_rate"]))
    return lr


def _model_architecture_contract(
    model_name: str,
    encoding: EncodingName,
    *,
    n_channels: int,
    n_actions: int,
    context: int,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "model": model_name,
        "encoding": encoding,
        "n_channels": int(n_channels),
        "n_actions": int(n_actions),
        "context": int(context),
    }


# ---------------------------------------------------------------------------
# Stage 1 · Preparation: encoding transforms, command audit, and world reader
# ---------------------------------------------------------------------------


def build_spatial_map_kernel(
    site_xy: np.ndarray,
    bounds: tuple[float, float, float, float],
    *,
    grid_x: int = 4,
    grid_y: int = 4,
    sigma_cells: float = 1.0,
) -> np.ndarray:
    """Build column-normalised ``(grid_x * grid_y, n_sites)`` Gaussian map kernel."""
    xy = np.asarray(site_xy, dtype=np.float64)[:, :2]
    x_lo, x_hi, y_lo, y_hi = (float(v) for v in bounds)
    dx = max((x_hi - x_lo) / grid_x, 1e-6)
    dy = max((y_hi - y_lo) / grid_y, 1e-6)
    cx = np.array([x_lo + (ix + 0.5) * dx for ix in range(grid_x)], dtype=np.float64)
    cy = np.array([y_lo + (iy + 0.5) * dy for iy in range(grid_y)], dtype=np.float64)
    centres = np.array(
        [[cx[ix], cy[iy]] for iy in range(grid_y) for ix in range(grid_x)],
        dtype=np.float64,
    )
    diff_x = (centres[:, 0:1] - xy[None, :, 0]) / dx
    diff_y = (centres[:, 1:2] - xy[None, :, 1]) / dy
    d2 = diff_x**2 + diff_y**2
    kernel = np.exp(-0.5 * d2 / (sigma_cells**2))
    col_sums = np.maximum(kernel.sum(axis=0, keepdims=True), 1e-12)
    return (kernel / col_sums).astype(np.float64)


def encode_actions(
    raw_binned: np.ndarray,
    encoding: EncodingName,
    *,
    site_xy: np.ndarray,
    bounds: tuple[float, float, float, float],
    scale: float,
    seen_sites: Sequence[int] | None = None,
    grid_x: int = 4,
    grid_y: int = 4,
) -> np.ndarray:
    """Encode physical ``(n_bins, n_sites)`` binned commands into model features."""
    raw = np.asarray(raw_binned, dtype=np.float64)
    n_sites_expected = int(np.asarray(site_xy).shape[0])
    if raw.ndim == 2 and raw.shape[1] == 0:
        raw = np.zeros((raw.shape[0], n_sites_expected), dtype=np.float64)
    if encoding == "coordinates":
        return spatial_project(raw, site_xy, bounds=bounds, scale=scale)

    normed = raw / max(float(scale), 1e-6)
    _n_bins, n_sites = normed.shape
    if encoding == "site_channels":
        out = normed.copy()
        if seen_sites is not None and len(seen_sites) > 0:
            seen_set = {int(s) for s in seen_sites}
            unseen = [s for s in range(n_sites) if s not in seen_set]
            if unseen:
                seen_idx = sorted(seen_set)
                share = 1.0 / len(seen_idx)
                for s in unseen:
                    amps = out[:, s].copy()
                    active = np.abs(amps) > 1e-9
                    if np.any(active):
                        out[active, s] = 0.0
                        for k in seen_idx:
                            out[active, k] += amps[active] * share
        silent = np.sum(np.abs(raw), axis=1) <= 1e-6
        out[silent] = 0.0
        return out.astype(np.float32)

    if encoding == "spatial_map":
        kernel = build_spatial_map_kernel(site_xy, bounds, grid_x=grid_x, grid_y=grid_y)
        out = normed @ kernel.T
        silent = np.sum(np.abs(raw), axis=1) <= 1e-6
        out[silent] = 0.0
        return out.astype(np.float32)

    raise ValueError(f"Unknown encoding {encoding!r}; expected one of {ENCODINGS!r}")


def _extract_pulse_events(arr: np.ndarray, scale: float) -> list[dict[str, Any]]:
    raw = np.asarray(arr, dtype=np.float64)
    n_bins, n_sites = raw.shape
    events: list[dict[str, Any]] = []
    for s in range(n_sites):
        active = np.abs(raw[:, s]) > 1e-6
        i = 0
        while i < n_bins:
            if not active[i]:
                i += 1
                continue
            j = i
            while j < n_bins and active[j]:
                j += 1
            seg = raw[i:j, s] / max(float(scale), 1e-6)
            events.append(
                {
                    "site": s,
                    "start_bin": i,
                    "n_bins": j - i,
                    "peak_norm": round(float(np.max(np.abs(seg))), 6),
                    "dose_sum": round(float(np.sum(np.abs(seg))), 6),
                }
            )
            i = j
    return events


def audit_command_splits(
    raw_train: np.ndarray,
    raw_val: np.ndarray,
    raw_test: np.ndarray,
    *,
    site_xy: np.ndarray,
    bounds: tuple[float, float, float, float],
    scale: float = 1.0,
    branch_raw_by_role: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Audit site occupancy, pulse counts, doses, boundaries, and map distinctness."""
    n_sites = raw_train.shape[1]

    def _split_stats(arr: np.ndarray) -> dict[str, Any]:
        occupied = [int(np.sum(np.abs(arr[:, s]) > 1e-6)) for s in range(n_sites)]
        events = _extract_pulse_events(arr, scale)
        pulses_by_site = [0] * n_sites
        doses_by_site: list[dict[str, int]] = [{} for _ in range(n_sites)]
        for ev in events:
            s = ev["site"]
            pulses_by_site[s] += 1
            dkey = f"{ev['dose_sum']:.4g}"
            doses_by_site[s][dkey] = doses_by_site[s].get(dkey, 0) + 1
        return {
            "occupied_bins_by_site": occupied,
            "pulses_by_site": pulses_by_site,
            "doses_by_site": doses_by_site,
            "total_pulses": len(events),
        }

    seen_sites = [
        s for s in range(n_sites) if float(np.max(np.abs(raw_train[:, s]))) > 1e-6
    ]
    boundary_splits = {
        "train_val_boundary_active": bool(
            len(raw_train) > 0
            and len(raw_val) > 0
            and np.any((np.abs(raw_train[-1]) > 1e-6) & (np.abs(raw_val[0]) > 1e-6))
        ),
        "val_test_boundary_active": bool(
            len(raw_val) > 0
            and len(raw_test) > 0
            and np.any((np.abs(raw_val[-1]) > 1e-6) & (np.abs(raw_test[0]) > 1e-6))
        ),
    }

    kernel = build_spatial_map_kernel(site_xy, bounds)
    pair_max_l1: dict[str, float] = {}
    near_identical: list[list[int]] = []
    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            l1 = float(np.sum(np.abs(kernel[:, i] - kernel[:, j])))
            pair_max_l1[f"{i}-{j}"] = round(l1, 6)
            if l1 < 1e-3:
                near_identical.append([i, j])

    train_stats = _split_stats(raw_train)
    flags: list[str] = []
    if near_identical:
        flags.append(f"near_identical_spatial_maps:{near_identical}")
    if any(boundary_splits.values()):
        flags.append("pulse_crosses_split_boundary")

    branch_checks: dict[str, Any] = {}
    if branch_raw_by_role is not None:
        train_doses_by_site = train_stats["doses_by_site"]
        for raw_role, b_raw in sorted(branch_raw_by_role.items()):
            role = _normalize_role(raw_role)
            evs = _extract_pulse_events(b_raw, scale)
            active_sites = sorted({ev["site"] for ev in evs})
            dose_sum = round(float(np.sum(np.abs(b_raw)) / max(float(scale), 1e-6)), 6)
            branch_checks[role] = {
                "active_sites": active_sites,
                "occupied_bins": int(np.sum(np.sum(np.abs(b_raw), axis=1) > 1e-6)),
                "dose_sum": dose_sum,
            }
            if role == "ood_site":
                flags.extend(
                    f"heldout_site_{s}_seen_in_train"
                    for s in active_sites
                    if s in seen_sites
                )
            if role == "matched":
                for s in active_sites:
                    if s not in seen_sites:
                        flags.append(f"familiar_site_{s}_absent_from_train")
                    elif f"{dose_sum:.4g}" not in train_doses_by_site[s]:
                        flags.append(
                            f"familiar_dose_{dose_sum:.4g}_absent_in_train_site_{s}"
                        )

    return {
        "n_sites": n_sites,
        "seen_sites_in_train": seen_sites,
        "unseen_sites_in_train": [s for s in range(n_sites) if s not in seen_sites],
        "site_xy": np.asarray(site_xy, dtype=np.float64)[:, :2].round(4).tolist(),
        "train": train_stats,
        "val": _split_stats(raw_val),
        "test": _split_stats(raw_test),
        "boundary_splits": boundary_splits,
        "spatial_map_pair_l1": pair_max_l1,
        "near_identical_map_pairs": near_identical,
        "branch_checks": branch_checks,
        "flags": flags,
    }


@dataclasses.dataclass
class PreparedWorld:
    world_id: str
    world_path: Path
    family: str
    loc: int
    circuit_id: str
    actuation: str
    encoding: EncodingName
    bin_size: float
    context: int
    horizon: int
    n_channels: int
    n_actions: int
    obs: np.ndarray
    raw_act: np.ndarray
    act: np.ndarray
    i_train: int
    i_dev: int
    train_batch: ForecastBatch
    dev_batch: ForecastBatch
    test_batch: ForecastBatch
    test_origins: list[int]
    snap_times: list[float]
    branch_names: list[str]
    roles_by_name: dict[str, str]
    snap_histories: dict[float, History]
    branch_actions: dict[float, dict[str, np.ndarray]]
    branch_raw_actions: dict[float, dict[str, np.ndarray]]
    nominal_onset_bin: int
    branch_obs_by_stream: dict[float, dict[str, dict[int, np.ndarray]]]
    gt_by_ckpt: dict[float, dict[str, dict[int, float]]]
    command_audit: dict[str, Any]
    input_info: BinnedInputs
    site_xy: np.ndarray
    bounds: tuple[float, float, float, float]
    scale: float
    data_digest: str


def _validate_roles(roles_by_name: dict[str, str]) -> None:
    """Reject missing, duplicate, or unknown command roles."""
    seen: dict[str, str] = {}
    for bname, role in roles_by_name.items():
        if role not in CANONICAL_ROLES:
            raise ValueError(
                f"Branch {bname!r} has unknown role {role!r}; expected one of {CANONICAL_ROLES!r}"
            )
        if role in seen:
            raise ValueError(
                f"Duplicate role {role!r} assigned to {seen[role]!r} and {bname!r}"
            )
        seen[role] = bname
    missing = [r for r in CANONICAL_ROLES if r not in seen]
    if missing:
        raise ValueError(f"Missing required command roles: {missing!r}")


def prepare_world_data(
    world: World | str | Path,
    *,
    encoding: EncodingName = "coordinates",
    grid_x: int = 4,
    grid_y: int = 4,
    bin_size: float = 10.0,
    context: int = 10,
    horizon: int = 10,
    nominal_onset_bin: int = 5,
) -> PreparedWorld:
    """Load and validate clean logged & branch recordings with the chosen encoding."""
    w = world if isinstance(world, World) else World.from_directory(world)
    world_path = Path(w.dir).resolve()
    manifest = w.manifest
    warmup = float(manifest.get("logged", {}).get("warmup", 1000.0))

    logged_rec = w.logged()
    grid = livn.data.group_sources(logged_rec, (grid_x, grid_y))
    assert isinstance(grid, SpatialPartition)
    assert grid.bounds is not None
    bounds = tuple(float(v) for v in grid.bounds)
    assert len(bounds) == 4
    bounds4: tuple[float, float, float, float] = (
        bounds[0],
        bounds[1],
        bounds[2],
        bounds[3],
    )

    obs = np.asarray(
        livn.data.bin_spikes(logged_rec, bin_size, groups=grid, start=warmup).values,
        dtype=np.float32,
    ).T
    log_inputs = livn.data.bin_inputs(logged_rec, bin_size, start=warmup)
    if log_inputs.site_xy is None or len(log_inputs.channel_ids) == 0:
        raise ValueError(f"World {w.id!r} logged recording has no stimulus channels")
    raw_act = log_inputs.values
    site_xy = np.asarray(log_inputs.site_xy, dtype=np.float64)
    scale = worlds_scale(log_inputs, expected_actuation=w.entry.actuation)

    n_total = len(obs)
    i_train = int(0.65 * n_total)
    i_dev = int(0.80 * n_total)
    raw_train = raw_act[:i_train]
    raw_val = raw_act[i_train:i_dev]
    raw_test = raw_act[i_dev:]
    seen_sites = [
        s
        for s in range(raw_train.shape[1])
        if float(np.max(np.abs(raw_train[:, s]))) > 1e-6
    ]

    act = (
        log_inputs.spatial(bounds4, scale=scale)
        if encoding == "coordinates"
        else encode_actions(
            raw_act,
            encoding,
            site_xy=site_xy,
            bounds=bounds4,
            scale=scale,
            seen_sites=seen_sites,
            grid_x=grid_x,
            grid_y=grid_y,
        )
    )

    stride = 2
    train_batch = ForecastBatch.from_arrays(
        obs[:i_train], act[:i_train], context=context, horizon=horizon, stride=stride
    )
    dev_batch = ForecastBatch.from_arrays(
        obs[i_train:i_dev],
        act[i_train:i_dev],
        context=context,
        horizon=horizon,
        stride=stride,
    )
    test_batch = ForecastBatch.from_arrays(
        obs[i_dev:], act[i_dev:], context=context, horizon=horizon, stride=stride
    )
    test_origins = list(range(i_dev + context, n_total - horizon + 1, stride))

    snaps_by_t: dict[float, dict[str, dict[str, Any]]] = {}
    for row in w.branches().to_dict("records"):
        t_snap = float(row["snapshot_t"])
        bname = str(row["name"])
        role = _normalize_role(str(row["role"]))
        b_rec = livn.data.open(str(row["path"]))
        b_obs = np.asarray(
            livn.data.bin_spikes(b_rec, bin_size, groups=grid).values,
            dtype=np.float32,
        ).T
        b_inputs = align_branch_inputs(
            livn.data.bin_inputs(b_rec, bin_size),
            log_inputs,
            role=role,
            branch_name=bname,
        )
        bucket = snaps_by_t.setdefault(t_snap, {})
        default_sid = len(bucket[bname]["by_stream"]) if bname in bucket else 0
        sid = int(row.get("noise_stream", default_sid))
        entry = record_branch_stream(
            bucket,
            branch_name=bname,
            role=role,
            aligned_inputs=b_inputs,
            stream_id=sid,
            t_snap=t_snap,
            encode_fn=lambda bi: (
                bi.spatial(bounds4, scale=scale)
                if encoding == "coordinates"
                else encode_actions(
                    bi.values,
                    encoding,
                    site_xy=site_xy,
                    bounds=bounds4,
                    scale=scale,
                    seen_sites=seen_sites,
                    grid_x=grid_x,
                    grid_y=grid_y,
                )
            ),
        )
        entry.setdefault("by_stream", {})[sid] = float(b_obs.sum())
        entry.setdefault("obs_by_stream", {})[sid] = b_obs

    snap_times = sorted(snaps_by_t)
    if not snap_times:
        raise ValueError(f"World {w.id!r} has no branch snapshots")

    branch_names = list(snaps_by_t[snap_times[0]].keys())
    roles_by_name = {b: str(snaps_by_t[snap_times[0]][b]["role"]) for b in branch_names}
    _validate_roles(roles_by_name)

    expected_streams = sorted(
        snaps_by_t[snap_times[0]][branch_names[0]]["by_stream"].keys()
    )
    for t_snap in snap_times:
        if set(snaps_by_t[t_snap].keys()) != set(branch_names):
            raise ValueError(
                f"Branch set mismatch at t={t_snap:g}: "
                f"{sorted(snaps_by_t[t_snap].keys())} != {sorted(branch_names)}"
            )
        for bname in branch_names:
            if str(snaps_by_t[t_snap][bname]["role"]) != roles_by_name[bname]:
                raise ValueError(
                    f"Role changed across snapshots for {bname!r} at t={t_snap:g}"
                )
            got_streams = sorted(snaps_by_t[t_snap][bname]["by_stream"].keys())
            if got_streams != expected_streams:
                raise ValueError(
                    f"Stream set mismatch for {bname!r} at t={t_snap:g}: "
                    f"{got_streams} != {expected_streams}"
                )

    snap_histories: dict[float, History] = {}
    for t_snap in snap_times:
        end_bin = int(np.clip(round((t_snap - warmup) / bin_size), context, len(obs)))
        snap_histories[t_snap] = History(
            jnp.asarray(obs[end_bin - context : end_bin], dtype=jnp.float32),
            jnp.asarray(act[end_bin - context : end_bin], dtype=jnp.float32),
        )

    branch_actions = {
        t: {b: snaps_by_t[t][b]["actions"] for b in branch_names} for t in snap_times
    }
    branch_raw_actions = {
        t: {b: snaps_by_t[t][b]["raw_actions"] for b in branch_names}
        for t in snap_times
    }
    # Validate active branch onsets against the shared nominal onset
    for t in snap_times:
        for b in branch_names:
            if roles_by_name[b] == "quiet":
                continue
            mag = np.sum(np.abs(branch_raw_actions[t][b]), axis=-1)
            nz = np.flatnonzero(mag > 1e-6)
            if len(nz) == 0 or int(nz[0]) != int(nominal_onset_bin):
                raise ValueError(
                    f"Active branch {b!r} at t={t:g} onset bin "
                    f"{int(nz[0]) if len(nz) else None} != nominal_onset_bin={nominal_onset_bin}"
                )

    branch_obs_by_stream = {
        t: {b: dict(snaps_by_t[t][b]["obs_by_stream"]) for b in branch_names}
        for t in snap_times
    }
    gt_by_ckpt = {
        t: {b: dict(snaps_by_t[t][b]["by_stream"]) for b in branch_names}
        for t in snap_times
    }

    branch_raw_by_role = {
        roles_by_name[b]: branch_raw_actions[snap_times[0]][b] for b in branch_names
    }
    cmd_audit = audit_command_splits(
        raw_train,
        raw_val,
        raw_test,
        site_xy=site_xy,
        bounds=bounds4,
        scale=scale,
        branch_raw_by_role=branch_raw_by_role,
    )

    # Hash the actual consumed arrays so stage identity verifies the data itself
    h = hashlib.sha256()
    h.update(obs.tobytes())
    h.update(raw_act.tobytes())
    h.update(act.tobytes())
    for t in snap_times:
        for b in branch_names:
            h.update(branch_actions[t][b].tobytes())
            for sid in sorted(branch_obs_by_stream[t][b]):
                h.update(branch_obs_by_stream[t][b][sid].tobytes())
    data_digest = h.hexdigest()

    fam_clean = str(manifest["family"]).replace("_regimes", "")
    return PreparedWorld(
        world_id=w.id,
        world_path=world_path,
        family=str(manifest["family"]),
        loc=int(manifest["loc"]),
        circuit_id=f"{fam_clean}_loc{manifest['loc']}",
        actuation=w.entry.actuation,
        encoding=encoding,
        bin_size=bin_size,
        context=context,
        horizon=horizon,
        n_channels=obs.shape[-1],
        n_actions=act.shape[-1],
        obs=obs,
        raw_act=raw_act,
        act=act,
        i_train=i_train,
        i_dev=i_dev,
        train_batch=train_batch,
        dev_batch=dev_batch,
        test_batch=test_batch,
        test_origins=test_origins,
        snap_times=snap_times,
        branch_names=branch_names,
        roles_by_name=roles_by_name,
        snap_histories=snap_histories,
        branch_actions=branch_actions,
        branch_raw_actions=branch_raw_actions,
        nominal_onset_bin=int(nominal_onset_bin),
        branch_obs_by_stream=branch_obs_by_stream,
        gt_by_ckpt=gt_by_ckpt,
        command_audit=cmd_audit,
        input_info=log_inputs,
        site_xy=site_xy,
        bounds=bounds4,
        scale=scale,
        data_digest=data_digest,
    )


def run_prepare_stage(
    world: World | str | Path,
    *,
    encoding: EncodingName = "coordinates",
    out_dir: Path | str,
    release_manifest: Path | None = None,
) -> dict[str, Any]:
    """Stage 1: validate world recordings, encoding, and protocol coverage."""
    t0 = time.perf_counter()
    pw = prepare_world_data(world, encoding=encoding)
    elapsed_s = time.perf_counter() - t0
    manifest_path, manifest_sha = _resolve_release_manifest(
        pw.world_path, release_manifest
    )

    out_path = Path(out_dir)
    _assert_safe_output_dir(out_path, pw.world_path)
    out_path.mkdir(parents=True, exist_ok=True)

    prep_id = _stage_identity(
        {
            "stage": "prep",
            "world": pw.world_id,
            "encoding": encoding,
            "data_digest": pw.data_digest,
            "release_manifest_sha256": manifest_sha,
            "scoring_version": SCORING_VERSION,
            "bin_size": pw.bin_size,
            "context": pw.context,
            "horizon": pw.horizon,
            "nominal_onset_bin": pw.nominal_onset_bin,
        }
    )
    prep_report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "stage": "prep",
        "prep_id": prep_id,
        "world": pw.world_id,
        "family": pw.family,
        "loc": pw.loc,
        "circuit_id": pw.circuit_id,
        "actuation": pw.actuation,
        "encoding": encoding,
        "scoring_version": SCORING_VERSION,
        "release_manifest_path": str(manifest_path) if manifest_path else None,
        "release_manifest_sha256": manifest_sha,
        "data_digest": pw.data_digest,
        "source_sha256": _source_digest(),
        "lockfile_sha256": _lockfile_digest(),
        "bin_size": pw.bin_size,
        "context": pw.context,
        "horizon": pw.horizon,
        "nominal_onset_bin": pw.nominal_onset_bin,
        "n_bins": len(pw.obs),
        "split_bounds": {"i_train": pw.i_train, "i_dev": pw.i_dev},
        "n_channels": pw.n_channels,
        "n_actions": pw.n_actions,
        "input_channel_ids": list(pw.input_info.channel_ids),
        "input_units": list(pw.input_info.units),
        "bounds": list(pw.bounds),
        "scale": pw.scale,
        "snap_times": pw.snap_times,
        "branch_names": pw.branch_names,
        "roles_by_name": pw.roles_by_name,
        "stream_ids": sorted(
            pw.gt_by_ckpt[pw.snap_times[0]][pw.branch_names[0]].keys()
        ),
        "n_simulator_outcomes": sum(
            len(pw.gt_by_ckpt[t][b]) for t in pw.snap_times for b in pw.branch_names
        ),
        "command_audit": pw.command_audit,
        "prep_s": round(elapsed_s, 3),
    }
    prep_sha = _write_strict_json(out_path / "prep.json", prep_report)
    _write_strict_json(
        out_path / STAGE_MARKERS["prep"],
        {
            "schema": SCHEMA_VERSION,
            "stage": "prep",
            "prep_id": prep_id,
            "world": pw.world_id,
            "encoding": encoding,
            "data_digest": pw.data_digest,
            "release_manifest_sha256": manifest_sha,
            "files": {"prep.json": prep_sha},
        },
    )
    return prep_report


# ---------------------------------------------------------------------------
# Stage 2 · Fitting: continuous trajectories, curves, durable checkpoints
# ---------------------------------------------------------------------------


def _save_checkpoint_bundle(
    ckpt_dir: Path,
    step_id: int,
    model: Any,
    *,
    architecture: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, str]:
    """Save one model snapshot via ``livn.optimization.checkpoint.save_model``."""
    target = ckpt_dir / f"step_{step_id}"
    save_model(target, model, metadata=metadata, architecture=architecture)
    digests: dict[str, str] = {}
    for fp in sorted(target.rglob("*")):
        if fp.is_file():
            rel = str(fp.relative_to(ckpt_dir.parent))
            digests[rel] = _sha256_file(fp)
    return digests


def run_fit_stage(
    world: World | str | Path,
    *,
    model_name: str,
    encoding: EncodingName = "coordinates",
    seed: int = 0,
    budgets: Sequence[int] | None = None,
    eval_every: int = 25,
    learning_rate: float = 1e-2,
    out_dir: Path | str,
    release_manifest: Path | None = None,
    allow_custom: bool = False,
    prepared: PreparedWorld | None = None,
) -> dict[str, Any]:
    """Stage 2: train one continuous trajectory and persist durable checkpoints."""
    if budgets is None:
        budgets = BUDGETS if encoding == "coordinates" else ALT_ENCODING_BUDGETS
    budget_list = validate_study_job(
        model_name, encoding, budgets, eval_every, allow_custom=allow_custom
    )
    max_steps = budget_list[-1]

    t_prep0 = time.perf_counter()
    pw = (
        prepared
        if prepared is not None
        else prepare_world_data(world, encoding=encoding)
    )
    if pw.encoding != encoding:
        raise ValueError(
            f"PreparedWorld encoding {pw.encoding!r} != requested {encoding!r}"
        )
    prep_s = time.perf_counter() - t_prep0

    manifest_path, manifest_sha = _resolve_release_manifest(
        pw.world_path, release_manifest
    )

    model_seed = _model_seed(model_name)
    init_key, fit_key, _sample_key = derive_keys(seed, model_name)
    m0 = surrogates.make(
        model_name,
        pw.n_channels,
        pw.n_actions,
        context=pw.context,
        train_obs=pw.obs[: pw.i_train],
        key=init_key,
    )
    psummary = parameter_summary(m0)
    eff_lr = effective_learning_rate(m0, learning_rate)

    fit_id = _stage_identity(
        {
            "stage": "fit",
            "world": pw.world_id,
            "data_digest": pw.data_digest,
            "model": model_name,
            "encoding": encoding,
            "seed": int(seed),
            "budgets": budget_list,
            "eval_every": int(eval_every),
            "learning_rate_requested": float(learning_rate),
            "learning_rate_effective": eff_lr,
            "scoring_version": SCORING_VERSION,
            "release_manifest_sha256": manifest_sha,
        }
    )

    out_path = Path(out_dir)
    _assert_safe_output_dir(out_path, pw.world_path)
    marker = out_path / STAGE_MARKERS["fit"]
    if marker.is_file():
        existing = verify_stage(out_path, "fit")
        if existing.get("fit_id") != fit_id:
            raise ValueError(
                f"Output directory {out_path} already has a completed fit with "
                f"different fit_id ({existing.get('fit_id')} != {fit_id})"
            )
        return json.loads((out_path / "fit_report.json").read_text(encoding="utf-8"))

    out_path.mkdir(parents=True, exist_ok=True)
    learning_curve: list[dict[str, Any]] = []
    saved_models: dict[int, Any] = {}
    budget_map: dict[int, dict[str, Any]] = {}
    best_so_far: dict[str, Any] = {"step": None, "val_nll": float("inf"), "model": None}

    def _observer(step: int, cand: Any, val_nll: float, state: Any) -> None:
        del state
        tr_nll = _batch_nll(
            cand, pw.train_batch, horizon=pw.horizon, n_channels=pw.n_channels
        )
        learning_curve.append(
            {
                "step": int(step),
                "train_nll": tr_nll,
                "val_nll": float(val_nll),
            }
        )
        if np.isfinite(val_nll) and float(val_nll) < best_so_far["val_nll"]:
            best_so_far["step"] = int(step)
            best_so_far["val_nll"] = float(val_nll)
            best_so_far["model"] = cand

        if int(step) in budget_list:
            saved_models[int(step)] = cand
            if best_so_far["step"] is not None:
                b_step = int(best_so_far["step"])
                saved_models[b_step] = best_so_far["model"]
                budget_map[int(step)] = {
                    "endpoint_step": int(step),
                    "selected_step": b_step,
                    "selection_valid": True,
                }
            else:
                budget_map[int(step)] = {
                    "endpoint_step": int(step),
                    "selected_step": None,
                    "selection_valid": False,
                }

    t_fit0 = time.perf_counter()
    fit_model(
        m0,
        pw.train_batch,
        val_batch=pw.dev_batch,
        eval_every=eval_every,
        steps=max_steps,
        learning_rate=learning_rate,
        key=fit_key,
        observer=_observer,
    )
    fit_s = time.perf_counter() - t_fit0

    missing_budgets = [b for b in budget_list if b not in budget_map]
    if missing_budgets:
        raise RuntimeError(
            f"Fitting terminated without recording requested budgets {missing_budgets!r}"
        )

    arch = _model_architecture_contract(
        model_name,
        encoding,
        n_channels=pw.n_channels,
        n_actions=pw.n_actions,
        context=pw.context,
    )
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_digests: dict[str, str] = {}
    for step_id, mod in sorted(saved_models.items()):
        ckpt_digests.update(
            _save_checkpoint_bundle(
                ckpt_dir,
                step_id,
                mod,
                architecture=arch,
                metadata={
                    "fit_id": fit_id,
                    "world": pw.world_id,
                    "model": model_name,
                    "encoding": encoding,
                    "seed": int(seed),
                    "step": int(step_id),
                },
            )
        )

    fit_report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "stage": "fit",
        "fit_id": fit_id,
        "world": pw.world_id,
        "family": pw.family,
        "loc": pw.loc,
        "circuit_id": pw.circuit_id,
        "actuation": pw.actuation,
        "model": model_name,
        "encoding": encoding,
        "seed": int(seed),
        "model_seed": model_seed,
        "scoring_version": SCORING_VERSION,
        "release_manifest_path": str(manifest_path) if manifest_path else None,
        "release_manifest_sha256": manifest_sha,
        "data_digest": pw.data_digest,
        "source_sha256": _source_digest(),
        "lockfile_sha256": _lockfile_digest(),
        "n_channels": pw.n_channels,
        "n_actions": pw.n_actions,
        "context": pw.context,
        "param_count_total": psummary["total"],
        "param_count_trainable": psummary["trainable"],
        "learning_rate_requested": float(learning_rate),
        "learning_rate_effective": eff_lr,
        "eval_every": int(eval_every),
        "budgets": budget_list,
        "saved_steps": sorted(saved_models.keys()),
        "architecture": arch,
        "prep_s": round(prep_s, 3),
        "fit_s": round(fit_s, 3),
        "command_audit": pw.command_audit,
        "learning_curve": learning_curve,
        "budget_map": {str(k): v for k, v in sorted(budget_map.items())},
    }
    rep_sha = _write_strict_json(out_path / "fit_report.json", fit_report)
    _write_strict_json(
        marker,
        {
            "schema": SCHEMA_VERSION,
            "stage": "fit",
            "fit_id": fit_id,
            "data_digest": pw.data_digest,
            "release_manifest_sha256": manifest_sha,
            "scoring_version": SCORING_VERSION,
            "files": {"fit_report.json": rep_sha, **ckpt_digests},
        },
    )
    return fit_report


# ---------------------------------------------------------------------------
# Stage 3 · Scoring: frozen-model evaluation + Analysis C feedback diagnostics
# ---------------------------------------------------------------------------


def _per_window_nll(
    model: Any,
    batch: ForecastBatch,
    *,
    horizon: int,
    n_channels: int,
) -> np.ndarray:
    scores = jax.vmap(lambda h, a, y: score_model(model, h, a, y))(
        batch.history, batch.actions, batch.observations
    )
    return np.asarray(-scores / float(horizon * n_channels), dtype=np.float64)


def _evaluate_frozen_model(
    model: Any,
    pw: PreparedWorld,
    *,
    model_name: str,
    seed: int = 0,
    n_samples: int = 32,
) -> dict[str, Any]:
    """Score one frozen model on train/val/test NLL and branch contrasts."""
    train_nll = _batch_nll(
        model, pw.train_batch, horizon=pw.horizon, n_channels=pw.n_channels
    )
    val_nll = _batch_nll(
        model, pw.dev_batch, horizon=pw.horizon, n_channels=pw.n_channels
    )
    test_win_nll = _per_window_nll(
        model, pw.test_batch, horizon=pw.horizon, n_channels=pw.n_channels
    )
    test_nll = float(np.mean(test_win_nll))
    test_stim_flags = [
        bool(np.any(np.abs(pw.raw_act[orig : orig + pw.horizon]) > 1e-6))
        for orig in pw.test_origins
    ]

    model_seed = _model_seed(model_name)
    _, _, sample_key = derive_keys(seed, model_name)
    per_snap_totals: dict[float, dict[str, np.ndarray]] = {}
    per_snap_pop_bins: dict[str, dict[str, list[list[float]]]] = {}

    for s_idx, t_snap in enumerate(pw.snap_times):
        per_snap_totals[t_snap] = {}
        t_key = f"{t_snap:g}"
        per_snap_pop_bins[t_key] = {}
        for b_idx, bname in enumerate(pw.branch_names):
            b_key = branch_rollout_key(sample_key, s_idx, b_idx)
            b_act = jnp.asarray(pw.branch_actions[t_snap][bname], dtype=jnp.float32)
            samples = np.asarray(
                sample_model(
                    model, pw.snap_histories[t_snap], b_act, n_samples, key=b_key
                ),
                dtype=np.float64,
            )
            pop_bins = np.sum(samples, axis=-1)
            per_snap_pop_bins[t_key][bname] = pop_bins.tolist()
            per_snap_totals[t_snap][bname] = np.sum(pop_bins, axis=-1)

    has_nonfinite = any(
        not np.all(np.isfinite(per_snap_totals[t][b]))
        for t in pw.snap_times
        for b in pw.branch_names
    )
    has_overflow = any(
        np.all(np.isfinite(per_snap_totals[t][b]))
        and float(np.max(np.abs(per_snap_totals[t][b]))) > 1e6
        for t in pw.snap_times
        for b in pw.branch_names
    )

    if has_nonfinite:
        return {
            "train_nll": train_nll,
            "val_nll": val_nll,
            "test_nll": test_nll,
            "test_window_nlls": test_win_nll.tolist(),
            "test_origins": pw.test_origins,
            "test_window_has_stim": test_stim_flags,
            "diverged": True,
            "eligible": False,
            "failure_reason": "nonfinite_rollout",
            "mean_contrast_mae": None,
            "pooled_contrast_mae": None,
            "ood_mae": None,
            "role_errors": {},
            "mae_ci95": [None, None],
            "ood_mae_ci95": [None, None],
            "decision_metrics": None,
            "rollout_pop_bins": per_snap_pop_bins,
        }

    pred_by_ckpt = {
        t: {b: float(per_snap_totals[t][b].mean()) for b in pw.branch_names}
        for t in pw.snap_times
    }
    scored = score_predictions(
        pw.gt_by_ckpt,
        pred_by_ckpt,
        roles=pw.roles_by_name,
        reference_key="quiet",
        analytic_zero=False,
        objective="target_matching",
    )
    role_errs = {v["role"]: float(v["abs_err"]) for v in scored["contrasts"].values()}
    ood_mae = float(0.5 * (role_errs["ood_site"] + role_errs["ood_dose"]))
    mean_mae = float(scored["mean_contrast_mae"])
    diverged = bool(has_overflow or not np.isfinite(mean_mae) or mean_mae > 1e6)
    eligible = bool(not diverged and np.isfinite(val_nll) and np.isfinite(ood_mae))

    gt_contrasts_by_t = {
        t: {
            b: float(scored["gt_per_unit"][t][b]["gt_contrast"])
            for b in scored["gt_per_unit"][t]
        }
        for t in pw.snap_times
    }
    boot_all = RolloutBootstrapResult.run(
        gt_contrasts_by_t,
        per_snap_totals,
        reference_key="quiet",
        n_boot=200,
        ci=0.95,
        seed=seed + model_seed + 13,
    )
    ood_names = [
        b for b in pw.branch_names if pw.roles_by_name[b] in ("ood_site", "ood_dose")
    ]
    boot_ood = RolloutBootstrapResult.run(
        {t: {b: gt_contrasts_by_t[t][b] for b in ood_names} for t in pw.snap_times},
        {
            t: {b: per_snap_totals[t][b] for b in ("quiet", *ood_names)}
            for t in pw.snap_times
        },
        reference_key="quiet",
        n_boot=200,
        ci=0.95,
        seed=seed + model_seed + 17,
    )
    return {
        "train_nll": train_nll,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "test_window_nlls": test_win_nll.tolist(),
        "test_origins": pw.test_origins,
        "test_window_has_stim": test_stim_flags,
        "diverged": diverged,
        "eligible": eligible,
        "failure_reason": "overflow_rollout" if diverged else None,
        "mean_contrast_mae": mean_mae,
        "pooled_contrast_mae": float(scored["pooled_contrast_mae"]),
        "ood_mae": ood_mae,
        "role_errors": role_errs,
        "mae_ci95": [float(boot_all.ci[0]), float(boot_all.ci[1])],
        "ood_mae_ci95": [float(boot_ood.ci[0]), float(boot_ood.ci[1])],
        "decision_metrics": scored["decision_metrics"],
        "rollout_pop_bins": per_snap_pop_bins,
    }


def conditional_means_observed(
    model: Any,
    history: History,
    actions: jnp.ndarray,
    observations: jnp.ndarray,
) -> np.ndarray:
    """One-step-ahead predictive means ``(H, C)`` via the model's own scan."""
    if isinstance(model, surrogates.ControlledLatentODE):
        return np.asarray(model.predict(history, actions).mean, dtype=np.float64)
    if hasattr(model, "conditional_means"):
        return np.asarray(
            model.conditional_means(history, actions, observations), dtype=np.float64
        )
    raise TypeError(
        f"Model {type(model).__name__!r} does not implement conditional_means "
        f"for Analysis C feedback diagnostics"
    )


def conditional_means_free(
    model: Any,
    history: History,
    actions: jnp.ndarray,
    *,
    n_samples: int = 32,
    key: jax.Array,
) -> tuple[np.ndarray, np.ndarray]:
    """Free-rollout conditional means ``(H, C)`` and ``(n_samples, H, C)`` counts.

    Draws once via ``sample_model`` (identical to Analysis A and ``eval.py``),
    then evaluates ``model.conditional_means`` on the sampled histories (or
    uses ``model.predict(...).mean`` for open-loop ``ControlledLatentODE``).
    """
    samples = sample_model(model, history, actions, n_samples, key=key)
    samples_np = np.asarray(samples, dtype=np.float64)
    if isinstance(model, surrogates.ControlledLatentODE):
        analytic = np.asarray(model.predict(history, actions).mean, dtype=np.float64)
        return analytic, samples_np
    if hasattr(model, "conditional_means"):
        all_means = jax.vmap(lambda y: model.conditional_means(history, actions, y))(
            samples
        )
        return np.asarray(jnp.mean(all_means, axis=0), dtype=np.float64), samples_np
    raise TypeError(
        f"Model {type(model).__name__!r} does not implement conditional_means "
        f"for Analysis C feedback diagnostics"
    )


def _window_slices(
    short_horizon: int, long_horizon: int, onset_bin: int
) -> dict[str, tuple[int, int]]:
    """Shared half-open bin slices applied identically to active and quiet branches."""
    if onset_bin < 0 or short_horizon <= 0 or long_horizon < short_horizon:
        raise ValueError(
            f"Invalid window parameters onset={onset_bin}, short={short_horizon}, long={long_horizon}"
        )
    if onset_bin >= short_horizon:
        raise ValueError(
            f"onset_bin={onset_bin} must be strictly less than short_horizon={short_horizon}"
        )
    return {
        "pre_pulse": (0, onset_bin),
        "short": (0, short_horizon),
        "long": (0, long_horizon),
        "post_onset_short": (onset_bin, short_horizon),
        "post_onset_long": (onset_bin, long_horizon),
    }


def evaluate_horizon_and_feedback(
    pw: PreparedWorld,
    model: Any,
    *,
    model_name: str,
    seed: int = 0,
    n_samples: int = 32,
    short_horizon: int = 10,
    long_horizon: int = 25,
    onset_bin: int | None = None,
) -> dict[str, Any]:
    """Analysis C: matched-origin horizon, observed vs free feedback, and input shift."""
    eff_onset = pw.nominal_onset_bin if onset_bin is None else int(onset_bin)
    windows = _window_slices(short_horizon, long_horizon, eff_onset)

    ctx = pw.context
    n_channels = pw.n_channels
    test_obs = pw.obs[pw.i_dev :]
    test_act = pw.act[pw.i_dev :]
    test_raw = pw.raw_act[pw.i_dev :]
    stride = 2
    origins = list(range(ctx, len(test_obs) - long_horizon + 1, stride))

    _, _, sample_key = derive_keys(seed, model_name)
    log_key = jax.random.fold_in(sample_key, 900_000)

    is_ode = isinstance(model, surrogates.ControlledLatentODE)
    if not is_ode and not hasattr(model, "conditional_means"):
        raise TypeError(
            f"Model {type(model).__name__!r} does not implement conditional_means "
            f"for Analysis C feedback diagnostics"
        )

    @eqx.filter_jit
    def _eval_origin_chunk(mod, h_obs_b, h_act_b, a_long_b, y_long_b, keys_b):
        def _one(ho, ha, al, yl, k):
            h = History(ho, ha)
            s_short = -score_model(mod, h, al[:short_horizon], yl[:short_horizon]) / (
                short_horizon * n_channels
            )
            s_long = -score_model(mod, h, al, yl) / (long_horizon * n_channels)
            if is_ode:
                m_obs = mod.predict(h, al).mean
                m_free = m_obs
            else:
                m_obs = mod.conditional_means(h, al, yl)
                draws = sample_model(mod, h, al, n_samples, key=k)
                m_free = jnp.mean(
                    jax.vmap(lambda dy: mod.conditional_means(h, al, dy))(draws),
                    axis=0,
                )
            obs_err = jnp.mean(jnp.abs(m_obs - yl), axis=-1)
            free_err = jnp.mean(jnp.abs(m_free - yl), axis=-1)
            return s_short, s_long, obs_err, free_err

        return jax.vmap(_one)(h_obs_b, h_act_b, a_long_b, y_long_b, keys_b)

    nll_short: list[float] = []
    nll_long: list[float] = []
    origin_has_stim_short: list[bool] = []
    nll_short_stim: list[float] = []
    nll_short_quiet: list[float] = []
    obs_mae_by_lead_list: list[np.ndarray] = []
    free_mae_by_lead_list: list[np.ndarray] = []

    chunk_size = 32
    for start_idx in range(0, len(origins), chunk_size):
        chunk_origins = origins[start_idx : start_idx + chunk_size]
        h_obs_b = jnp.asarray(
            np.stack([test_obs[t0 - ctx : t0] for t0 in chunk_origins], axis=0),
            dtype=jnp.float32,
        )
        h_act_b = jnp.asarray(
            np.stack([test_act[t0 - ctx : t0] for t0 in chunk_origins], axis=0),
            dtype=jnp.float32,
        )
        a_long_b = jnp.asarray(
            np.stack(
                [test_act[t0 : t0 + long_horizon] for t0 in chunk_origins], axis=0
            ),
            dtype=jnp.float32,
        )
        y_long_b = jnp.asarray(
            np.stack(
                [test_obs[t0 : t0 + long_horizon] for t0 in chunk_origins], axis=0
            ),
            dtype=jnp.float32,
        )
        keys_b = jnp.stack(
            [
                jax.random.fold_in(log_key, start_idx + i)
                for i in range(len(chunk_origins))
            ],
            axis=0,
        )
        ss_b, sl_b, oe_b, fe_b = _eval_origin_chunk(
            model, h_obs_b, h_act_b, a_long_b, y_long_b, keys_b
        )
        ss_np = np.asarray(ss_b, dtype=np.float64)
        sl_np = np.asarray(sl_b, dtype=np.float64)
        oe_np = np.asarray(oe_b, dtype=np.float64)
        fe_np = np.asarray(fe_b, dtype=np.float64)
        for i, t0 in enumerate(chunk_origins):
            s_short = float(ss_np[i])
            s_long = float(sl_np[i])
            nll_short.append(s_short)
            nll_long.append(s_long)
            has_stim = bool(np.any(np.abs(test_raw[t0 : t0 + short_horizon]) > 1e-6))
            origin_has_stim_short.append(has_stim)
            if has_stim:
                nll_short_stim.append(s_short)
            else:
                nll_short_quiet.append(s_short)
            obs_mae_by_lead_list.append(oe_np[i])
            free_mae_by_lead_list.append(fe_np[i])

    if obs_mae_by_lead_list:
        obs_mae_lead: np.ndarray | None = np.mean(
            np.stack(obs_mae_by_lead_list, axis=0), axis=0
        )
        free_mae_lead: np.ndarray | None = np.mean(
            np.stack(free_mae_by_lead_list, axis=0), axis=0
        )
        log_unavail: str | None = None
    else:
        obs_mae_lead = None
        free_mae_lead = None
        log_unavail = "no_valid_origins"

    # Branch evaluations: draw ONE 250 ms trajectory per (t_snap, bname) with A's key
    free_by_ckpt: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for s_idx, t_snap in enumerate(pw.snap_times):
        free_by_ckpt[t_snap] = {}
        h = pw.snap_histories[t_snap]
        for b_idx, bname in enumerate(pw.branch_names):
            b_arr = pw.branch_actions[t_snap][bname]
            if len(b_arr) < long_horizon:
                raise ValueError(
                    f"Branch {bname!r} at t={t_snap:g} has {len(b_arr)} bins < long_horizon={long_horizon}"
                )
            b_act = jnp.asarray(b_arr[:long_horizon], dtype=jnp.float32)
            b_key = branch_rollout_key(sample_key, s_idx, b_idx)
            free_by_ckpt[t_snap][bname] = conditional_means_free(
                model, h, b_act, n_samples=n_samples, key=b_key
            )

    branch_report: dict[str, dict[str, Any]] = {}
    pred_by_win: dict[str, dict[float, dict[str, float]]] = {
        wname: {t: {} for t in pw.snap_times} for wname in windows
    }
    gt_by_win: dict[str, dict[float, dict[str, dict[int, float]]]] = {
        wname: {t: {} for t in pw.snap_times} for wname in windows
    }
    pop_bins_by_ckpt: dict[str, dict[str, list[list[float]]]] = {
        f"{t:g}": {} for t in pw.snap_times
    }

    for bname in pw.branch_names:
        obs_win_lists: dict[str, list[float]] = {wname: [] for wname in windows}
        free_win_lists: dict[str, list[float]] = {wname: [] for wname in windows}
        per_ckpt_detail: dict[str, dict[str, Any]] = {}

        for t_snap in pw.snap_times:
            h = pw.snap_histories[t_snap]
            b_act = jnp.asarray(
                pw.branch_actions[t_snap][bname][:long_horizon], dtype=jnp.float32
            )
            m_free, samples = free_by_ckpt[t_snap][bname]
            pop_bins_by_ckpt[f"{t_snap:g}"][bname] = np.sum(samples, axis=-1).tolist()

            draw_totals: dict[str, np.ndarray] = {}
            for wname, (lo, hi) in windows.items():
                dtot = np.sum(samples[:, lo:hi, :], axis=(-2, -1))
                draw_totals[wname] = dtot
                pred_by_win[wname][t_snap][bname] = float(np.mean(dtot))

            st_obs: dict[str, list[float]] = {wname: [] for wname in windows}
            st_free: dict[str, list[float]] = {wname: [] for wname in windows}
            gt_maps: dict[str, dict[int, float]] = {wname: {} for wname in windows}

            for sid, y_arr in sorted(pw.branch_obs_by_stream[t_snap][bname].items()):
                y_slice = np.asarray(y_arr[:long_horizon], dtype=np.float64)
                y_j = jnp.asarray(y_slice, dtype=jnp.float32)
                m_obs = conditional_means_observed(model, h, b_act, y_j)
                for wname, (lo, hi) in windows.items():
                    if hi > lo:
                        st_obs[wname].append(
                            float(np.mean(np.abs(m_obs[lo:hi] - y_slice[lo:hi])))
                        )
                        st_free[wname].append(
                            float(np.mean(np.abs(m_free[lo:hi] - y_slice[lo:hi])))
                        )
                    gt_maps[wname][sid] = float(np.sum(y_slice[lo:hi]))

            for wname in windows:
                gt_by_win[wname][t_snap][bname] = gt_maps[wname]
                if st_obs[wname]:
                    obs_win_lists[wname].append(float(np.mean(st_obs[wname])))
                    free_win_lists[wname].append(float(np.mean(st_free[wname])))

            per_ckpt_detail[f"{t_snap:g}"] = {
                "windows": {wname: [lo, hi] for wname, (lo, hi) in windows.items()},
                "free_draw_totals": {
                    wname: draw_totals[wname].tolist() for wname in windows
                },
                "gt_stream_totals": {
                    wname: {str(k): v for k, v in gt_maps[wname].items()}
                    for wname in windows
                },
            }

        win_metrics: dict[str, Any] = {}
        for wname in windows:
            if obs_win_lists[wname]:
                om = float(np.mean(obs_win_lists[wname]))
                fm = float(np.mean(free_win_lists[wname]))
                win_metrics[wname] = {
                    "observed_mae": om,
                    "free_mae": fm,
                    "feedback_gap": fm - om,
                }
            else:
                win_metrics[wname] = {
                    "observed_mae": None,
                    "free_mae": None,
                    "feedback_gap": None,
                }

        branch_report[bname] = {
            "role": pw.roles_by_name[bname],
            "windows": win_metrics,
            "per_checkpoint": per_ckpt_detail,
        }

    def _contrast_summary(wname: str) -> dict[str, Any]:
        gt_map = gt_by_win[wname]
        pred_map = pred_by_win[wname]
        if any(
            not np.isfinite(pred_map[t][b]) or abs(pred_map[t][b]) > 1e6
            for t in pw.snap_times
            for b in pw.branch_names
        ):
            return {
                "diverged": True,
                "mean_contrast_mae": None,
                "ood_mae": None,
                "role_errors": {},
            }
        sc = score_predictions(
            gt_map,
            pred_map,
            roles=pw.roles_by_name,
            reference_key="quiet",
            analytic_zero=False,
            objective="target_matching",
        )
        r_errs = {v["role"]: float(v["abs_err"]) for v in sc["contrasts"].values()}
        return {
            "diverged": False,
            "mean_contrast_mae": float(sc["mean_contrast_mae"]),
            "ood_mae": float(0.5 * (r_errs["ood_site"] + r_errs["ood_dose"])),
            "role_errors": r_errs,
        }

    return {
        "schema": SCHEMA_VERSION,
        "stage": "analysis_c",
        "world": pw.world_id,
        "family": pw.family,
        "circuit_id": pw.circuit_id,
        "actuation": pw.actuation,
        "model": model_name,
        "seed": int(seed),
        "n_samples": int(n_samples),
        "onset_bin": eff_onset,
        "windows": {wname: [lo, hi] for wname, (lo, hi) in windows.items()},
        "short_horizon_bins": int(short_horizon),
        "long_horizon_bins": int(long_horizon),
        "short_horizon_duration": float(short_horizon * pw.bin_size),
        "long_horizon_duration": float(long_horizon * pw.bin_size),
        "n_origins": len(origins),
        "n_origins_stim_short": len(nll_short_stim),
        "n_origins_quiet_short": len(nll_short_quiet),
        "log_unavailable_reason": log_unavail,
        "origins": [int(pw.i_dev + o) for o in origins],
        "origin_has_stim_short": origin_has_stim_short,
        "log_nll_short_per_origin": nll_short,
        "log_nll_long_per_origin": nll_long,
        "log_nll_short": float(np.mean(nll_short)) if nll_short else None,
        "log_nll_long": float(np.mean(nll_long)) if nll_long else None,
        "log_nll_short_stim": float(np.mean(nll_short_stim))
        if nll_short_stim
        else None,
        "log_nll_short_quiet": (
            float(np.mean(nll_short_quiet)) if nll_short_quiet else None
        ),
        "log_observed_mae_short": (
            float(np.mean(obs_mae_lead[:short_horizon]))
            if obs_mae_lead is not None
            else None
        ),
        "log_observed_mae_long": (
            float(np.mean(obs_mae_lead)) if obs_mae_lead is not None else None
        ),
        "log_free_mae_short": (
            float(np.mean(free_mae_lead[:short_horizon]))
            if free_mae_lead is not None
            else None
        ),
        "log_free_mae_long": (
            float(np.mean(free_mae_lead)) if free_mae_lead is not None else None
        ),
        "log_observed_mae_by_lead": (
            obs_mae_lead.tolist() if obs_mae_lead is not None else None
        ),
        "log_free_mae_by_lead": (
            free_mae_lead.tolist() if free_mae_lead is not None else None
        ),
        "branch_contrasts": {wname: _contrast_summary(wname) for wname in windows},
        "rollout_pop_bins": pop_bins_by_ckpt,
        "branches": branch_report,
    }


def _check_a_c_trajectory_parity(
    a_pop_bins: dict[str, dict[str, list[list[float]]]],
    c_pop_bins: dict[str, dict[str, list[list[float]]]],
    *,
    long_horizon: int,
    atol: float = 1e-5,
) -> float:
    """Verify A and C free trajectories match per checkpoint, command, bin, and draw."""
    max_diff = 0.0
    for t_key, b_map in c_pop_bins.items():
        if t_key not in a_pop_bins:
            raise ValueError(f"A/C parity mismatch: checkpoint {t_key!r} absent in A")
        for bname, c_arr in b_map.items():
            if bname not in a_pop_bins[t_key]:
                raise ValueError(
                    f"A/C parity mismatch: branch {bname!r} absent in A at {t_key!r}"
                )
            a_np = np.asarray(a_pop_bins[t_key][bname], dtype=np.float64)[
                :, :long_horizon
            ]
            c_np = np.asarray(c_arr, dtype=np.float64)[:, :long_horizon]
            if a_np.shape != c_np.shape:
                raise ValueError(
                    f"A/C shape mismatch for ({t_key!r}, {bname!r}): {a_np.shape} != {c_np.shape}"
                )
            both_finite = np.isfinite(a_np) & np.isfinite(c_np)
            if not np.all(both_finite):
                if not np.array_equal(np.isfinite(a_np), np.isfinite(c_np)):
                    raise ValueError(
                        f"A/C non-finite mask mismatch for ({t_key!r}, {bname!r})"
                    )
                continue
            d = float(np.max(np.abs(a_np - c_np)))
            max_diff = max(max_diff, d)
            if d > atol:
                raise ValueError(
                    f"A/C trajectory divergence ({d:.3e} > {atol:.1e}) for ({t_key!r}, {bname!r})"
                )
    return max_diff


def run_score_stage(
    world: World | str | Path,
    *,
    fit_dir: Path | str,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    include_analysis_c: bool = False,
    c_budget: int = 200,
    short_horizon: int = 10,
    long_horizon: int = 25,
    onset_bin: int | None = None,
    prepared: PreparedWorld | None = None,
) -> dict[str, Any]:
    """Stage 3: reload verified Stage 2 checkpoints and run frozen scoring (+ C)."""
    fdir = Path(fit_dir)
    verify_stage(fdir, "fit")
    fit_rep = json.loads((fdir / "fit_report.json").read_text(encoding="utf-8"))
    model_name = str(fit_rep["model"])
    encoding: EncodingName = fit_rep["encoding"]
    seed = int(fit_rep["seed"])

    pw = (
        prepared
        if prepared is not None
        else prepare_world_data(world, encoding=encoding)
    )
    if pw.world_id != fit_rep["world"]:
        raise ValueError(
            f"World mismatch: prepared {pw.world_id!r} vs fit report {fit_rep['world']!r}"
        )
    if pw.data_digest != fit_rep.get("data_digest"):
        raise ValueError(
            f"Data digest mismatch between prepared world and fit_report in {fdir}"
        )

    target_dir = Path(out_dir) if out_dir is not None else fdir
    _assert_safe_output_dir(target_dir, pw.world_path)
    target_dir.mkdir(parents=True, exist_ok=True)

    init_key, _, _ = derive_keys(seed, model_name)
    template = surrogates.make(
        model_name,
        pw.n_channels,
        pw.n_actions,
        context=pw.context,
        train_obs=pw.obs[: pw.i_train],
        key=init_key,
    )
    arch = fit_rep["architecture"]

    score_id = _stage_identity(
        {
            "stage": "score",
            "fit_id": fit_rep["fit_id"],
            "n_samples": int(n_samples),
            "scoring_version": SCORING_VERSION,
        }
    )

    score_marker = target_dir / STAGE_MARKERS["score"]
    score_rep: dict[str, Any]
    if score_marker.is_file():
        existing = verify_stage(target_dir, "score")
        if existing.get("score_id") != score_id:
            raise ValueError(
                f"Cached score in {target_dir} conflicts with request "
                f"(cached score_id={existing.get('score_id')!r}, requested={score_id!r}, "
                f"cached n_samples={existing.get('n_samples')!r}, requested={n_samples!r})"
            )
        score_rep = json.loads(
            (target_dir / "score_report.json").read_text(encoding="utf-8")
        )
    else:
        t0 = time.perf_counter()
        step_scores: dict[str, dict[str, Any]] = {}
        for step_id in sorted(int(s) for s in fit_rep["saved_steps"]):
            ckpt_path = fdir / "checkpoints" / f"step_{step_id}"
            mod, meta = load_model(ckpt_path, like=template, architecture=arch)
            if (
                meta.get("fit_id") != fit_rep["fit_id"]
                or int(meta.get("step", -1)) != step_id
            ):
                raise ValueError(
                    f"Checkpoint metadata mismatch in {ckpt_path}: {meta!r}"
                )
            step_scores[str(step_id)] = _evaluate_frozen_model(
                mod,
                pw,
                model_name=model_name,
                seed=seed,
                n_samples=n_samples,
            )
        score_s = time.perf_counter() - t0
        score_rep = {
            "schema": SCHEMA_VERSION,
            "stage": "score",
            "score_id": score_id,
            "fit_id": fit_rep["fit_id"],
            "world": pw.world_id,
            "family": pw.family,
            "loc": pw.loc,
            "circuit_id": pw.circuit_id,
            "actuation": pw.actuation,
            "model": model_name,
            "encoding": encoding,
            "seed": seed,
            "n_samples": int(n_samples),
            "scoring_version": SCORING_VERSION,
            "fit_dir": str(fdir.resolve()),
            "release_manifest_sha256": fit_rep.get("release_manifest_sha256"),
            "score_s": round(score_s, 3),
            "budget_map": fit_rep["budget_map"],
            "step_scores": step_scores,
        }
        sc_sha = _write_strict_json(target_dir / "score_report.json", score_rep)
        _write_strict_json(
            score_marker,
            {
                "schema": SCHEMA_VERSION,
                "stage": "score",
                "score_id": score_id,
                "fit_id": fit_rep["fit_id"],
                "fit_dir": str(fdir.resolve()),
                "n_samples": int(n_samples),
                "files": {"score_report.json": sc_sha},
            },
        )

    if include_analysis_c:
        if encoding != "coordinates" or model_name not in ANALYSIS_C_MODELS:
            raise ValueError(
                f"Analysis C requires coordinates + {ANALYSIS_C_MODELS!r}; "
                f"got ({encoding!r}, {model_name!r})"
            )
        eff_onset = pw.nominal_onset_bin if onset_bin is None else int(onset_bin)
        c_id = _stage_identity(
            {
                "stage": "analysis_c",
                "score_id": score_id,
                "c_budget": int(c_budget),
                "short_horizon": int(short_horizon),
                "long_horizon": int(long_horizon),
                "onset_bin": eff_onset,
                "n_samples": int(n_samples),
            }
        )
        c_marker = target_dir / STAGE_MARKERS["analysis_c"]
        if c_marker.is_file():
            existing_c = verify_stage(target_dir, "analysis_c")
            if existing_c.get("analysis_c_id") != c_id:
                raise ValueError(
                    f"Cached Analysis C in {target_dir} conflicts with request "
                    f"({existing_c.get('analysis_c_id')!r} != {c_id!r})"
                )
            score_rep["analysis_c"] = json.loads(
                (target_dir / "analysis_c.json").read_text(encoding="utf-8")
            )
        else:
            b_entry = fit_rep["budget_map"].get(str(c_budget))
            if not b_entry or not b_entry.get("selection_valid"):
                raise ValueError(
                    f"Fit in {fdir} has no valid selected checkpoint at budget {c_budget}"
                )
            sel_step = int(b_entry["selected_step"])
            mod, _ = load_model(
                fdir / "checkpoints" / f"step_{sel_step}",
                like=template,
                architecture=arch,
            )
            t_c0 = time.perf_counter()
            c_rep = evaluate_horizon_and_feedback(
                pw,
                mod,
                model_name=model_name,
                seed=seed,
                n_samples=n_samples,
                short_horizon=short_horizon,
                long_horizon=long_horizon,
                onset_bin=eff_onset,
            )
            c_rep["analysis_c_id"] = c_id
            c_rep["score_id"] = score_id
            c_rep["fit_id"] = fit_rep["fit_id"]
            c_rep["elapsed_s"] = round(time.perf_counter() - t_c0, 3)
            c_rep["fit_dir"] = str(fdir.resolve())
            c_rep["selected_step"] = sel_step
            c_rep["budget"] = int(c_budget)

            a_score = score_rep["step_scores"][str(sel_step)]
            c_rep["a_c_max_draw_diff"] = _check_a_c_trajectory_parity(
                a_score["rollout_pop_bins"],
                c_rep["rollout_pop_bins"],
                long_horizon=long_horizon,
            )
            c_long_mae = c_rep["branch_contrasts"]["long"].get("mean_contrast_mae")
            a_mae = a_score.get("mean_contrast_mae")
            c_rep["a_c_contrast_mae_diff"] = (
                abs(float(c_long_mae) - float(a_mae))
                if (c_long_mae is not None and a_mae is not None)
                else None
            )
            # Drop duplicate rollout_pop_bins from analysis_c.json (already in score_report.json)
            c_rep.pop("rollout_pop_bins", None)
            c_sha = _write_strict_json(target_dir / "analysis_c.json", c_rep)
            _write_strict_json(
                c_marker,
                {
                    "schema": SCHEMA_VERSION,
                    "stage": "analysis_c",
                    "analysis_c_id": c_id,
                    "score_id": score_id,
                    "fit_id": fit_rep["fit_id"],
                    "selected_step": sel_step,
                    "files": {"analysis_c.json": c_sha},
                },
            )
            score_rep["analysis_c"] = c_rep

    return score_rep


# ---------------------------------------------------------------------------
# Stage 4 · Aggregation: paired rows, circuit bootstrap, D4/D5 exports
# ---------------------------------------------------------------------------


def _circuit_paired_summary_multiseed(
    rows: list[tuple[str, str, int, float, float]],
    *,
    n_boot: int = 10_000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Pair ``(world, circuit, seed, base, var)`` within world & seed, then cluster-bootstrap.

    Averages over common seeds within each world before world-level aggregation
    so three seeds of one world count as one world and three seed rows.
    """
    if not rows:
        return {
            "n_worlds": 0,
            "n_seed_rows": 0,
            "n_circuits": 0,
            "mean_delta": None,
            "median_delta": None,
            "ci95": [None, None],
        }
    by_world: dict[str, list[tuple[str, float, float]]] = {}
    for w, cid, _s, b, v in rows:
        by_world.setdefault(w, []).append((cid, float(b), float(v)))

    by_circuit: dict[str, list[tuple[float, float, float]]] = {}
    world_bases, world_vars, world_deltas = [], [], []
    for _w, items in sorted(by_world.items()):
        cid = items[0][0]
        wb = float(np.mean([x[1] for x in items]))
        wv = float(np.mean([x[2] for x in items]))
        wd = wv - wb
        world_bases.append(wb)
        world_vars.append(wv)
        world_deltas.append(wd)
        by_circuit.setdefault(cid, []).append((wb, wv, wd))

    def _stat(sample: list[tuple[float, float, float]]) -> dict[str, float]:
        bs = np.array([x[0] for x in sample], dtype=np.float64)
        vs = np.array([x[1] for x in sample], dtype=np.float64)
        ds = np.array([x[2] for x in sample], dtype=np.float64)
        return {
            "mean_delta": float(np.mean(ds)),
            "median_delta": float(np.median(ds)),
            "diff_of_medians": float(np.median(vs) - np.median(bs)),
        }

    boot = ClusterBootstrapResult.run(
        by_circuit, _stat, n_boot=n_boot, ci=0.95, seed=seed
    )
    lo_m, hi_m = boot.ci["mean_delta"]
    lo_med, hi_med = boot.ci["median_delta"]
    lo_dm, hi_dm = boot.ci["diff_of_medians"]
    return {
        "n_worlds": len(by_world),
        "n_seed_rows": len(rows),
        "n_circuits": boot.n_clusters,
        "mean_baseline": float(np.mean(world_bases)),
        "mean_variant": float(np.mean(world_vars)),
        "mean_delta": float(boot.point["mean_delta"]),
        "ci95": [float(lo_m), float(hi_m)],
        "median_within_world_delta": float(boot.point["median_delta"]),
        "median_within_world_ci95": [float(lo_med), float(hi_med)],
        "diff_of_medians": float(boot.point["diff_of_medians"]),
        "diff_of_medians_ci95": [float(lo_dm), float(hi_dm)],
    }


def _evaluate_selection_arm(
    candidates: dict[str, dict[str, Any]],
    expected_models: Sequence[str],
) -> tuple[SelectionOutcome | None, str | None]:
    """Evaluate one world+seed selection arm using ``SelectionOutcome``."""
    missing = [m for m in expected_models if m not in candidates]
    if missing:
        return None, f"missing_candidates:{missing}"
    invalid_val = [
        m
        for m in expected_models
        if candidates[m].get("val_nll") is None
        or not np.isfinite(candidates[m]["val_nll"])
    ]
    if invalid_val:
        return None, f"nonfinite_val_nll:{invalid_val}"
    subset = {m: candidates[m] for m in expected_models}
    outcome = SelectionOutcome.from_candidates(
        subset,
        select_key="val_nll",
        eval_key="ood_mae",
        valid_fn=lambda row: bool(row.get("eligible")),
        atol=0.0,
    )
    return outcome, None


def run_aggregate_stage(
    runs_dir: Path | str,
    *,
    out_dir: Path | str,
    n_boot: int = 10_000,
    seed: int = 2027,
    expected_worlds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stage 4: verify Stage 2/3 outputs, aggregate A/B/C, emit D4 CSV & D5 JSON."""
    rdir = Path(runs_dir)
    out_path = Path(out_dir)
    _assert_safe_output_dir(out_path)

    records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    analysis_c_records: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str, str]] = set()
    seen_c_keys: set[tuple[int, str, str]] = set()

    for score_marker in sorted(rdir.rglob(STAGE_MARKERS["score"])):
        jdir = score_marker.parent
        sc_meta = verify_stage(jdir, "score")
        fit_dir = Path(sc_meta.get("fit_dir", jdir))
        verify_stage(fit_dir, "fit")
        fit_rep = json.loads((fit_dir / "fit_report.json").read_text(encoding="utf-8"))
        score_rep = json.loads((jdir / "score_report.json").read_text(encoding="utf-8"))
        if score_rep.get("fit_id") != fit_rep.get("fit_id"):
            raise ValueError(f"Mismatched parent fit_id for score in {jdir}")
        k = (
            int(fit_rep["seed"]),
            str(fit_rep["encoding"]),
            str(fit_rep["world"]),
            str(fit_rep["model"]),
        )
        if k in seen_keys:
            raise ValueError(f"Duplicate job key {k!r} found under {rdir}")
        seen_keys.add(k)
        records.append((fit_rep, score_rep))

        if (jdir / STAGE_MARKERS["analysis_c"]).is_file():
            verify_stage(jdir, "analysis_c")
            c_rep = json.loads((jdir / "analysis_c.json").read_text(encoding="utf-8"))
            if c_rep.get("score_id") != score_rep.get("score_id"):
                raise ValueError(f"Mismatched parent score_id for Analysis C in {jdir}")
            ck = (int(c_rep["seed"]), str(c_rep["world"]), str(c_rep["model"]))
            if ck in seen_c_keys:
                raise ValueError(f"Duplicate Analysis C key {ck!r} found under {rdir}")
            seen_c_keys.add(ck)
            analysis_c_records.append(c_rep)

    if not records:
        raise ValueError(
            f"No verified Stage 2/3 records found under {rdir}; refusing empty aggregate"
        )

    out_path.mkdir(parents=True, exist_ok=True)
    by_key: dict[tuple[int, str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {
        (
            int(f["seed"]),
            str(f["encoding"]),
            str(f["world"]),
            str(f["model"]),
        ): (f, s)
        for f, s in records
    }

    seeds = sorted({k[0] for k in by_key})
    worlds_a = sorted({k[2] for k in by_key if k[1] == "coordinates"})
    if expected_worlds is not None:
        missing_worlds = sorted(set(expected_worlds) - set(worlds_a))
    else:
        missing_worlds = []

    # --- Analysis A: Training budget ---
    d4_rows: list[dict[str, Any]] = []
    a_nll_rows: dict[str, list[tuple[str, str, int, float, float]]] = {
        m: [] for m in ANALYSIS_A_MODELS
    }
    a_ood_rows: dict[str, list[tuple[str, str, int, float, float]]] = {
        m: [] for m in ANALYSIS_A_MODELS
    }
    a_regret_rows: list[tuple[str, str, int, float, float]] = []
    analysis_a_by_seed: dict[str, Any] = {}

    for s in seeds:
        last_step_min_200 = 0
        last_step_min_1600 = 0
        fit_changed_count = 0
        n_fits = 0
        winner_changed = 0
        outcomes_200: list[SelectionOutcome] = []
        outcomes_1600: list[SelectionOutcome] = []
        incomplete_200: dict[str, str] = {}
        incomplete_1600: dict[str, str] = {}
        s_regret_rows: list[tuple[str, str, int, float, float]] = []

        for w in worlds_a:
            cands_200: dict[str, dict[str, Any]] = {}
            cands_1600: dict[str, dict[str, Any]] = {}
            circuit_id = None
            for m in ANALYSIS_A_MODELS:
                rec = by_key.get((s, "coordinates", w, m))
                if rec is None:
                    continue
                fit_rep, score_rep = rec
                circuit_id = fit_rep["circuit_id"]
                bm = fit_rep["budget_map"]
                if "200" not in bm or "1600" not in bm:
                    continue
                n_fits += 1
                sel200 = bm["200"].get("selected_step")
                sel1600 = bm["1600"].get("selected_step")
                if sel200 == 200:
                    last_step_min_200 += 1
                if sel1600 == 1600:
                    last_step_min_1600 += 1
                if sel200 != sel1600:
                    fit_changed_count += 1

                ep200 = score_rep["step_scores"]["200"]
                for b_str, b_info in sorted(bm.items(), key=lambda kv: int(kv[0])):
                    for kind, step_val in (
                        ("endpoint", b_info["endpoint_step"]),
                        ("selected", b_info.get("selected_step")),
                    ):
                        if step_val is None:
                            continue
                        sc = score_rep["step_scores"][str(step_val)]
                        d4_rows.append(
                            {
                                "seed": s,
                                "world": w,
                                "circuit_id": circuit_id,
                                "model": m,
                                "budget": int(b_str),
                                "kind": kind,
                                "step": int(step_val),
                                "train_nll": sc.get("train_nll"),
                                "val_nll": sc.get("val_nll"),
                                "test_nll": sc.get("test_nll"),
                                "ood_mae": sc.get("ood_mae"),
                                "delta_test_nll_vs_ep200": (
                                    sc["test_nll"] - ep200["test_nll"]
                                    if (
                                        sc.get("test_nll") is not None
                                        and ep200.get("test_nll") is not None
                                    )
                                    else None
                                ),
                                "delta_ood_mae_vs_ep200": (
                                    sc["ood_mae"] - ep200["ood_mae"]
                                    if (
                                        sc.get("ood_mae") is not None
                                        and ep200.get("ood_mae") is not None
                                    )
                                    else None
                                ),
                                "eligible": sc.get("eligible"),
                            }
                        )

                if sel200 is not None and sel1600 is not None:
                    sc200 = score_rep["step_scores"][str(sel200)]
                    sc1600 = score_rep["step_scores"][str(sel1600)]
                    cands_200[m] = sc200
                    cands_1600[m] = sc1600
                    if (
                        sc200.get("test_nll") is not None
                        and sc1600.get("test_nll") is not None
                    ):
                        a_nll_rows[m].append(
                            (
                                w,
                                circuit_id,
                                s,
                                float(sc200["test_nll"]),
                                float(sc1600["test_nll"]),
                            )
                        )
                    if sc200.get("eligible") and sc1600.get("eligible"):
                        a_ood_rows[m].append(
                            (
                                w,
                                circuit_id,
                                s,
                                float(sc200["ood_mae"]),
                                float(sc1600["ood_mae"]),
                            )
                        )

            o200, r200 = _evaluate_selection_arm(cands_200, ANALYSIS_A_MODELS)
            o1600, r1600 = _evaluate_selection_arm(cands_1600, ANALYSIS_A_MODELS)
            if o200 is not None:
                outcomes_200.append(o200)
            elif r200 is not None:
                incomplete_200[w] = r200
            if o1600 is not None:
                outcomes_1600.append(o1600)
            elif r1600 is not None:
                incomplete_1600[w] = r1600
            if o200 is not None and o1600 is not None and circuit_id is not None:
                if o200.selected != o1600.selected:
                    winner_changed += 1
                if o200.regret is not None and o1600.regret is not None:
                    pair = (w, circuit_id, s, float(o200.regret), float(o1600.regret))
                    s_regret_rows.append(pair)
                    a_regret_rows.append(pair)

        analysis_a_by_seed[str(s)] = {
            "n_fits": n_fits,
            "n_planned_worlds": len(worlds_a),
            "last_step_min_at_200": last_step_min_200,
            "last_step_min_at_1600": last_step_min_1600,
            "selected_fit_changed_200_to_1600": fit_changed_count,
            "selected_model_changed_worlds": winner_changed,
            "selection_200": (
                dataclasses.asdict(SelectionSummary.from_outcomes(outcomes_200))
                if outcomes_200
                else None
            ),
            "selection_1600": (
                dataclasses.asdict(SelectionSummary.from_outcomes(outcomes_1600))
                if outcomes_1600
                else None
            ),
            "incomplete_200": incomplete_200,
            "incomplete_1600": incomplete_1600,
            "six_model_regret_1600_vs_200": _circuit_paired_summary_multiseed(
                s_regret_rows, n_boot=n_boot, seed=seed
            ),
        }

    analysis_a = {
        "combined": {
            "six_model_regret_1600_vs_200": _circuit_paired_summary_multiseed(
                a_regret_rows, n_boot=n_boot, seed=seed
            ),
            "per_model_test_nll_1600_vs_200": {
                m: _circuit_paired_summary_multiseed(
                    pts, n_boot=n_boot, seed=seed + i + 1
                )
                for i, (m, pts) in enumerate(a_nll_rows.items())
            },
            "per_model_ood_mae_1600_vs_200": {
                m: _circuit_paired_summary_multiseed(
                    pts, n_boot=n_boot, seed=seed + i + 11
                )
                for i, (m, pts) in enumerate(a_ood_rows.items())
            },
        },
        "by_seed": analysis_a_by_seed,
    }

    # --- Analysis B: Input representation ---
    analysis_b: dict[str, Any] = {}
    for alt_enc in ("site_channels", "spatial_map"):
        model_deltas: dict[str, Any] = {}
        regret_rows_b: list[tuple[str, str, int, float, float]] = []
        outcomes_base_all: list[SelectionOutcome] = []
        outcomes_alt_all: list[SelectionOutcome] = []
        for m in ANALYSIS_B_MODELS:
            nll_r, ood_r, fam_r, site_r, dose_r = [], [], [], [], []
            for s in seeds:
                for w in worlds_a:
                    base_rec = by_key.get((s, "coordinates", w, m))
                    alt_rec = by_key.get((s, alt_enc, w, m))
                    if base_rec is None or alt_rec is None:
                        continue
                    bf, bs = base_rec
                    af, as_ = alt_rec
                    b_sel = bf["budget_map"].get("200", {}).get("selected_step")
                    a_sel = af["budget_map"].get("200", {}).get("selected_step")
                    if b_sel is None or a_sel is None:
                        continue
                    bsc = bs["step_scores"][str(b_sel)]
                    asc = as_["step_scores"][str(a_sel)]
                    cid = bf["circuit_id"]
                    if (
                        bsc.get("test_nll") is not None
                        and asc.get("test_nll") is not None
                    ):
                        nll_r.append(
                            (w, cid, s, float(bsc["test_nll"]), float(asc["test_nll"]))
                        )
                    if bsc.get("eligible") and asc.get("eligible"):
                        ood_r.append(
                            (w, cid, s, float(bsc["ood_mae"]), float(asc["ood_mae"]))
                        )
                        fam_r.append(
                            (
                                w,
                                cid,
                                s,
                                float(bsc["role_errors"]["matched"]),
                                float(asc["role_errors"]["matched"]),
                            )
                        )
                        site_r.append(
                            (
                                w,
                                cid,
                                s,
                                float(bsc["role_errors"]["ood_site"]),
                                float(asc["role_errors"]["ood_site"]),
                            )
                        )
                        dose_r.append(
                            (
                                w,
                                cid,
                                s,
                                float(bsc["role_errors"]["ood_dose"]),
                                float(asc["role_errors"]["ood_dose"]),
                            )
                        )
            model_deltas[m] = {
                "test_nll": _circuit_paired_summary_multiseed(
                    nll_r, n_boot=n_boot, seed=seed
                ),
                "ood_mae": _circuit_paired_summary_multiseed(
                    ood_r, n_boot=n_boot, seed=seed + 1
                ),
                "familiar_mae": _circuit_paired_summary_multiseed(
                    fam_r, n_boot=n_boot, seed=seed + 2
                ),
                "site_mae": _circuit_paired_summary_multiseed(
                    site_r, n_boot=n_boot, seed=seed + 3
                ),
                "dose_mae": _circuit_paired_summary_multiseed(
                    dose_r, n_boot=n_boot, seed=seed + 4
                ),
            }

        for s in seeds:
            for w in worlds_a:
                base_cands, alt_cands = {}, {}
                cid = None
                for m in ANALYSIS_B_MODELS:
                    br = by_key.get((s, "coordinates", w, m))
                    ar = by_key.get((s, alt_enc, w, m))
                    if br is None or ar is None:
                        continue
                    cid = br[0]["circuit_id"]
                    b_sel = br[0]["budget_map"].get("200", {}).get("selected_step")
                    a_sel = ar[0]["budget_map"].get("200", {}).get("selected_step")
                    if b_sel is not None and a_sel is not None:
                        base_cands[m] = br[1]["step_scores"][str(b_sel)]
                        alt_cands[m] = ar[1]["step_scores"][str(a_sel)]
                ob, _ = _evaluate_selection_arm(base_cands, ANALYSIS_B_MODELS)
                oa, _ = _evaluate_selection_arm(alt_cands, ANALYSIS_B_MODELS)
                if ob is not None:
                    outcomes_base_all.append(ob)
                if oa is not None:
                    outcomes_alt_all.append(oa)
                if (
                    ob is not None
                    and oa is not None
                    and cid is not None
                    and ob.regret is not None
                    and oa.regret is not None
                ):
                    regret_rows_b.append(
                        (w, cid, s, float(ob.regret), float(oa.regret))
                    )

        analysis_b[alt_enc] = {
            "per_model": model_deltas,
            "selection_coordinates": (
                dataclasses.asdict(SelectionSummary.from_outcomes(outcomes_base_all))
                if outcomes_base_all
                else None
            ),
            "selection_variant": (
                dataclasses.asdict(SelectionSummary.from_outcomes(outcomes_alt_all))
                if outcomes_alt_all
                else None
            ),
            "three_model_regret_vs_coordinates": _circuit_paired_summary_multiseed(
                regret_rows_b, n_boot=n_boot, seed=seed + 5
            ),
        }

    # --- Analysis C: Horizon, feedback, and input shift ---
    analysis_c_summary: dict[str, Any] = {}
    for m in ANALYSIS_C_MODELS:
        m_recs = [r for r in analysis_c_records if r["model"] == m]
        horizon_rows = [
            (
                r["world"],
                r["circuit_id"],
                int(r["seed"]),
                float(r["log_nll_short"]),
                float(r["log_nll_long"]),
            )
            for r in m_recs
            if r.get("log_nll_short") is not None and r.get("log_nll_long") is not None
        ]
        log_fb_short = [
            (
                r["world"],
                r["circuit_id"],
                int(r["seed"]),
                float(r["log_observed_mae_short"]),
                float(r["log_free_mae_short"]),
            )
            for r in m_recs
            if r.get("log_observed_mae_short") is not None
            and r.get("log_free_mae_short") is not None
        ]
        log_fb_long = [
            (
                r["world"],
                r["circuit_id"],
                int(r["seed"]),
                float(r["log_observed_mae_long"]),
                float(r["log_free_mae_long"]),
            )
            for r in m_recs
            if r.get("log_observed_mae_long") is not None
            and r.get("log_free_mae_long") is not None
        ]
        max_ac_diff = max(
            (
                float(r["a_c_contrast_mae_diff"])
                for r in m_recs
                if r.get("a_c_contrast_mae_diff") is not None
            ),
            default=None,
        )
        max_draw_diff = max(
            (
                float(r["a_c_max_draw_diff"])
                for r in m_recs
                if r.get("a_c_max_draw_diff") is not None
            ),
            default=None,
        )
        ca1_recs = [r for r in m_recs if str(r.get("family", "")).startswith("CA1")]
        analysis_c_summary[m] = {
            "n_worlds": len({r["world"] for r in m_recs}),
            "n_seed_rows": len(m_recs),
            "n_ca1_worlds": len({r["world"] for r in ca1_recs}),
            "max_a_c_contrast_mae_diff": max_ac_diff,
            "max_a_c_draw_diff": max_draw_diff,
            "log_nll_long_vs_short": _circuit_paired_summary_multiseed(
                horizon_rows, n_boot=n_boot, seed=seed
            ),
            "log_feedback_gap_short": _circuit_paired_summary_multiseed(
                log_fb_short, n_boot=n_boot, seed=seed + 1
            ),
            "log_feedback_gap_long": _circuit_paired_summary_multiseed(
                log_fb_long, n_boot=n_boot, seed=seed + 2
            ),
        }

    agg_id = _stage_identity(
        {
            "stage": "aggregate",
            "n_fit_score_records": len(records),
            "n_analysis_c_records": len(analysis_c_records),
            "seeds": seeds,
            "worlds": worlds_a,
            "n_boot": int(n_boot),
            "bootstrap_seed": int(seed),
        }
    )
    summary = {
        "schema": SCHEMA_VERSION,
        "stage": "aggregate",
        "aggregate_id": agg_id,
        "scoring_version": SCORING_VERSION,
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "n_fit_score_records": len(records),
        "n_analysis_c_records": len(analysis_c_records),
        "seeds": seeds,
        "worlds": worlds_a,
        "missing_expected_worlds": missing_worlds,
        "analysis_a": analysis_a,
        "analysis_b": analysis_b,
        "analysis_c": analysis_c_summary,
    }

    d4_path = out_path / "figure_d4_curves.csv"
    d4_fields = [
        "seed",
        "world",
        "circuit_id",
        "model",
        "budget",
        "kind",
        "step",
        "train_nll",
        "val_nll",
        "test_nll",
        "ood_mae",
        "delta_test_nll_vs_ep200",
        "delta_ood_mae_vs_ep200",
        "eligible",
    ]
    tmp_csv = d4_path.with_name(f".{d4_path.name}.tmp.{os.getpid()}")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=d4_fields)
        writer.writeheader()
        for row in d4_rows:
            writer.writerow(_sanitize_json(row))
    os.replace(tmp_csv, d4_path)

    table_d5 = {
        "block_1_input_representation": analysis_b,
        "block_2_horizon_and_feedback": analysis_c_summary,
    }
    sum_sha = _write_strict_json(out_path / "summary.json", summary)
    d5_sha = _write_strict_json(out_path / "table_d5_blocks.json", table_d5)
    d4_sha = _sha256_file(d4_path)

    _write_strict_json(
        out_path / STAGE_MARKERS["aggregate"],
        {
            "schema": SCHEMA_VERSION,
            "stage": "aggregate",
            "aggregate_id": agg_id,
            "n_fit_score_records": len(records),
            "n_analysis_c_records": len(analysis_c_records),
            "files": {
                "summary.json": sum_sha,
                "table_d5_blocks.json": d5_sha,
                "figure_d4_curves.csv": d4_sha,
            },
        },
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Stage 1: validate recordings & encoding")
    p_prep.add_argument("--world", type=Path, required=True)
    p_prep.add_argument(
        "--encoding", type=str, default="coordinates", choices=list(ENCODINGS)
    )
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--manifest", type=Path, default=None)

    p_fit = sub.add_parser("fit", help="Stage 2: train trajectory & save checkpoints")
    p_fit.add_argument("--world", type=Path, required=True)
    p_fit.add_argument("--model", type=str, required=True)
    p_fit.add_argument(
        "--encoding", type=str, default="coordinates", choices=list(ENCODINGS)
    )
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--budgets", type=int, nargs="+", default=None)
    p_fit.add_argument("--eval-every", type=int, default=25)
    p_fit.add_argument("--out", type=Path, required=True)
    p_fit.add_argument("--manifest", type=Path, default=None)
    p_fit.add_argument("--allow-custom", action="store_true")

    p_score = sub.add_parser("score", help="Stage 3: score saved checkpoints (+ C)")
    p_score.add_argument("--world", type=Path, required=True)
    p_score.add_argument("--fit-dir", type=Path, required=True)
    p_score.add_argument("--out", type=Path, default=None)
    p_score.add_argument("--n-samples", type=int, default=32)
    p_score.add_argument("--analysis-c", action="store_true")
    p_score.add_argument("--c-budget", type=int, default=200)
    p_score.add_argument("--short-horizon", type=int, default=10)
    p_score.add_argument("--long-horizon", type=int, default=25)
    p_score.add_argument("--onset-bin", type=int, default=None)

    p_agg = sub.add_parser(
        "aggregate", help="Stage 4: paired comparisons, bootstrap, D4/D5 exports"
    )
    p_agg.add_argument("--runs-dir", type=Path, required=True)
    p_agg.add_argument("--out", type=Path, required=True)
    p_agg.add_argument("--n-boot", type=int, default=10_000)
    p_agg.add_argument("--seed", type=int, default=2027)

    p_ver = sub.add_parser("verify", help="Verify a stage completion marker")
    p_ver.add_argument("stage_dir", type=Path)
    p_ver.add_argument("--stage", type=str, choices=list(STAGE_MARKERS), required=True)

    p_plan = sub.add_parser("plan", help="Emit canonical job matrix from manifest")
    p_plan.add_argument("--manifest", type=Path, required=True)
    p_plan.add_argument("--seeds", type=int, nargs="+", default=[0])

    args = parser.parse_args()

    if args.command == "prepare":
        rep = run_prepare_stage(
            args.world,
            encoding=args.encoding,
            out_dir=args.out,
            release_manifest=args.manifest,
        )
        print(
            json.dumps(
                {
                    "world": rep["world"],
                    "encoding": rep["encoding"],
                    "n_simulator_outcomes": rep["n_simulator_outcomes"],
                    "flags": rep["command_audit"]["flags"],
                },
                indent=2,
            )
        )
    elif args.command == "fit":
        rep = run_fit_stage(
            args.world,
            model_name=args.model,
            encoding=args.encoding,
            seed=args.seed,
            budgets=args.budgets,
            eval_every=args.eval_every,
            out_dir=args.out,
            release_manifest=args.manifest,
            allow_custom=args.allow_custom,
        )
        print(
            json.dumps(
                {
                    "world": rep["world"],
                    "model": rep["model"],
                    "encoding": rep["encoding"],
                    "seed": rep["seed"],
                    "fit_s": rep["fit_s"],
                    "param_count_trainable": rep["param_count_trainable"],
                    "learning_rate_effective": rep["learning_rate_effective"],
                    "budget_map": rep["budget_map"],
                },
                indent=2,
            )
        )
    elif args.command == "score":
        rep = run_score_stage(
            args.world,
            fit_dir=args.fit_dir,
            out_dir=args.out,
            n_samples=args.n_samples,
            include_analysis_c=args.analysis_c,
            c_budget=args.c_budget,
            short_horizon=args.short_horizon,
            long_horizon=args.long_horizon,
            onset_bin=args.onset_bin,
        )
        print(
            json.dumps(
                {
                    "world": rep["world"],
                    "model": rep["model"],
                    "encoding": rep["encoding"],
                    "score_s": rep["score_s"],
                    "has_analysis_c": "analysis_c" in rep,
                },
                indent=2,
            )
        )
    elif args.command == "aggregate":
        rep = run_aggregate_stage(
            args.runs_dir, out_dir=args.out, n_boot=args.n_boot, seed=args.seed
        )
        print(
            json.dumps(
                {
                    "n_fit_score_records": rep["n_fit_score_records"],
                    "n_analysis_c_records": rep["n_analysis_c_records"],
                    "seeds": rep["seeds"],
                },
                indent=2,
            )
        )
    elif args.command == "verify":
        meta = verify_stage(args.stage_dir, args.stage)
        print(json.dumps(meta, indent=2))
    elif args.command == "plan":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        wids = [
            w.get("id", w.get("name")) if isinstance(w, dict) else str(w)
            for w in manifest["worlds"]
        ]
        print(json.dumps(plan_jobs(wids, seeds=args.seeds), indent=2))


if __name__ == "__main__":
    main()
