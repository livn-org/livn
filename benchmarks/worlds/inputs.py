from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from livn.data.transforms import BinnedInputs


def worlds_scale(
    inputs: BinnedInputs,
    *,
    expected_actuation: str | None = None,
) -> float:
    modes = {m for m in inputs.input_modes if m is not None}
    units = {u for u in inputs.units if u is not None}
    if expected_actuation is not None and modes:
        want = {
            "optical": "irradiance",
            "electrical": "extracellular",
            "somatic_current": "current",
        }.get(expected_actuation)
        if want is not None and modes != {want}:
            raise ValueError(
                f"Manifest actuation {expected_actuation!r} expects input_mode={want!r}, "
                f"but recording reports {sorted(modes)!r}"
            )
    if modes == {"irradiance"} and (not units or units == {"mW/mm2"}):
        return 15.0
    if modes == {"extracellular"} and (not units or units == {"uA"}):
        return 25.0
    if modes == {"current"} and (not units or units == {"nA"}):
        return 1.0
    if not modes:
        return 1.0
    raise ValueError(
        f"Cannot resolve Worlds scale for input_modes={sorted(modes)!r}, units={sorted(units)!r}"
    )


def align_branch_inputs(
    b_inputs: BinnedInputs,
    log_inputs: BinnedInputs,
    *,
    role: str,
    branch_name: str,
) -> BinnedInputs:
    b_raw = b_inputs.values
    if not np.all(np.isfinite(b_raw)):
        raise ValueError(f"Branch {branch_name!r} contains non-finite stimulus values")
    if abs(float(b_inputs.dt) - float(log_inputs.dt)) > 1e-6:
        raise ValueError(
            f"Branch {branch_name!r} bin size {b_inputs.dt} != log bin size {log_inputs.dt}"
        )

    n_sites = len(log_inputs.channel_ids)
    if b_raw.shape[1] == 0:
        if role != "quiet":
            raise ValueError(
                f"Active branch {branch_name!r} (role={role!r}) has 0 stimulus channels"
            )
        return BinnedInputs(
            values=np.zeros((b_raw.shape[0], n_sites), dtype=np.float32),
            channel_ids=log_inputs.channel_ids,
            units=log_inputs.units,
            input_modes=log_inputs.input_modes,
            site_xy=log_inputs.site_xy,
            dt=b_inputs.dt,
            t0=b_inputs.t0,
        )

    if role == "quiet" and float(np.max(np.abs(b_raw))) > 1e-6:
        raise ValueError(f"Quiet branch {branch_name!r} has non-zero stimulus activity")

    log_set = set(log_inputs.channel_ids)
    b_set = set(b_inputs.channel_ids)
    unknown = [cid for cid in b_inputs.channel_ids if cid not in log_set]
    if unknown:
        raise ValueError(
            f"Branch {branch_name!r} has unknown stimulus channel IDs {unknown!r}"
        )
    missing = [cid for cid in log_inputs.channel_ids if cid not in b_set]
    if missing:
        raise ValueError(
            f"Branch {branch_name!r} is missing stimulus channel IDs {missing!r}"
        )

    id_to_col = {cid: idx for idx, cid in enumerate(b_inputs.channel_ids)}
    perm = [id_to_col[cid] for cid in log_inputs.channel_ids]
    for dst_idx, src_idx in enumerate(perm):
        cid = log_inputs.channel_ids[dst_idx]
        if (
            b_inputs.input_modes[src_idx] != log_inputs.input_modes[dst_idx]
            or b_inputs.units[src_idx] != log_inputs.units[dst_idx]
        ):
            raise ValueError(
                f"Branch {branch_name!r} channel {cid!r} metadata mismatch: "
                f"({b_inputs.input_modes[src_idx]!r}, {b_inputs.units[src_idx]!r}) != "
                f"({log_inputs.input_modes[dst_idx]!r}, {log_inputs.units[dst_idx]!r})"
            )
        if b_inputs.site_xy is not None and log_inputs.site_xy is not None:
            if not np.allclose(
                b_inputs.site_xy[src_idx],
                log_inputs.site_xy[dst_idx],
                atol=1e-4,
                rtol=0.0,
            ):
                raise ValueError(
                    f"Site geometry mismatch for channel {cid!r} between log and branch {branch_name!r}"
                )
        elif (b_inputs.site_xy is None) != (log_inputs.site_xy is None):
            raise ValueError(
                f"Missing site_xy on branch {branch_name!r} or log for channel {cid!r}"
            )

    already_aligned = b_inputs.channel_ids == log_inputs.channel_ids
    out = b_raw if already_aligned else b_raw[:, perm]
    if role != "quiet" and float(np.max(np.abs(out))) <= 1e-6:
        raise ValueError(
            f"Active branch {branch_name!r} (role={role!r}) has no active drive after alignment"
        )
    return BinnedInputs(
        values=out,
        channel_ids=log_inputs.channel_ids,
        units=log_inputs.units,
        input_modes=log_inputs.input_modes,
        site_xy=log_inputs.site_xy,
        dt=b_inputs.dt,
        t0=b_inputs.t0,
    )


def record_branch_stream(
    bucket: dict[str, dict[str, Any]],
    *,
    branch_name: str,
    role: str,
    aligned_inputs: BinnedInputs,
    stream_id: int,
    t_snap: float,
    encode_fn: Callable[[BinnedInputs], np.ndarray],
) -> dict[str, Any]:
    b_raw = aligned_inputs.values
    if branch_name in bucket:
        entry = bucket[branch_name]
        if entry["role"] != role:
            raise ValueError(
                f"Role mismatch across streams for {branch_name!r} at t={t_snap:g}: "
                f"{entry['role']!r} vs {role!r}"
            )
        if entry["raw_actions"].shape != b_raw.shape or not np.allclose(
            entry["raw_actions"], b_raw, atol=1e-6, rtol=0.0
        ):
            raise ValueError(
                f"Command mismatch across streams for {branch_name!r} at t={t_snap:g}"
            )
        if stream_id in entry["streams"]:
            raise ValueError(
                f"Duplicate simulator stream_id={stream_id} at t={t_snap:g} for branch {branch_name!r}"
            )
        entry["streams"].add(stream_id)
        return entry

    entry = {
        "role": role,
        "raw_actions": b_raw,
        "actions": encode_fn(aligned_inputs),
        "streams": {stream_id},
    }
    bucket[branch_name] = entry
    return entry


__all__ = ["align_branch_inputs", "record_branch_stream", "worlds_scale"]
