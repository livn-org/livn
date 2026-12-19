from __future__ import annotations

import copy
import dataclasses
import json
import os
import resource
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import PrivateAttr

from livn.types import Capability, Decoding, Encoding, supports
from livn.utils import P
from systems.run import Run as SystemsRun

_IRRADIANCE = 15.0
_AMPLITUDE_UA = 25.0
_AMPLITUDE_NA = 0.5
_PERIOD = 500
_BRANCH_DURATION = 250.0
_BRANCH_ONSET = 50.0
_SEED = 42


def _probe_policy(
    duration: float,
    *,
    actuation: Literal["optical", "electrical", "somatic_current"],
    warmup: float,
    amplitude_uA: float = _AMPLITUDE_UA,
    amplitude: float = _AMPLITUDE_NA,
    period: int = _PERIOD,
    seed: int = _SEED,
):
    from livn.policy import Biphasic, Monophasic, Periodic, RandomPick, ScheduledPolicy

    if actuation == "electrical":
        dt = 0.2
        width = 2.0 * dt
        return ScheduledPolicy(
            n_channels=4,
            dt=dt,
            duration=duration,
            schedule=Periodic(
                start=warmup + 200.0,
                period=float(period),
                stop=duration - width,
            ),
            selector=RandomPick(
                channels=(0, 1, 2),
                widths=(width,),
                amplitudes=(0.6 * amplitude_uA, amplitude_uA),
                seed=seed,
            ),
            waveform=Biphasic(),
        )

    onset = 80.0 if actuation == "somatic_current" else 200.0
    amp = amplitude if actuation == "somatic_current" else 1.0
    return ScheduledPolicy(
        n_channels=4,
        dt=1.0,
        duration=duration,
        schedule=Periodic(
            start=warmup + onset,
            period=float(period),
            stop=duration - 25.0,
        ),
        selector=RandomPick(
            channels=(0, 1, 2),
            widths=(10.0, 25.0),
            amplitudes=(amp,),
            seed=seed,
        ),
        waveform=Monophasic(),
    )


def _probe_schedule(
    duration: float,
    *,
    actuation: Literal["optical", "electrical", "somatic_current"],
    warmup: float,
    amplitude_uA: float = _AMPLITUDE_UA,
    amplitude: float = _AMPLITUDE_NA,
    period: int = _PERIOD,
    seed: int = _SEED,
) -> tuple[np.ndarray, float]:
    policy = _probe_policy(
        duration,
        actuation=actuation,
        warmup=warmup,
        amplitude_uA=amplitude_uA,
        amplitude=amplitude,
        period=period,
        seed=seed,
    )
    return np.asarray(policy(), dtype=np.float32), float(policy.dt)


class ProbeEncoding(Encoding):
    actuation: Literal["optical", "electrical", "somatic_current"] = "optical"
    warmup: float = 1000.0
    seed: int = _SEED

    def __call__(self, env, t_end: int, inputs: Any = None, decoding: Any = None):
        del env, inputs
        duration = float(t_end)
        policy = _probe_policy(
            duration,
            actuation=self.actuation,
            warmup=self.warmup,
            seed=self.seed,
        )
        if isinstance(decoding, BranchingReplay):
            decoding._bind_probe_policy(
                policy,
                actuation=self.actuation,
                warmup=self.warmup,
                duration=duration,
                seed=self.seed,
            )
        return policy


class BranchingReplay(Decoding):
    out_dir: str | None = None
    family: str = "world"
    loc: int = 0
    actuation: Literal["optical", "electrical", "somatic_current"] = "optical"
    branch_mode: Literal["snapshot", "prefix"] = "snapshot"
    opsin: str | None = "ChR2H134R"
    warmup: float = 1000.0
    n_noise_streams: int = 5
    snapshot_times: list[float] | None = None
    record_membrane_current: bool = True
    record_voltage: bool = False
    record_currents: bool = False
    store_connections: bool = True
    dt: float | None = None
    v_init: float | None = None
    reseed_noise: int | None = None
    h5_inputs: dict[str, Any] | None = None
    archived_mfr: float | None = None
    extra_world_meta: dict[str, Any] | None = None
    _bound_probe: dict[str, Any] | None = PrivateAttr(default=None)

    def _expected_inputs_dt(self) -> float:
        return 0.2 if self.actuation == "electrical" else 1.0

    def _bind_probe_policy(
        self,
        policy: Any,
        *,
        actuation: str,
        warmup: float,
        duration: float,
        seed: int,
    ) -> None:
        if actuation != self.actuation:
            raise ValueError(
                f"ProbeEncoding actuation {actuation!r} does not match "
                f"BranchingReplay actuation {self.actuation!r}"
            )
        if abs(float(warmup) - float(self.warmup)) > 1e-6:
            raise ValueError(
                f"ProbeEncoding warmup {warmup} does not match "
                f"BranchingReplay warmup {self.warmup}"
            )
        if abs(float(duration) - float(self.duration)) > 1e-6:
            raise ValueError(
                f"ProbeEncoding duration {duration} does not match "
                f"BranchingReplay duration {self.duration}"
            )
        if int(policy.n_channels) != 4:
            raise ValueError(
                f"Expected 4 probe channels for BranchingReplay, got {policy.n_channels}"
            )
        expected_dt = self._expected_inputs_dt()
        if abs(float(policy.dt) - expected_dt) > 1e-9:
            raise ValueError(
                f"Expected probe dt={expected_dt} for actuation {self.actuation!r}, "
                f"got {policy.dt}"
            )
        self._bound_probe = {
            "policy": policy,
            "actuation": actuation,
            "warmup": float(warmup),
            "duration": float(duration),
            "seed": int(seed),
        }

    def setup(self, env):
        self._bound_probe = None
        from livn.io import MEA, ComposedIO, GaussianProfile, Medium, PatternedLight

        if self.actuation == "electrical":
            stim_mea = MEA.grid(
                env.system, shape=(2, 2), margin=0.3, z=5.0, input_radius=400.0
            )
            env.io = ComposedIO(inputs=stim_mea, outputs=env.system.default_io())
        elif self.actuation == "optical":
            light = PatternedLight.grid(
                env.system,
                shape=(2, 2),
                margin=0.3,
                radius=150.0,
                irradiance=_IRRADIANCE,
                medium=Medium(optical=GaussianProfile(width=200.0)),
            )
            env.io = ComposedIO(inputs=light, outputs=env.system.default_io())
        elif self.actuation == "somatic_current":
            from livn.io import PartitionedInput, SpatialPartition

            zones = SpatialPartition.from_env(
                env, (2, 2), population="PYR", quantiles=True
            )
            recording_mea = MEA.grid(
                (0.0, 1200.0, 0.0, 1200.0), shape=(4, 4), margin=0.0, z=0.0
            )
            env.io = ComposedIO(
                inputs=PartitionedInput(
                    zones,
                    input_mode="current",
                    channel_ids=("zone_0", "zone_1", "zone_2", "zone_3"),
                    labels=("zone_0", "zone_1", "zone_2", "zone_3"),
                ),
                outputs=recording_mea,
            )

        if self.v_init is not None:
            env.v_init = float(self.v_init)
        if self.reseed_noise is not None:
            env.reseed_noise(self.reseed_noise)
        if self.h5_inputs:
            env.apply_stimulus_from_h5(
                str(self.h5_inputs["filepath"]),
                str(self.h5_inputs["namespace"]),
                attribute=str(self.h5_inputs.get("attribute", "Spike Train")),
                equilibration_duration=0.0,
                io_size=int(os.environ.get("LIVN_IO_SIZE", "1")),
            )
        env.record_spikes()
        if self.record_membrane_current:
            env.record_membrane_current(dt=1.0)
        if self.record_voltage:
            env.record_voltage(dt=1.0)
        return env

    def _prepare_for_store(self, run_obj, duration: float, comm, is_root: bool):
        gathered = run_obj.gather(comm=comm, root=0) if comm is not None else run_obj
        if not is_root:
            return None
        if not self.record_membrane_current and gathered.potential is None:
            from livn.run import Series

            n_steps = max(1, round(duration))
            proxy = np.zeros((16, n_steps), dtype=np.float32)
            sp_t = np.asarray(gathered.spike_times, dtype=np.float64)
            sp_g = np.asarray(gathered.spike_ids, dtype=np.int64)
            if len(sp_t) > 0:
                bins = np.clip(np.floor(sp_t).astype(np.int64), 0, n_steps - 1)
                np.add.at(proxy, (sp_g % 16, bins), 10.0)
            return dataclasses.replace(
                gathered,
                potential=Series(
                    ids=np.arange(16, dtype=np.int64),
                    values=proxy,
                    dt=1.0,
                    t0=float(gathered.t0),
                ),
            )
        return gathered

    def _resolve_probe_inputs(
        self,
        total_duration: float,
        *,
        probe_inputs: Any = None,
        inputs_dt: float | None = None,
        probe_seed: int | None = None,
    ) -> tuple[np.ndarray, float, int]:
        bound = self._bound_probe
        self._bound_probe = None
        expected_dt = self._expected_inputs_dt()
        if bound is not None:
            if (
                bound["actuation"] != self.actuation
                or abs(float(bound["warmup"]) - float(self.warmup)) > 1e-6
                or abs(float(bound["duration"]) - total_duration) > 1e-6
            ):
                raise ValueError(
                    "Bound ProbeEncoding configuration no longer matches BranchingReplay"
                )
            policy = bound["policy"]
            arr = np.asarray(policy(), dtype=np.float32)
            dt = float(policy.dt)
            seed = int(bound["seed"])
        else:
            if probe_inputs is None or inputs_dt is None or probe_seed is None:
                raise ValueError(
                    "BranchingReplay requires a paired ProbeEncoding or explicit "
                    "probe_inputs, inputs_dt, and probe_seed"
                )
            arr = np.asarray(probe_inputs, dtype=np.float32)
            dt = float(inputs_dt)
            seed = int(probe_seed)

        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(
                f"Expected probe_inputs shape (T, 4), got {tuple(arr.shape)}"
            )
        if abs(dt - expected_dt) > 1e-9:
            raise ValueError(
                f"Expected inputs_dt={expected_dt} for actuation {self.actuation!r}, got {dt}"
            )
        expected_steps = round(total_duration / dt)
        if arr.shape[0] != expected_steps:
            raise ValueError(
                f"Expected {expected_steps} probe steps for duration {total_duration} "
                f"at dt={dt}, got {arr.shape[0]}"
            )
        return arr, dt, seed

    def __call__(
        self,
        signal,
        env=None,
        *,
        probe_inputs: Any = None,
        inputs_dt: float | None = None,
        probe_seed: int | None = None,
    ) -> dict[str, Any] | None:
        if env is None:
            self._bound_probe = None
            raise ValueError("BranchingReplay requires `env` to save/restore snapshots")
        if self.out_dir is None:
            self._bound_probe = None
            raise ValueError("BranchingReplay requires `out_dir` to be set")

        from livn.data.rsf import store as rsf_store
        from livn.run import Run

        total_duration = float(self.duration)
        logged_duration = max(total_duration - self.warmup, 0.0)
        resolved_inputs, resolved_dt, resolved_seed = self._resolve_probe_inputs(
            total_duration,
            probe_inputs=probe_inputs,
            inputs_dt=inputs_dt,
            probe_seed=probe_seed,
        )

        comm = getattr(env, "comm", None)
        is_root = P.is_root(comm=comm)

        out_path = Path(self.out_dir)
        if is_root:
            out_path.mkdir(parents=True, exist_ok=True)
        if comm is not None:
            comm.Barrier()

        probe_inputs, inputs_dt = resolved_inputs, resolved_dt

        zone_centroids = None
        if self.actuation == "somatic_current":
            from livn.io import ComposedIO, PartitionedInput

            if isinstance(env.io, ComposedIO) and isinstance(
                env.io.inputs, PartitionedInput
            ):
                zone_centroids = env.io.inputs.centers

        no_checkpoints = (
            self.snapshot_times is not None and len(self.snapshot_times) == 0
        )
        can_branch = not no_checkpoints and (
            self.branch_mode != "snapshot" or supports(env, Capability.SNAPSHOT)
        )
        snap_end = (
            env.save_state() if can_branch and self.branch_mode == "snapshot" else None
        )
        logged_dir = out_path / "logged.rsf"
        world_ext: dict[str, Any] = {
            "family": self.family,
            "loc": self.loc,
            "actuation": self.actuation,
            "opsin": self.opsin if self.actuation == "optical" else None,
            "warmup": self.warmup,
            "logged_duration": logged_duration,
            "irradiance_mW_mm2": (_IRRADIANCE if self.actuation == "optical" else None),
            "amplitude_uA": (_AMPLITUDE_UA if self.actuation == "electrical" else None),
            "amplitude": (
                _AMPLITUDE_NA if self.actuation == "somatic_current" else None
            ),
            "probe_seed": resolved_seed,
        }
        if zone_centroids is not None:
            world_ext["zone_centroids"] = zone_centroids.tolist()
        if self.extra_world_meta:
            world_ext.update(self.extra_world_meta)

        is_somatic = self.actuation == "somatic_current"
        rsf_store(
            self._prepare_for_store(signal, total_duration, comm, is_root),
            logged_dir,
            env,
            inputs=probe_inputs,
            inputs_dt=inputs_dt,
            label=f"{self.family}_loc{self.loc}",
            populations=True,
            expression=(self.actuation == "optical"),
            connections=self.store_connections and not is_somatic,
            stimulus_coupling=not is_somatic,
            voltage=self.record_voltage,
            currents=self.record_currents,
            ext={"benchmarks": {"world.json": world_ext}},
        )
        logged_bytes = (
            sum(p.stat().st_size for p in logged_dir.rglob("*") if p.is_file())
            if is_root
            else 0
        )

        if not can_branch:
            return None

        if self.actuation == "electrical":
            n_b = round(_BRANCH_DURATION / inputs_dt)
            i0 = round(_BRANCH_ONSET / inputs_dt)

            def _biphasic(elec: int, amp: float) -> np.ndarray:
                arr = np.zeros((n_b, 4), dtype=np.float32)
                if i0 + 1 < n_b:
                    arr[i0, elec] = -amp
                    arr[i0 + 1, elec] = +amp
                return arr

            branch_specs: list[tuple[str, str, np.ndarray | None]] = [
                ("quiet", "quiet", None),
                ("elec_0_1x", "matched", _biphasic(0, _AMPLITUDE_UA)),
                ("elec_3_1x", "unseen_spot", _biphasic(3, _AMPLITUDE_UA)),
                ("elec_0_2x", "double_duration", _biphasic(0, 2.0 * _AMPLITUDE_UA)),
            ]
        else:
            n_b = round(_BRANCH_DURATION)
            i0 = round(_BRANCH_ONSET)
            prefix = "zone" if is_somatic else "spot"
            amp = _AMPLITUDE_NA if is_somatic else 1.0

            def _pulse(site: int, width: int) -> np.ndarray:
                arr = np.zeros((n_b, 4), dtype=np.float32)
                arr[i0 : min(n_b, i0 + width), site] = amp
                return arr

            branch_specs = [
                ("quiet", "quiet", None),
                (f"{prefix}_0_25ms", "matched", _pulse(0, 25)),
                (f"{prefix}_3_25ms", "unseen_spot", _pulse(3, 25)),
                (f"{prefix}_0_50ms", "double_duration", _pulse(0, 50)),
            ]

        def _build_stim(arr: np.ndarray | None):
            if arr is None:
                return None
            if self.actuation in ("electrical", "somatic_current"):
                return env.cell_stimulus(arr, dt=inputs_dt)
            return env.cell_stimulus(arr)

        run_kwargs = {"dt": self.dt} if self.dt is not None else {}
        t2 = time.perf_counter()
        branch_records: list[dict[str, Any]] = []
        snap_times_recorded: list[float] = []

        if self.branch_mode == "prefix":
            snap_t = total_duration
            snap_times_recorded.append(snap_t)
            branches_root = out_path / "branches" / f"snap_t{round(snap_t)}ms"
            if is_root:
                branches_root.mkdir(parents=True, exist_ok=True)
            if comm is not None:
                comm.Barrier()
            for bname, brole, b_inputs in branch_specs:
                tail = (
                    np.zeros(
                        (round(_BRANCH_DURATION / inputs_dt), probe_inputs.shape[1]),
                        dtype=np.float32,
                    )
                    if b_inputs is None
                    else b_inputs
                )
                full_stim = _build_stim(np.concatenate([probe_inputs, tail], axis=0))
                for stream in range(self.n_noise_streams):
                    env.clear()
                    env.reseed_noise(stream)
                    full_run = env.run(
                        total_duration + _BRANCH_DURATION, full_stim, **run_kwargs
                    )
                    sp_t = np.asarray(full_run.spike_times, dtype=np.float64)
                    sp_g = np.asarray(full_run.spike_ids, dtype=np.int64)
                    keep = (sp_t >= snap_t) & (sp_t < snap_t + _BRANCH_DURATION)
                    b_run = Run(t0=0.0, duration=_BRANCH_DURATION).add_spikes(
                        sp_g[keep], sp_t[keep] - snap_t
                    )
                    b_dir = branches_root / f"{bname}_s{stream}.rsf"
                    rsf_store(
                        self._prepare_for_store(b_run, _BRANCH_DURATION, comm, is_root),
                        b_dir,
                        env,
                        inputs=b_inputs,
                        inputs_dt=None if b_inputs is None else inputs_dt,
                        label=f"{bname}_s{stream}",
                        ext={
                            "benchmarks": {
                                "branch.json": {
                                    "parent": "../../logged.rsf",
                                    "snapshot_t": float(snap_t),
                                    "name": bname,
                                    "role": brole,
                                    "noise_stream": stream,
                                    "duration": _BRANCH_DURATION,
                                }
                            }
                        },
                    )
                    local_sp = len(b_run.spike_times)
                    total_sp = (
                        int(comm.allreduce(local_sp)) if comm is not None else local_sp
                    )
                    if is_root:
                        branch_records.append(
                            {
                                "snapshot_t": float(snap_t),
                                "name": bname,
                                "role": brole,
                                "noise_stream": stream,
                                "path": str(b_dir.relative_to(out_path)),
                                "n_spikes": total_sp,
                                "size_bytes": sum(
                                    p.stat().st_size
                                    for p in b_dir.rglob("*")
                                    if p.is_file()
                                ),
                            }
                        )
        else:
            snap_targets = (
                [float(t) for t in self.snapshot_times]
                if self.snapshot_times is not None
                else [total_duration]
            )
            snaps: list[Any] = []
            for t_req in sorted(snap_targets):
                if abs(t_req - total_duration) < 1e-6 and snap_end is not None:
                    snaps.append(snap_end)
                else:
                    env.clear(reseed=False)
                    n_pre = round(t_req / inputs_dt)
                    pre_stim = _build_stim(probe_inputs[:n_pre])
                    env.run(t_req, pre_stim, **run_kwargs)
                    snaps.append(env.save_state())

            for snap in snaps:
                snap_times_recorded.append(float(snap.t))
                branches_root = out_path / "branches" / f"snap_t{round(snap.t)}ms"
                if is_root:
                    branches_root.mkdir(parents=True, exist_ok=True)
                if comm is not None:
                    comm.Barrier()
                streams = [
                    int(snap.noise_stream) + i for i in range(self.n_noise_streams)
                ]
                for bname, brole, b_inputs in branch_specs:
                    cell_stim = _build_stim(b_inputs)
                    for stream in streams:
                        env.restore_state(snap, noise_stream=stream)
                        b_run = env.run(_BRANCH_DURATION, cell_stim, **run_kwargs)
                        b_dir = branches_root / f"{bname}_s{stream}.rsf"
                        rsf_store(
                            self._prepare_for_store(
                                b_run, _BRANCH_DURATION, comm, is_root
                            ),
                            b_dir,
                            env,
                            inputs=b_inputs,
                            inputs_dt=None if b_inputs is None else inputs_dt,
                            label=f"{bname}_s{stream}",
                            ext={
                                "benchmarks": {
                                    "branch.json": {
                                        "parent": "../../logged.rsf",
                                        "snapshot_t": float(snap.t),
                                        "name": bname,
                                        "role": brole,
                                        "noise_stream": stream,
                                        "duration": _BRANCH_DURATION,
                                    }
                                }
                            },
                        )
                        local_sp = len(b_run.spike_times)
                        total_sp = (
                            int(comm.allreduce(local_sp))
                            if comm is not None
                            else local_sp
                        )
                        if is_root:
                            branch_records.append(
                                {
                                    "snapshot_t": float(snap.t),
                                    "name": bname,
                                    "role": brole,
                                    "noise_stream": stream,
                                    "path": str(b_dir.relative_to(out_path)),
                                    "n_spikes": total_sp,
                                    "size_bytes": sum(
                                        p.stat().st_size
                                        for p in b_dir.rglob("*")
                                        if p.is_file()
                                    ),
                                }
                            )

        t_branches = time.perf_counter() - t2
        local_logged_spikes = len(signal.spike_times)
        total_logged_spikes = (
            int(comm.allreduce(local_logged_spikes))
            if comm is not None
            else local_logged_spikes
        )
        if not is_root:
            return None

        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
        sim_sel = getattr(env, "selection", None)
        n_cells = (
            sum(len(g) for g in sim_sel.values())
            if isinstance(sim_sel, dict)
            else len(env.system.neuron_coordinates)
        )
        quiet_counts = [b["n_spikes"] for b in branch_records if b["name"] == "quiet"]
        quiet_mfr = (
            float(np.mean(quiet_counts))
            / (max(n_cells, 1) * (_BRANCH_DURATION / 1000.0))
            if quiet_counts
            else 0.0
        )
        rate_ratio = (
            quiet_mfr / max(self.archived_mfr, 1e-3)
            if self.archived_mfr is not None and self.archived_mfr > 0.0
            else None
        )
        stable = bool(quiet_mfr >= 0.1 and (rate_ratio is None or rate_ratio <= 3.0))

        manifest = {
            "family": self.family,
            "loc": self.loc,
            "actuation": self.actuation,
            "opsin": self.opsin if self.actuation == "optical" else None,
            "n_cells": n_cells,
            "snapshot_t": float(snap_times_recorded[-1]),
            "snapshot_times": snap_times_recorded,
            "stability": {
                "archived_mfr": self.archived_mfr,
                "quiet_branch_mfr": round(quiet_mfr, 4),
                "rate_ratio": round(rate_ratio, 3) if rate_ratio is not None else None,
                "stable": stable,
            },
            "branches_sim_s": round(t_branches, 3),
            "peak_rss_gb": round(rss_gb, 3),
            "logged": {
                "path": "logged.rsf",
                "duration": total_duration,
                "warmup": self.warmup,
                "n_spikes": total_logged_spikes,
                "size_mb": round(logged_bytes / (1024**2), 2),
            },
            "branches": branch_records,
            "total_size_mb": round(
                (logged_bytes + sum(b["size_bytes"] for b in branch_records))
                / (1024**2),
                2,
            ),
        }
        (out_path / "world_manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest


def _uniform_drive_schedule(
    symbols: np.ndarray,
    *,
    actuation: Literal["optical", "electrical"] = "optical",
    symbol_duration: float = 50.0,
    pulse_width: float = 25.0,
    site: int = 0,
    amp_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float]:
    """Map scalar symbols in ``[-1, 1]`` affinely into a 4-channel drive schedule."""
    u = np.asarray(symbols, dtype=np.float64).ravel()
    lo, hi = (
        amp_range
        if amp_range is not None
        else (
            (0.2 * _AMPLITUDE_UA, _AMPLITUDE_UA)
            if actuation == "electrical"
            else (0.0, 1.0)
        )
    )
    amps = lo + 0.5 * (u + 1.0) * (hi - lo)
    if actuation == "electrical":
        dt = 0.2
        steps_per_sym = round(symbol_duration / dt)
        arr = np.zeros((len(u) * steps_per_sym, 4), dtype=np.float32)
        for i, a in enumerate(amps):
            i0 = i * steps_per_sym
            arr[i0, site] = -float(a)
            if i0 + 1 < len(arr):
                arr[i0 + 1, site] = +float(a)
        return arr, dt

    steps_per_sym = round(symbol_duration)
    width = round(pulse_width)
    arr = np.zeros((len(u) * steps_per_sym, 4), dtype=np.float32)
    for i, a in enumerate(amps):
        i0 = i * steps_per_sym
        arr[i0 : i0 + width, site] = float(a)
    return arr, 1.0


class UniformDriveEncoding(Encoding):
    """Independent uniform-amplitude drive schedule for Legendre IPC pilots."""

    actuation: Literal["optical", "electrical"] = "optical"
    n_symbols: int = 400
    symbol_duration: float = 50.0
    pulse_width: float = 25.0
    site: int = 0
    drive_seed: int = 101

    def __call__(self, env, t_end: int, inputs: Any = None):
        del t_end, inputs
        symbols = np.random.default_rng(self.drive_seed).uniform(
            -1.0, 1.0, size=self.n_symbols
        )
        arr, dt = _uniform_drive_schedule(
            symbols,
            actuation=self.actuation,
            symbol_duration=self.symbol_duration,
            pulse_width=self.pulse_width,
            site=self.site,
        )
        if self.actuation == "electrical":
            return env.cell_stimulus(arr, dt=dt)
        return env.cell_stimulus(arr)


class IPCReplay(Decoding):
    """``Decoding`` that archives paired train/val/test uniform-drive RSF streams."""

    out_dir: str | None = None
    family: str = "world"
    loc: int = 0
    actuation: Literal["optical", "electrical"] = "optical"
    opsin: str | None = "ChR2H134R"
    n_symbols: int = 400
    symbol_duration: float = 50.0
    pulse_width: float = 25.0
    washout_symbols: int = 20
    site: int = 0
    n_noise_streams: int = 1
    split_seeds: tuple[int, int, int] = (101, 102, 103)

    def setup(self, env):
        from livn.io import MEA, ComposedIO, GaussianProfile, Medium, PatternedLight

        if self.actuation == "electrical":
            stim_mea = MEA.grid(
                env.system, shape=(2, 2), margin=0.3, z=5.0, input_radius=400.0
            )
            env.io = ComposedIO(inputs=stim_mea, outputs=env.system.default_io())
        else:
            light = PatternedLight.grid(
                env.system,
                shape=(2, 2),
                margin=0.3,
                radius=150.0,
                irradiance=_IRRADIANCE,
                medium=Medium(optical=GaussianProfile(width=200.0)),
            )
            env.io = ComposedIO(inputs=light, outputs=env.system.default_io())
        env.record_spikes()
        env.record_membrane_current(dt=1.0)
        return env

    def __call__(self, signal, env=None) -> dict[str, Any] | None:
        if env is None:
            raise ValueError("IPCReplay requires `env` to run val/test streams")
        if self.out_dir is None:
            raise ValueError("IPCReplay requires `out_dir` to be set")

        from livn.data.rsf import store as rsf_store

        out_path = Path(self.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        total_dur = float(self.n_symbols * self.symbol_duration)

        splits = (
            ("train", self.split_seeds[0]),
            ("val", self.split_seeds[1]),
            ("test", self.split_seeds[2]),
        )
        stream_records: list[dict[str, Any]] = []
        for split_name, drive_seed in splits:
            symbols = np.random.default_rng(drive_seed).uniform(
                -1.0, 1.0, size=self.n_symbols
            )
            arr, dt = _uniform_drive_schedule(
                symbols,
                actuation=self.actuation,
                symbol_duration=self.symbol_duration,
                pulse_width=self.pulse_width,
                site=self.site,
            )
            for stream in range(self.n_noise_streams):
                if split_name == "train" and stream == 0:
                    run_obj = signal
                else:
                    env.clear()
                    env.reseed_noise(stream)
                    stim = (
                        env.cell_stimulus(arr, dt=dt)
                        if self.actuation == "electrical"
                        else env.cell_stimulus(arr)
                    )
                    run_obj = env.run(total_dur, stim)
                rel = f"{split_name}_s{stream}.rsf"
                rsf_store(
                    run_obj,
                    out_path / rel,
                    env,
                    inputs=arr,
                    inputs_dt=dt,
                    label=f"{self.family}_loc{self.loc}_ipc_{split_name}_s{stream}",
                    populations=True,
                    expression=(self.actuation == "optical"),
                    connections=False,
                    stimulus_coupling=False,
                )
                stream_records.append(
                    {
                        "split": split_name,
                        "drive_seed": int(drive_seed),
                        "noise_stream": int(stream),
                        "path": rel,
                        "symbols": [round(float(x), 6) for x in symbols],
                    }
                )

        import livn

        manifest = {
            "livn_version": livn.__version__,
            "family": self.family,
            "loc": self.loc,
            "actuation": self.actuation,
            "opsin": self.opsin if self.actuation == "optical" else None,
            "site": self.site,
            "symbol_duration": self.symbol_duration,
            "pulse_width": self.pulse_width,
            "washout_symbols": self.washout_symbols,
            "n_symbols": self.n_symbols,
            "streams": stream_records,
        }
        (out_path / "ipc_manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest


class Worlds(SystemsRun):
    """Machinable interface for generating frozen benchmark worlds.

    Subclasses :class:`systems.run.Run` so every world benefits from
    machinable's content-addressed identity, caching, and remote/SLURM launch,
    and exports a clean standalone world directory via :meth:`export`.

    Examples::

        livn benchmarks.interface.worlds ~ei(family='E3I', loc=195) --launch
        livn benchmarks.interface.worlds ~ca1(loc=19) --launch
    """

    def version_ei(
        self,
        family: str = "E3I",
        loc: int = 195,
        *,
        front: str | None = None,
        actuation: Literal["optical", "electrical"] = "optical",
        opsin: str = "ChR2H134R",
        logged_duration: float = 30_000.0,
        deep: bool = False,
        snapshot_times: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Configure a frozen EI monolayer world from ``ei_candidates.json`` or a front JSON."""
        path = (
            Path(front)
            if front is not None
            else Path(__file__).with_name("ei_candidates.json")
        )
        raw = json.loads(path.read_text())
        if "solutions" in raw:
            doc = raw
            resolved_family = path.stem
        else:
            doc = raw[family]
            resolved_family = family
        sol = next(
            s
            for idx, s in enumerate(doc.get("solutions", ()))
            if int(s.get("loc", idx)) == int(loc)
        )
        raw_params = {k: float(v) for k, v in sol["params"].items()}
        features = {k: float(v) for k, v in sol["features"].items()}

        # Fall back to the predefined system/model document when omitted
        base_doc: dict[str, Any] = {}
        if "system" not in doc or "model" not in doc:
            from livn.system import predefined_document

            base_doc = json.loads(
                Path(predefined_document(resolved_family)).read_text()
            )

        # Split Monolayer system-structure keys out of env_params
        spec = copy.deepcopy(doc["system"] if "system" in doc else base_doc["system"])
        kwargs = spec.setdefault("kwargs", {})
        connectivity = kwargs.setdefault("connectivity", {})
        degrees = dict(connectivity.get("mean_degree") or {})
        base_ratios = dict(kwargs.get("ratios") or {"EXC": 0.8, "INH": 0.2})
        env_params: dict[str, float] = {}
        for name, val in raw_params.items():
            if name.startswith("system-"):
                # Frozen EI fronts use the same degree convention as the EI
                # tuning target. Preserve projections disabled by the spec.
                key = name.removeprefix("system-")
                if key in {"sigma", "velocity"}:
                    connectivity[key] = val
                elif "->" in key and key in degrees:
                    if degrees[key] <= 0:
                        continue
                    ref = (connectivity.get("degree_reference") or {}).get(key)
                    if ref and connectivity.get("degree_rule") != "fixed_degree":
                        pre = key.split("->", 1)[0]
                        val *= kwargs["populations"][pre]["ratio"] / ref
                    degrees[key] = val
                else:
                    raise ValueError(f"Unknown EI structural parameter {name!r}")
            elif name.startswith("connectivity-"):
                key = name.removeprefix("connectivity-")
                if key == "length_scale":
                    connectivity["length_scale"] = val
                elif key.startswith("mean_degree-"):
                    pair = key.removeprefix("mean_degree-")
                    pre = pair.split("-")[0]
                    ref = base_ratios.get(pre)
                    if ref and ref > 0:
                        degrees[pair] = val * (float(base_ratios[pre]) / float(ref))
                    else:
                        degrees[pair] = val
            elif name.startswith("io-"):
                continue
            else:
                env_params[name] = val
        if degrees:
            connectivity["mean_degree"] = degrees

        model_ref = doc["model"] if "model" in doc else base_doc["model"]
        if isinstance(model_ref, dict):
            model_cls = str(
                model_ref.get("cls", "livn.models.rcsd.ReducedCalciumSomaDendrite")
            )
            model_kwargs = dict(model_ref.get("kwargs") or {})
        elif isinstance(model_ref, (list, tuple)):
            model_cls = str(model_ref[0])
            model_kwargs = dict(model_ref[1]) if len(model_ref) > 1 else {}
        else:
            model_cls = "livn.models.rcsd.ReducedCalciumSomaDendrite"
            model_kwargs = {}
        if actuation == "electrical":
            model_kwargs.pop("input_mode", None)
        else:
            model_kwargs.update({"input_mode": "irradiance", "opsin": opsin})
            if opsin == "RhO3c":
                model_kwargs["opsin_params"] = {"g0_pS": 2500.0}

        warmup = 1000.0
        total_duration = round(warmup + logged_duration)
        return {
            "system": spec,
            "model": (model_cls, model_kwargs),
            "params": env_params,
            "encoding": (
                "benchmarks.interface.worlds.ProbeEncoding",
                {"actuation": actuation, "warmup": warmup},
            ),
            "decoding": (
                "benchmarks.interface.worlds.BranchingReplay",
                {
                    "duration": total_duration,
                    "family": resolved_family,
                    "loc": int(loc),
                    "actuation": actuation,
                    "opsin": opsin,
                    "warmup": warmup,
                    "snapshot_times": (
                        None
                        if snapshot_times is None
                        else [float(t) for t in snapshot_times]
                    ),
                    "record_voltage": deep,
                    "record_currents": deep,
                    "archived_mfr": features.get("mfr"),
                    "extra_world_meta": {
                        "archived_features": {
                            k: (float(v) if np.isfinite(v) else None)
                            for k, v in features.items()
                        }
                    },
                },
            ),
        }

    def version_ca1(
        self,
        loc: int = 19,
        *,
        graph_dir: str = "systems/graphs/CA1",
        front_json: str = "systems/targets/CA1/fronts/CA1.json",
        logged_duration: float = 30_000.0,
    ) -> dict[str, Any]:
        """Configure a frozen CA1 MPI world from a graph directory and front JSON."""
        import pyfive

        from livn.system import resolve

        graph_path = Path(graph_dir)
        inputs_h5 = graph_path / "graph.h5"
        tuning = json.loads((graph_path / "tuning.json").read_text())
        network = tuning["network"]
        dt = float(network.get("dt", 0.025))

        front_doc = json.loads(Path(front_json).read_text())
        sol = next(s for s in front_doc["solutions"] if int(s["loc"]) == int(loc))

        system = resolve(str(graph_path))
        ranges = {
            k: (int(a), int(n)) for k, (a, n) in dict(system.population_ranges).items()
        }
        populations = list(network["populations"])
        selection: dict[str, list[int]] = {}
        with pyfive.File(str(inputs_h5), "r") as fh:
            pop_grp = fh["Populations"]
            for pop, (start, _n) in ranges.items():
                if pop not in populations or pop not in pop_grp:
                    continue
                group = pop_grp[pop]
                if "Synapse Attributes" not in group:
                    continue
                idx = group["Synapse Attributes"]["syn_ids"]["Cell Index"][:]
                selection[pop] = (
                    np.sort(np.asarray(idx, dtype=np.int64)) + start
                ).tolist()

        warmup = 2000.0
        total_duration = round(warmup + logged_duration)
        return {
            "system": str(graph_path / "env.json"),
            "selection": selection,
            "params": dict(sol["params"]),
            "dt": dt,
            "encoding": (
                "benchmarks.interface.worlds.ProbeEncoding",
                {"actuation": "somatic_current", "warmup": warmup},
            ),
            "decoding": (
                "benchmarks.interface.worlds.BranchingReplay",
                {
                    "duration": total_duration,
                    "family": "CA1",
                    "loc": int(loc),
                    "actuation": "somatic_current",
                    "branch_mode": "prefix",
                    "warmup": warmup,
                    "n_noise_streams": 1,
                    "record_membrane_current": False,
                    "store_connections": False,
                    "dt": dt,
                    "v_init": (
                        float(network["v_init"])
                        if network.get("v_init") is not None
                        else None
                    ),
                    "reseed_noise": 0,
                    "h5_inputs": {
                        "filepath": str(inputs_h5),
                        "namespace": network["input_namespace"],
                        "attribute": network.get("input_attribute", "Spike Train"),
                    },
                    "extra_world_meta": {
                        "population_ranges": {
                            k: [int(a), int(n)] for k, (a, n) in ranges.items()
                        },
                        "archived_features": {
                            k: (
                                float(v)
                                if isinstance(v, (int, float)) and np.isfinite(v)
                                else None
                            )
                            for k, v in sol["features"].items()
                        },
                    },
                },
            ),
        }

    def version_ipc(
        self,
        family: str = "E3I",
        loc: int = 195,
        *,
        front: str | None = None,
        actuation: Literal["optical", "electrical"] = "optical",
        opsin: str = "ChR2H134R",
        n_symbols: int = 400,
        n_noise_streams: int = 1,
    ) -> dict[str, Any]:
        """Configure a companion uniform-drive Legendre IPC pilot for an EI world."""
        base = self.version_ei(
            family, loc, front=front, actuation=actuation, opsin=opsin
        )
        resolved_family = Path(front).stem if front is not None else family
        symbol_duration = 50.0
        return {
            "system": base["system"],
            "model": base["model"],
            "params": base["params"],
            "encoding": (
                "benchmarks.interface.worlds.UniformDriveEncoding",
                {
                    "actuation": actuation,
                    "n_symbols": n_symbols,
                    "symbol_duration": symbol_duration,
                },
            ),
            "decoding": (
                "benchmarks.interface.worlds.IPCReplay",
                {
                    "duration": round(n_symbols * symbol_duration),
                    "family": resolved_family,
                    "loc": int(loc),
                    "actuation": actuation,
                    "opsin": opsin,
                    "n_symbols": n_symbols,
                    "symbol_duration": symbol_duration,
                    "n_noise_streams": n_noise_streams,
                },
            ),
        }

    def export(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Export the generated world from machinable storage into ``path``.

        Copies ``world_manifest.json``, ``logged.rsf``, and ``branches/`` into
        a self-contained world directory consumable by :class:`benchmarks.worlds.World`.
        """
        src = Path(self.local_directory())
        manifest_file = src / "world_manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError(
                f"No generated world_manifest.json in {src}; launch the run first."
            )
        dst = Path(path)
        if dst.exists():
            if not overwrite:
                raise FileExistsError(f"Export target already exists: {dst}")
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_file, dst / "world_manifest.json")
        for sub in ("logged.rsf", "branches"):
            sub_src = src / sub
            if sub_src.exists():
                shutil.copytree(sub_src, dst / sub)
        return dst
