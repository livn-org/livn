"""Pure, memory-bounded transforms over any :class:`livn.data.Recording` duck type."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from livn.io.base import Partition, SpatialPartition
from livn.run import Series

Bounds = tuple[float, float, float, float]


def _window_frames(
    recording,
    *,
    start: float = 0.0,
    stop: float | None = None,
    segment: int = 0,
) -> tuple[int, int]:
    """Return ``(start_frame, stop_frame)`` clamped to ``recording.num_samples(segment)``."""
    n_samples = int(recording.num_samples(segment))
    fs = float(recording.fs)
    f0 = max(0, round(start * fs / 1000.0))
    f1 = n_samples if stop is None else min(n_samples, round(stop * fs / 1000.0))
    if f1 <= f0:
        raise ValueError(
            f"empty window [{start}, {stop}] ms for recording with {n_samples} samples at {fs} Hz"
        )
    return f0, f1


def _iter_frame_blocks(f0: int, f1: int, *, step: int):
    """Yield ``(block_start, block_length)`` integer frame intervals covering ``[f0, f1)``."""
    pos = int(f0)
    end = int(f1)
    stride = max(1, int(step))
    while pos < end:
        length = min(stride, end - pos)
        yield pos, length
        pos += length


def map_blocks(
    recording,
    fn: Callable[[int, int], Any],
    *,
    block_frames: int | None = None,
    block_duration: float = 10_000.0,
    start: float = 0.0,
    stop: float | None = None,
    segment: int = 0,
    align_frames: int = 1,
) -> list[Any]:
    """Apply a pure callback ``fn(block_start, block_length)`` over frames."""
    f0, f1 = _window_frames(recording, start=start, stop=stop, segment=segment)
    if block_frames is None:
        raw_block = max(1, round(block_duration * float(recording.fs) / 1000.0))
    else:
        raw_block = max(1, int(block_frames))
    align = max(1, int(align_frames))
    step = max(align, (raw_block // align) * align)
    return [fn(pos, length) for pos, length in _iter_frame_blocks(f0, f1, step=step)]


def group_sources(
    recording,
    groups,
    *,
    population: str | None = None,
    quantiles: bool = False,
    segment: int = 0,
) -> Partition:
    """Partition simulated sources of ``recording`` into a :class:`livn.io.Partition`."""
    if hasattr(recording, "sources"):
        src = recording.sources()
        gids = np.asarray(src["ids"], dtype=np.int64)
        coords = src.get("coordinates_um")
        pops = src.get("populations")
    else:
        ev = recording.spikes(segment)
        gids = (
            np.unique(np.asarray(ev.ids, dtype=np.int64))
            if ev.ids is not None
            else np.zeros(0, dtype=np.int64)
        )
        coords = None
        pops = None

    if population is not None and pops is not None:
        mask = np.asarray(pops) == population
        gids = gids[mask]
        pops = np.asarray(pops)[mask]
        if coords is not None:
            coords = np.asarray(coords, dtype=np.float64)[mask]

    if groups == "population":
        if pops is None:
            raise ValueError("recording has no source populations")
        return Partition.from_labels(gids, pops)

    if (
        isinstance(groups, tuple)
        and len(groups) == 2
        and all(isinstance(v, (int, np.integer)) for v in groups)
    ):
        return SpatialPartition.from_grid(gids, coords, groups, quantiles=quantiles)

    return SpatialPartition.from_sites(gids, coords, groups)


def _iter_spike_chunks(recording, *, segment: int, chunk_size: int):
    """Yield ``(ids, times)`` chunks in bounded memory."""
    if hasattr(recording, "_sorting_arrays"):
        units, samples_arr, unit_idx_arr, dt = recording._sorting_arrays(segment)
        n_total = int(samples_arr.shape[0])
        for i in range(0, n_total, chunk_size):
            j = min(n_total, i + chunk_size)
            s = np.asarray(samples_arr[i:j], dtype=np.float64) * dt
            u = np.asarray(unit_idx_arr[i:j], dtype=np.int64)
            yield units[u], s
        return

    ev = recording.spikes(segment)
    ids = (
        np.asarray(ev.ids, dtype=np.int64)
        if ev.ids is not None
        else np.zeros(0, dtype=np.int64)
    )
    times = (
        np.asarray(ev.times, dtype=np.float64)
        if ev.times is not None
        else np.zeros(0, dtype=np.float64)
    )
    n_total = len(times)
    for i in range(0, n_total, chunk_size):
        j = min(n_total, i + chunk_size)
        yield ids[i:j], times[i:j]


def bin_spikes(
    recording,
    bin_size: float,
    *,
    groups=None,
    start: float = 0.0,
    stop: float | None = None,
    segment: int = 0,
    chunk_size: int = 1_000_000,
) -> Series:
    """Bin spikes of any :class:`~livn.data.Recording` into a :class:`Series`."""
    n_samples = int(recording.num_samples(segment))
    total_duration = n_samples * 1000.0 / float(recording.fs)
    t_end = total_duration if stop is None else min(total_duration, float(stop))
    n_bins = int((t_end - start) // bin_size)
    if n_bins < 1:
        raise ValueError(
            f"duration {t_end - start} ms too short for bin_size={bin_size} ms"
        )
    window_end = start + n_bins * bin_size

    series_ids: np.ndarray | None = None
    group_map: np.ndarray | None = None
    if groups is None:
        n_groups = 1
    elif isinstance(groups, Partition):
        n_groups = groups.n_groups
        group_map = groups.group_of_gid
        if groups.labels is not None:
            series_ids = np.asarray(groups.labels)
    elif (
        isinstance(groups, (str, tuple))
        or hasattr(groups, "electrode_coordinates")
        or hasattr(groups, "spots")
        or (isinstance(groups, np.ndarray) and groups.ndim == 2)
    ):
        part = group_sources(recording, groups, segment=segment)
        n_groups = part.n_groups
        group_map = part.group_of_gid
        if part.labels is not None:
            series_ids = np.asarray(part.labels)
    else:
        group_map = np.asarray(groups, dtype=np.int64)
        n_groups = int(group_map.max()) + 1

    counts = np.zeros((n_groups, n_bins), dtype=np.float32)
    for ids_chunk, times_chunk in _iter_spike_chunks(
        recording, segment=segment, chunk_size=chunk_size
    ):
        mask = (times_chunk >= start) & (times_chunk < window_end)
        if not mask.any():
            continue
        bin_idx = ((times_chunk[mask] - start) // bin_size).astype(np.int64)
        if group_map is None:
            np.add.at(counts, (0, bin_idx), 1.0)
        else:
            grp_idx = group_map[ids_chunk[mask]]
            valid = grp_idx >= 0
            if valid.any():
                np.add.at(counts, (grp_idx[valid], bin_idx[valid]), 1.0)

    return Series(
        ids=(np.arange(n_groups, dtype=np.int64) if series_ids is None else series_ids),
        values=counts,
        dt=float(bin_size),
        t0=float(start),
    )


@dataclass(frozen=True)
class _ChannelDesc:
    id: str
    unit: str | None
    input_mode: str | None
    xy: tuple[float, float] | None
    reduction: str  # "mean" or "peak_abs"


@dataclass(frozen=True)
class BinnedInputs:
    """Time-major binned physical stimulus commands ``[time, channel]``."""

    values: np.ndarray
    channel_ids: tuple[str, ...]
    units: tuple[str | None, ...]
    input_modes: tuple[str | None, ...]
    site_xy: np.ndarray | None
    dt: float
    t0: float

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"BinnedInputs.values must be 2D [time, channel], got {arr.shape}"
            )
        n_ch = arr.shape[1]
        if len(self.channel_ids) != n_ch:
            raise ValueError(
                f"channel_ids length ({len(self.channel_ids)}) != values width ({n_ch})"
            )
        if len(set(self.channel_ids)) != n_ch:
            raise ValueError(
                f"Duplicate channel_ids in BinnedInputs: {self.channel_ids!r}"
            )
        if len(self.units) != n_ch:
            raise ValueError(
                f"units length ({len(self.units)}) != values width ({n_ch})"
            )
        if len(self.input_modes) != n_ch:
            raise ValueError(
                f"input_modes length ({len(self.input_modes)}) != values width ({n_ch})"
            )
        if self.site_xy is not None:
            xy = np.asarray(self.site_xy, dtype=np.float64)
            if xy.ndim != 2 or xy.shape != (n_ch, 2):
                raise ValueError(f"site_xy must have shape ({n_ch}, 2), got {xy.shape}")
        if not (math.isfinite(float(self.dt)) and float(self.dt) > 0.0):
            raise ValueError(
                f"BinnedInputs.dt must be finite positive, got {self.dt!r}"
            )

    def spatial(self, bounds: Bounds, *, scale: float = 1.0) -> np.ndarray:
        """Project non-negative commensurate channels onto ``(T, 3)`` ``(x, y, a)``."""
        if len(bounds) != 4 or not all(math.isfinite(float(b)) for b in bounds):
            raise ValueError(f"bounds must be 4 finite floats, got {bounds!r}")
        if not (math.isfinite(float(scale)) and float(scale) > 0.0):
            raise ValueError(f"scale must be finite positive, got {scale!r}")
        n_bins, n_ch = self.values.shape
        if n_ch == 0:
            return np.zeros((n_bins, 3), dtype=np.float32)
        if np.any(self.values < -1e-9):
            raise ValueError(
                "BinnedInputs.spatial() requires non-negative values; "
                "signed negative currents are present"
            )
        active_cols = np.any(self.values > 1e-6, axis=0)
        if not np.any(active_cols):
            return np.zeros((n_bins, 3), dtype=np.float32)
        active_units = {self.units[i] for i in range(n_ch) if active_cols[i]}
        if len(active_units) > 1:
            raise ValueError(
                f"Cannot spatially project mixed physical units: "
                f"{sorted(str(u) for u in active_units)!r}"
            )
        if self.site_xy is None:
            raise ValueError(
                "Cannot spatially project BinnedInputs with missing site_xy"
            )
        if not np.all(np.isfinite(self.site_xy[active_cols])):
            raise ValueError(
                "Cannot spatially project active channels with unknown positions"
            )
        xy_safe = np.where(np.isfinite(self.site_xy), self.site_xy, 0.0)
        return spatial_project(self.values, xy_safe, bounds=bounds, scale=float(scale))


def _resolve_input_channels(recording) -> tuple[list[_ChannelDesc], list[Any]]:
    if hasattr(recording, "stimulus_channels"):
        stim_ch = recording.stimulus_channels()
        if not stim_ch:
            return [], []
        full_scales = (
            recording.stimulus_full_scales()
            if hasattr(recording, "stimulus_full_scales")
            else {}
        )
        descs: list[_ChannelDesc] = []
        for i, c in enumerate(stim_ch):
            cid = str(c.get("id", c.get("name", i)))
            kind = str(c.get("kind", "")).lower()
            fs_entry = full_scales.get(cid) or {}
            unit = (
                fs_entry.get("units")
                or (c.get("full_scale") or {}).get("units")
                or c.get("units")
            )
            unit_str = None if unit is None else str(unit)
            shape = c.get("shape") or {}
            if shape.get("kind") != "unplaced" and "x" in shape and "y" in shape:
                xy: tuple[float, float] | None = (float(shape["x"]), float(shape["y"]))
            elif (
                "position" in c
                and c["position"] is not None
                and len(c["position"]) >= 2
            ):
                xy = (float(c["position"][0]), float(c["position"][1]))
            else:
                xy = None

            if kind == "light":
                mode, red = "irradiance", "mean"
            elif kind in ("electrical", "electrode"):
                mode, red = "extracellular", "peak_abs"
            elif kind == "partitioned":
                mode = str(c.get("input_mode", "current"))
                red = "mean"
            else:
                raise ValueError(
                    f"Unsupported RSF stimulus channel kind {kind!r} for {cid!r}"
                )
            descs.append(
                _ChannelDesc(
                    id=cid, unit=unit_str, input_mode=mode, xy=xy, reduction=red
                )
            )
        return descs, []

    from livn.io import MEA, ComposedIO, InputDevices, PartitionedInput, PatternedLight

    io = getattr(recording, "io", None)
    inp = io.inputs if isinstance(io, ComposedIO) else io
    if inp is None:
        return [], []
    devices = list(inp.devices) if isinstance(inp, InputDevices) else [inp]
    descs = []
    for d in devices:
        if isinstance(d, PatternedLight):
            spots = np.asarray(d.spots, dtype=np.float64)
            for row in spots:
                descs.append(
                    _ChannelDesc(
                        id=str(int(row[0])),
                        unit="mW/mm2",
                        input_mode="irradiance",
                        xy=(float(row[1]), float(row[2])),
                        reduction="mean",
                    )
                )
        elif isinstance(d, MEA):
            coords = np.asarray(d.electrode_coordinates, dtype=np.float64)
            for row in coords:
                descs.append(
                    _ChannelDesc(
                        id=str(int(row[0])),
                        unit="uA",
                        input_mode="extracellular",
                        xy=(float(row[1]), float(row[2])),
                        reduction="peak_abs",
                    )
                )
        elif isinstance(d, PartitionedInput):
            centers = d.centers
            for idx, cid in enumerate(d.channel_ids):
                xy = (
                    (float(centers[idx, 0]), float(centers[idx, 1]))
                    if centers is not None
                    else None
                )
                descs.append(
                    _ChannelDesc(
                        id=str(cid),
                        unit=d.input_units,
                        input_mode=d.input_mode,
                        xy=xy,
                        reduction="mean",
                    )
                )
        else:
            raise ValueError(
                f"Unsupported stimulating IO device for bin_inputs: {type(d).__name__}"
            )
    return descs, devices


def spatial_project(
    binned: np.ndarray,
    site_xy: np.ndarray,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Project ``(n_bins, n_sites)`` activity onto ``(n_bins, 3)`` ``(x_norm, y_norm, amp_norm)``."""
    arr = np.asarray(binned, dtype=np.float64)
    xy_sites = np.asarray(site_xy, dtype=np.float64)[:, :2]
    if bounds is None:
        x_lo, x_hi = float(xy_sites[:, 0].min()), float(xy_sites[:, 0].max())
        y_lo, y_hi = float(xy_sites[:, 1].min()), float(xy_sites[:, 1].max())
    else:
        x_lo, x_hi, y_lo, y_hi = bounds
    out = np.zeros((len(arr), 3), dtype=np.float32)
    total_amp = arr.sum(axis=1)
    active = total_amp > 1e-6
    if active.any():
        w = arr[active] / total_amp[active, None]
        xy = w @ xy_sites
        out[active, 0] = (xy[:, 0] - x_lo) / max(x_hi - x_lo, 1e-6) * 2.0 - 1.0
        out[active, 1] = (xy[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6) * 2.0 - 1.0
        out[active, 2] = total_amp[active] / max(scale, 1e-6)
    return out


def bin_inputs(
    recording,
    bin_size: float,
    *,
    start: float = 0.0,
    stop: float | None = None,
    segment: int = 0,
    block_duration: float = 10_000.0,
) -> BinnedInputs:
    """Bin delivered physical stimulus in bounded blocks via :func:`map_blocks`.

    Returns a time-major :class:`BinnedInputs` with physical values
    ``(n_bins, n_channels)`` (mean per bin for light and direct current, peak
    ``|I|`` for charge-balanced electrical pulses), channel IDs, units, cell
    stimulus modes, and site coordinates when known.
    """
    if not (math.isfinite(float(bin_size)) and float(bin_size) > 0.0):
        raise ValueError(f"bin_size must be finite positive, got {bin_size!r}")
    if not (math.isfinite(float(block_duration)) and float(block_duration) > 0.0):
        raise ValueError(
            f"block_duration must be finite positive, got {block_duration!r}"
        )
    if not (math.isfinite(float(start)) and float(start) >= 0.0):
        raise ValueError(f"start must be finite non-negative, got {start!r}")
    if stop is not None and (
        not math.isfinite(float(stop)) or float(stop) <= float(start)
    ):
        raise ValueError(
            f"stop ({stop!r}) must be finite and greater than start ({start!r})"
        )
    fs = float(recording.fs)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"recording.fs must be finite positive, got {fs!r}")
    exact_frames = float(bin_size) * fs / 1000.0
    frames_per_bin = max(1, round(exact_frames))
    if abs(exact_frames - frames_per_bin) > 1e-6:
        raise ValueError(
            f"bin_size={bin_size} ms is not an integer multiple of frame period "
            f"{1000.0 / fs} ms (exact={exact_frames:.6f} frames)"
        )
    f0, f1 = _window_frames(recording, start=float(start), stop=stop, segment=segment)
    n_bins = (f1 - f0) // frames_per_bin
    if n_bins < 1:
        raise ValueError(
            f"window [{f0}, {f1}) frames at {fs} Hz too short for bin_size={bin_size} ms"
        )
    f_end = f0 + n_bins * frames_per_bin
    t0 = float(f0) * 1000.0 / fs

    descs, devices = _resolve_input_channels(recording)
    n_ch = len(descs)
    channel_ids = tuple(d.id for d in descs)
    units = tuple(d.unit for d in descs)
    input_modes = tuple(d.input_mode for d in descs)
    if n_ch == 0 or all(d.xy is None for d in descs):
        site_xy: np.ndarray | None = None
    else:
        site_xy = np.array(
            [d.xy if d.xy is not None else (np.nan, np.nan) for d in descs],
            dtype=np.float64,
        )

    actions = np.zeros((n_bins, n_ch), dtype=np.float32)
    if n_ch == 0:
        return BinnedInputs(
            values=actions,
            channel_ids=channel_ids,
            units=units,
            input_modes=input_modes,
            site_xy=site_xy,
            dt=float(bin_size),
            t0=t0,
        )

    mean_cols = np.array(
        [i for i, d in enumerate(descs) if d.reduction == "mean"], dtype=np.intp
    )
    peak_cols = np.array(
        [i for i, d in enumerate(descs) if d.reduction == "peak_abs"], dtype=np.intp
    )
    has_physical = hasattr(recording, "stimulus_channels")
    write_pos = 0

    from livn.io import PatternedLight

    def _to_physical_non_rsf(raw: np.ndarray) -> np.ndarray:
        if not devices:
            return raw
        out = raw.astype(np.float32, copy=True)
        col = 0
        for d in devices:
            w = int(d.num_channels)
            if isinstance(d, PatternedLight):
                out[:, col : col + w] = np.asarray(
                    d.command_irradiance(out[:, col : col + w]), dtype=np.float32
                )
            col += w
        return out

    def _read_block(f_start: int, f_len: int) -> None:
        nonlocal write_pos
        n_b = f_len // frames_per_bin
        if n_b == 0 or write_pos >= n_bins:
            return
        n_b = min(n_b, n_bins - write_pos)
        read_len = n_b * frames_per_bin
        raw = (
            recording.inputs(segment, f_start, read_len, physical=True)
            if has_physical
            else _to_physical_non_rsf(recording.inputs(segment, f_start, read_len))
        )
        raw_arr = np.asarray(raw, dtype=np.float32)
        if raw_arr.shape != (read_len, n_ch):
            raise ValueError(
                f"recording.inputs returned shape {raw_arr.shape}, expected {(read_len, n_ch)}"
            )
        reshaped = raw_arr.reshape(n_b, frames_per_bin, n_ch)
        dst = actions[write_pos : write_pos + n_b]
        if len(mean_cols) > 0:
            dst[:, mean_cols] = reshaped[:, :, mean_cols].mean(axis=1)
        if len(peak_cols) > 0:
            dst[:, peak_cols] = np.abs(reshaped[:, :, peak_cols]).max(axis=1)
        write_pos += n_b

    raw_block = max(1, round(max(float(block_duration), float(bin_size)) * fs / 1000.0))
    step = max(frames_per_bin, (raw_block // frames_per_bin) * frames_per_bin)
    for f_start, f_len in _iter_frame_blocks(f0, f_end, step=step):
        _read_block(f_start, f_len)
    if write_pos != n_bins:
        raise RuntimeError(f"bin_inputs wrote {write_pos} bins, expected {n_bins}")
    return BinnedInputs(
        values=actions,
        channel_ids=channel_ids,
        units=units,
        input_modes=input_modes,
        site_xy=site_xy,
        dt=float(bin_size),
        t0=t0,
    )


__all__ = [
    "BinnedInputs",
    "Bounds",
    "bin_inputs",
    "bin_spikes",
    "group_sources",
    "map_blocks",
    "spatial_project",
]
