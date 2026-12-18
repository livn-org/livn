"""Pure, memory-bounded transforms over any :class:`livn.data.Recording` duck type."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from livn.io.base import Partition, SpatialPartition
from livn.run import Series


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

    out: list[Any] = []
    pos = f0
    while pos < f1:
        length = min(step, f1 - pos)
        out.append(fn(pos, length))
        pos += length
    return out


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
    # Fast chunked Zarr path for RSF ground-truth spikes without loading all spikes at once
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
        else np.zeros(0, np.int64)
    )
    times = (
        np.asarray(ev.times, dtype=np.float64)
        if ev.times is not None
        else np.zeros(0, np.float64)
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
    """Bin spikes of any :class:`~livn.data.Recording` into a :class:`Series`.

    ``groups`` may be ``None`` (single pooled channel), a
    :class:`livn.io.Partition`, an ``(nx, ny)`` grid tuple, ``"population"``,
    an ``MEA`` / ``PatternedLight``, a 2-D array of site coordinates, or a 1-D
    ``group_of_gid`` integer array. Streams spikes in ``chunk_size`` slices so
    peak memory stays bounded on long recordings.
    """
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


def _stimulus_site_xy(recording) -> tuple[np.ndarray | None, str]:
    """Extract ``(site_xy, modality)`` from RSF stimulus_channels or Recording.io."""
    if hasattr(recording, "stimulus_channels"):
        stim_ch = recording.stimulus_channels()
        if not stim_ch:
            return None, "optical"
        xy = np.array(
            [
                [
                    float(
                        c["shape"]["x"]
                        if "shape" in c and "x" in c["shape"]
                        else c.get("position", [0.0, 0.0])[0]
                    ),
                    float(
                        c["shape"]["y"]
                        if "shape" in c and "y" in c["shape"]
                        else c.get("position", [0.0, 0.0])[1]
                    ),
                ]
                for c in stim_ch
            ],
            dtype=np.float64,
        )
        if any(c.get("kind") in ("electrical", "electrode") for c in stim_ch):
            return xy, "electrical"
        return xy, "optical"

    io = getattr(recording, "io", None)
    inp = getattr(io, "inputs", io)
    if inp is not None:
        if hasattr(inp, "spots"):
            return np.asarray(inp.spots, dtype=np.float64)[:, 1:3], "optical"
        if hasattr(inp, "electrode_coordinates"):
            return (
                np.asarray(inp.electrode_coordinates, dtype=np.float64)[:, 1:3],
                "electrical",
            )
    return None, "optical"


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
    spatial: bool = False,
    bounds: tuple[float, float, float, float] | None = None,
    start: float = 0.0,
    stop: float | None = None,
    segment: int = 0,
    block_duration: float = 10_000.0,
    irradiance_scale: float = 15.0,
    current_scale_uA: float = 25.0,
    somatic_scale: float = 1.0,
    modality: str | None = None,
) -> np.ndarray:
    """Bin delivered stimulus in bounded blocks via :func:`map_blocks`.

    When ``spatial=False`` (default), returns ``(n_bins, n_channels)`` in
    physical units (mean per bin for optical/somatic, peak ``|I|`` for charge-balanced
    electrical pulses). When ``spatial=True``, projects active channels onto
    normalised spatial coordinates ``(n_bins, 3)`` ``(x_norm, y_norm, amp_norm)``.
    """
    fs = float(recording.fs)
    n_samples = int(recording.num_samples(segment))
    total_duration = n_samples * 1000.0 / fs
    t_end = total_duration if stop is None else min(total_duration, float(stop))
    n_bins = int((t_end - start) // bin_size)
    if n_bins < 1:
        raise ValueError(
            f"duration {t_end - start} ms too short for bin_size={bin_size} ms"
        )

    spot_xy, detected_modality = _stimulus_site_xy(recording)
    resolved_modality = detected_modality if modality is None else str(modality).lower()
    if resolved_modality == "somatic_current":
        resolved_modality = "somatic"
    if spot_xy is None:
        return np.zeros((n_bins, 3 if spatial else 0), dtype=np.float32)

    out_cols = 3 if spatial else len(spot_xy)
    actions = np.zeros((n_bins, out_cols), dtype=np.float32)

    if spatial:
        if bounds is None:
            bounds = group_sources(recording, (1, 1), segment=segment).bounds
        scale = (
            current_scale_uA
            if resolved_modality == "electrical"
            else (somatic_scale if resolved_modality == "somatic" else irradiance_scale)
        )

    frames_per_bin = max(1, round(bin_size * fs / 1000.0))
    exact_stop = start + n_bins * bin_size
    has_physical = hasattr(recording, "stimulus_channels")

    def _read_block(f_start: int, f_len: int) -> np.ndarray:
        n_b = f_len // frames_per_bin
        if n_b == 0:
            return np.zeros((0, out_cols), dtype=np.float32)
        read_len = n_b * frames_per_bin
        raw = (
            recording.inputs(segment, f_start, read_len, physical=True)
            if has_physical
            else recording.inputs(segment, f_start, read_len)
        )
        if resolved_modality == "electrical":
            binned = np.abs(raw).reshape(n_b, frames_per_bin, -1).max(axis=1)
        else:
            binned = raw.reshape(n_b, frames_per_bin, -1).mean(axis=1)
        if not spatial:
            return binned.astype(np.float32, copy=False)
        return spatial_project(binned, spot_xy, bounds=bounds, scale=scale)

    chunks = map_blocks(
        recording,
        _read_block,
        block_duration=block_duration,
        start=start,
        stop=exact_stop,
        segment=segment,
        align_frames=frames_per_bin,
    )
    if chunks:
        merged = np.concatenate(chunks, axis=0)
        n_copy = min(len(merged), n_bins)
        actions[:n_copy] = merged[:n_copy]
    return actions


__all__ = [
    "bin_inputs",
    "bin_spikes",
    "group_sources",
    "map_blocks",
    "spatial_project",
]
