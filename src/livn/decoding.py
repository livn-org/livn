import contextlib
import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr
from scipy.signal import butter, filtfilt, welch

from livn.run import Run
from livn.types import Decoding
from livn.utils import P, accepts_keyword


def merged_spikes(signal: Run, env=None) -> tuple[list, list]:
    comm = getattr(env, "comm", None)
    it, tt = signal.spike_ids, signal.spike_times
    all_it = P.gather(it.tolist() if it is not None else [], comm=comm)
    all_tt = P.gather(tt.tolist() if tt is not None else [], comm=comm)

    merged_it: list = []
    merged_tt: list = []
    if all_it and all_tt:
        for ii, ts in zip(all_it, all_tt, strict=False):
            merged_it.extend(ii)
            merged_tt.extend(ts)
    return merged_it, merged_tt


def merged_spike_ids(signal: Run, env=None) -> list:
    comm = getattr(env, "comm", None)
    it = signal.spike_ids
    gathered = P.gather(it.tolist() if it is not None else [], comm=comm)

    merged: list = []
    if gathered:
        for part in gathered:
            merged.extend(part)
    return merged


def merged_spike_times(signal: Run, env=None) -> list:
    comm = getattr(env, "comm", None)
    tt = signal.spike_times
    gathered = P.gather(tt.tolist() if tt is not None else [], comm=comm)

    merged: list = []
    if gathered:
        for part in gathered:
            merged.extend(part)
    return merged


class Slice(Decoding):
    """Slice decoding

    Slices the system response into [start -> stop]

    Args:
        start: Start time in ms (float or int)
        duration: Duration of the slice in ms (float or int)
    """

    start: float = 0.0
    duration: float = Field(validation_alias="stop")

    def __call__(self, signal: Run, env=None):
        return signal.slice(self.start, self.duration)


class ChannelRecording(Decoding):
    root: int = 0
    spikes: bool = True
    voltages: bool = True
    membrane_currents: bool = True
    voltage_gids: list[int] | None = None
    voltage_dt: float | None = None
    voltage_sections: list[str] | None = None

    def setup(self, env):
        if self.spikes:
            env = env.record_spikes()
        if self.voltages:
            options = {
                "gids": self.voltage_gids,
                "sections": self.voltage_sections,
            }
            if self.voltage_dt is not None:
                options["dt"] = self.voltage_dt
            env = env.record_voltage(**options)
        if self.membrane_currents:
            env = env.record_membrane_current()
        return env

    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times
        iv, vv, mp = signal.voltage_ids, signal.voltage, signal.current

        # Per-rank electrode potential, sum-reduced for each channel [n_channels, T].
        if self.membrane_currents and mp is not None:
            p = P.reduce_sum(
                env.potential_recording(conditions=signal.conditions()),
                all=True,
                comm=env.comm,
            )
        else:
            p = None

        if self.spikes:
            cit, ct = env.channel_recording(it, tt)
            cit, ct = P.gather(cit, ct, comm=env.comm, root=self.root)
        else:
            cit, ct = None, None

        if self.voltages:
            iv, vv = P.gather(iv, vv, comm=env.comm, root=self.root)
        else:
            iv, vv = None, None

        if P.is_root(comm=env.comm, root=self.root):
            if self.spikes:
                cit, ct = P.merge(cit, ct)
            if self.voltages:
                iv, vv = P.merge(iv, vv)
            return cit, ct, iv, vv, env.io.channel_ids, p
        return None


class GatherAndMerge(Decoding):
    root: int = 0
    spikes: bool = True
    voltages: bool = True
    membrane_currents: bool = True
    voltage_gids: list[int] | None = None
    voltage_dt: float | None = None
    voltage_sections: list[str] | None = None

    def setup(self, env):
        if self.spikes:
            env = env.record_spikes()
        if self.voltages:
            options = {
                "gids": self.voltage_gids,
                "sections": self.voltage_sections,
            }
            if self.voltage_dt is not None:
                options["dt"] = self.voltage_dt
            env = env.record_voltage(**options)
        if self.membrane_currents:
            env = env.record_membrane_current()
        return env

    def __call__(self, signal: Run, env=None):
        if not self.spikes:
            signal = signal.drop_spikes()
        if not self.voltages:
            signal = signal.drop_voltage()
        if not self.membrane_currents:
            signal = signal.drop_current()

        return signal.gather(comm=env.comm, root=self.root)


class Pipe(Decoding):
    """Decoding stages run in order, each fed the previous stage's result.

    ``context`` (cleared every call) and ``state`` (kept across calls) are shared by the stages.
    A stage whose ``__call__`` accepts ``pipe=`` is passed this pipe.
    """

    stages: list[Callable] = Field(default_factory=list)

    _context: dict = PrivateAttr(default_factory=dict)  # cleared each __call__
    _state: dict = PrivateAttr(default_factory=dict)  # persists across calls

    def __getstate__(self):
        state = super().__getstate__()
        private = state.get("__pydantic_private__", {})
        if private:
            private = dict(private)
            private["_state"] = {}
            private["_context"] = {}
            state["__pydantic_private__"] = private
        return state

    @property
    def context(self) -> dict:
        return self._context

    @property
    def state(self) -> dict:
        return self._state

    def setup(self, env):
        for stage in self.stages:
            if hasattr(stage, "setup"):
                prepared = stage.setup(env)
                if prepared is not None:
                    env = prepared
        return env

    def reset(self, **kwargs):
        for stage in self.stages:
            if hasattr(stage, "reset"):
                return stage.reset(**kwargs)
        return None

    def get_stage(self, stage_type: "type | str") -> Any | None:
        """Return the first matching stage or None

        Note: stage_type may be either a class object or a plain string name
         but matching is done by class name rather than `isinstance` so that
         the lookup is robust against the same module being imported under
         two different paths ('duck-typed override')
        """
        name = stage_type if isinstance(stage_type, str) else stage_type.__name__
        for s in self.stages:
            if type(s).__name__ == name:
                return s
        return None

    def clear(self):
        self._state.clear()

    def save_state(self) -> dict:
        return copy.deepcopy(self._state)

    def restore_state(self, state: dict) -> None:
        self._state = copy.deepcopy(state)
        self._context.clear()

    @contextlib.contextmanager
    def isolated(self):
        saved = self.save_state()
        try:
            yield self
        finally:
            self.restore_state(saved)

    def __call__(self, signal: Run, env=None):
        self._context.clear()
        data = signal
        for stage in self.stages:
            if accepts_keyword(stage, "pipe"):
                result = stage(data, env, pipe=self)
            else:
                result = stage(data, env)
            if result is not None:
                data = result
        if isinstance(data, tuple) and len(data) == 1:
            return data[0]
        return data

    def __repr__(self):
        stage_reprs = ", ".join(repr(s) for s in self.stages)
        return f"Pipe([{stage_reprs}])"


class MeanFiringRate(Decoding):
    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times

        local_count = 0
        local_units = set()
        if tt is not None and it is not None:
            local_count = len(tt)
            local_units = set(it.tolist()) if local_count > 0 else set()

        counts = P.gather(local_count, comm=env.comm)
        unit_sets = P.gather(local_units, comm=env.comm)

        result = None
        if P.is_root(comm=env.comm):
            total_spikes = sum(counts) if counts else local_count
            all_units = set()
            if unit_sets:
                for s in unit_sets:
                    all_units.update(s)
            else:
                all_units = local_units

            n_units = len(all_units) if all_units else 1
            duration_s = self.duration / 1000.0
            rate = total_spikes / (n_units * duration_s + 1e-9)

            result = {
                "rate": float(rate),
                "total_spikes": int(total_spikes),
                "n_units": int(n_units),
                "duration": float(self.duration),
            }

        return P.broadcast(result, comm=env.comm)


class ActiveFraction(Decoding):
    min_spikes: int = 1

    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times

        local_unit_counts = {}
        if tt is not None and it is not None:
            for uid in it:
                uid_int = int(uid)
                local_unit_counts[uid_int] = local_unit_counts.get(uid_int, 0) + 1

        all_counts = P.gather(local_unit_counts, comm=env.comm)

        result = None
        if P.is_root(comm=env.comm):
            merged_counts = {}
            if all_counts:
                for counts in all_counts:
                    for uid, count in counts.items():
                        merged_counts[uid] = merged_counts.get(uid, 0) + count
            else:
                merged_counts = local_unit_counts

            total_units = (
                len(env.system.gids)
                if hasattr(env.system, "gids")
                else len(merged_counts)
            )
            if total_units == 0:
                total_units = 1

            active_units = sum(
                1 for c in merged_counts.values() if c >= self.min_spikes
            )
            silent_units = [
                uid for uid, c in merged_counts.items() if c < self.min_spikes
            ]

            active_fraction = min(1.0, active_units / total_units)

            result = {
                "active_fraction": float(active_fraction),
                "active_units": int(active_units),
                "total_units": int(total_units),
                "silent_units": silent_units,
            }

        return P.broadcast(result, comm=env.comm)


class PopulationRateMetrics(Decoding):
    """Population spike-count statistics in fixed-width bins.

    Returns dict with:
        mean_count
        std_count
        coefficient_of_variation (= std/mean)
        fano_factor (= var/mean)
        bin_size
        n_bins
    """

    bin_size: float = 100.0

    def __call__(self, signal: Run, env=None):
        merged = merged_spike_times(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration = float(self.duration)
            n_bins = max(2, int(duration / self.bin_size))
            if merged:
                counts, _ = np.histogram(merged, bins=n_bins, range=(0.0, duration))
                mean_c = float(counts.mean())
                std_c = float(counts.std())
                cv = std_c / mean_c if mean_c > 0 else 0.0
                fano = (std_c**2) / mean_c if mean_c > 0 else 0.0
            else:
                mean_c = std_c = cv = fano = 0.0

            result = {
                "mean_count": float(mean_c),
                "std_count": float(std_c),
                "coefficient_of_variation": float(cv),
                "fano_factor": float(fano),
                "bin_size": float(self.bin_size),
                "n_bins": int(n_bins),
            }

        return P.broadcast(result, comm=env.comm)


class ISICV(Decoding):
    """Mean per-unit interspike-interval coefficient of variation.

    Returns dict with:
        isi_cv (mean across units with >= min_spikes_per_unit)
        n_units_used
    """

    min_spikes_per_unit: int = 5

    def __call__(self, signal: Run, env=None):
        merged_it, merged_tt = merged_spikes(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            isi_cvs: list = []
            if merged_tt:
                merged_it_arr = np.asarray(merged_it)
                merged_tt_arr = np.asarray(merged_tt)
                unit_ids, inv = np.unique(merged_it_arr, return_inverse=True)
                order = np.argsort(merged_tt_arr)
                t_sorted = merged_tt_arr[order]
                inv_sorted = inv[order]
                for u_idx in range(len(unit_ids)):
                    ts = t_sorted[inv_sorted == u_idx]
                    if len(ts) >= self.min_spikes_per_unit:
                        isi = np.diff(ts)
                        if isi.mean() > 0:
                            isi_cvs.append(float(isi.std() / isi.mean()))

            result = {
                "isi_cv": float(np.mean(isi_cvs)) if isi_cvs else 0.0,
                "n_units_used": len(isi_cvs),
            }

        return P.broadcast(result, comm=env.comm)


class PopulationAutocorrTau(Decoding):
    """Integral autocorrelation timescale of population spike train.

    Estimates tau from the normalized positive-lag ACF of population spike
    counts in `bin_size` bins, using the integral-timescale formula
    ``tau = bin_size * (1 + 2 * sum(positive_lags))`` truncated at the first
    non-positive lag and clamped to ``[bin_size, max_lag]``.

    Use a `bin_size` that is small relative to the expected timescale so
    short-time autocorrelation is actually resolvable.

    Returns dict with:
        pop_autocorr_tau
        bin_size
        max_lag
    """

    bin_size: float = 10.0
    max_lag: float = 5000.0

    def __call__(self, signal: Run, env=None):
        merged = merged_spike_times(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration = float(self.duration)
            tau = float(self.bin_size)
            n_bins = max(2, int(duration / self.bin_size))
            if merged and n_bins > 8:
                counts, _ = np.histogram(merged, bins=n_bins, range=(0.0, duration))
                mean_c = float(counts.mean())
                std_c = float(counts.std())
                if std_c > 0:
                    x = counts.astype(np.float64) - mean_c
                    n = len(x)
                    fft_len = 1 << int(np.ceil(np.log2(2 * n)))
                    F = np.fft.rfft(x, n=fft_len)
                    acf_full = np.fft.irfft(F * np.conj(F), n=fft_len)[:n]
                    acf = acf_full / acf_full[0]
                    max_lag = min(n - 1, int(self.max_lag / self.bin_size))
                    pos = acf[1 : max_lag + 1]
                    nonpos = np.where(pos <= 0)[0]
                    cutoff = int(nonpos[0]) if len(nonpos) > 0 else len(pos)
                    if cutoff > 0:
                        tau = float(self.bin_size * (1.0 + 2.0 * pos[:cutoff].sum()))
                    tau = float(np.clip(tau, self.bin_size, self.max_lag))

            result = {
                "pop_autocorr_tau": float(tau),
                "bin_size": float(self.bin_size),
                "max_lag": float(self.max_lag),
            }

        return P.broadcast(result, comm=env.comm)


class BurstRate(Decoding):
    """Network burst rate (Hz) via robust threshold on binned counts.

    A bin is flagged as a burst when its spike count exceeds
    ``max(median + mad_k * 1.4826 * MAD, max(min_floor, min_floor_fraction * n_units))``.
    Contiguous bursting bins are collapsed into a single burst event.

    Returns dict with:
        burst_rate
        n_bursts
        threshold
        onsets (when each burst started, in ms from the window start)
    """

    bin_size: float = 50.0
    mad_k: float = 5.0
    min_floor_fraction: float = 0.15
    min_floor: float = 3.0

    def __call__(self, signal: Run, env=None):
        merged_it, merged_tt = merged_spikes(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration = float(self.duration)
            burst_rate = 0.0
            n_bursts = 0
            threshold = 0.0
            onsets = []
            if merged_tt:
                n_units = max(1, len(set(merged_it)))
                n_bins = max(1, int(duration / self.bin_size))
                counts, _ = np.histogram(merged_tt, bins=n_bins, range=(0.0, duration))
                median = float(np.median(counts))
                mad = float(np.median(np.abs(counts - median))) or 1.0
                robust_t = median + self.mad_k * 1.4826 * mad
                floor = max(self.min_floor, self.min_floor_fraction * n_units)
                threshold = max(robust_t, floor)
                burst_bins = counts >= threshold
                rises = np.flatnonzero(
                    np.diff(np.concatenate([[0], burst_bins.astype(int)])) == 1
                )
                onsets = [float(i) * self.bin_size for i in rises]
                n_bursts = len(rises)
                burst_rate = n_bursts / (duration / 1000.0)

            result = {
                "burst_rate": float(burst_rate),
                "n_bursts": int(n_bursts),
                "threshold": float(threshold),
                "onsets": list(onsets),
            }

        return P.broadcast(result, comm=env.comm)


class BurstAnatomy(Decoding):
    """Measure the shape of network bursts in a spike raster.

    Nearby suprathreshold runs are merged before measuring burst width,
    spikes per participating unit, normalized peak rate, recruitment, and
    inter-burst interval CV. Shape metrics are NaN when unmeasured.
    """

    bin_size: float = 5.0
    merge: float = 200.0
    mad_k: float = 5.0
    min_floor_fraction: float = 0.25
    min_floor: float = 3.0
    pre: float = 100.0
    post: float = 200.0

    def _decode(self, it, tt, n_units: int) -> dict:
        empty = {
            "burst_width": float("nan"),
            "spikes_per_unit_per_burst": float("nan"),
            "burst_onset_peak": float("nan"),
            "units_recruited_per_burst": float("nan"),
            "burst_interval_cv": float("nan"),
            "n_bursts": 0,
            "burst_threshold": 0.0,
            "peak_bin_rate": 0.0,
            "burst_spike_fraction": 0.0,
        }

        it = np.asarray(it)
        tt = np.asarray(tt, dtype=np.float64)
        n_units = max(int(n_units), 1)
        duration = float(self.duration)
        if tt.size == 0 or duration <= 0.0:
            return empty

        n_bins = max(1, int(duration // self.bin_size))
        counts, _ = np.histogram(tt, bins=n_bins, range=(0.0, n_bins * self.bin_size))
        empty["peak_bin_rate"] = float(counts.max()) / n_units

        median = float(np.median(counts))
        mad = float(np.median(np.abs(counts - median))) or 1.0
        floor = max(float(self.min_floor), self.min_floor_fraction * n_units)
        threshold = max(median + self.mad_k * 1.4826 * mad, floor)
        empty["burst_threshold"] = float(threshold)

        bursting = counts >= threshold
        if not bursting.any():
            return empty

        edges = np.diff(np.concatenate([[0], bursting.astype(np.int8), [0]]))
        starts = np.flatnonzero(edges == 1)
        stops = np.flatnonzero(edges == -1)

        spans: list[list[float]] = []
        for start, stop in zip(starts, stops, strict=True):
            b0 = float(start * self.bin_size)
            b1 = float(stop * self.bin_size)
            if spans and b0 - spans[-1][1] < self.merge:
                spans[-1][1] = b1
            else:
                spans.append([b0, b1])

        order = np.argsort(tt, kind="stable")
        it, tt = it[order], tt[order]

        widths, per_unit, peaks, recruited = [], [], [], []
        onsets = [span[0] for span in spans]
        in_bursts = 0
        previous_hi = 0.0
        for index, (b0, b1) in enumerate(spans):
            lo = max(0.0, b0 - self.pre, previous_hi)
            hi = min(duration, b1 + self.post)
            if index + 1 < len(spans):
                hi = min(hi, max(lo, spans[index + 1][0] - self.pre))
            previous_hi = hi
            window = (tt >= lo) & (tt < hi)
            n_spikes = int(window.sum())
            if n_spikes == 0:
                continue
            in_bursts += n_spikes

            bins = max(1, round((hi - lo) / self.bin_size))
            profile, _ = np.histogram(
                tt[window], bins=bins, range=(lo, lo + bins * self.bin_size)
            )
            peak = float(profile.max())
            above = np.flatnonzero(profile >= peak / 2.0)
            widths.append(float(above[-1] - above[0] + 1) * self.bin_size)
            peaks.append(peak / n_units)

            participating = int(np.unique(it[window]).size)
            per_unit.append(n_spikes / max(participating, 1))
            recruited.append(participating / n_units)

        if not widths:
            return empty

        intervals = np.diff(np.asarray(onsets, dtype=np.float64))
        interval_cv = float("nan")
        if intervals.size >= 2 and intervals.mean() > 0.0:
            interval_cv = float(intervals.std() / intervals.mean())

        return {
            "burst_width": float(np.mean(widths)),
            "spikes_per_unit_per_burst": float(np.mean(per_unit)),
            "burst_onset_peak": float(np.mean(peaks)),
            "units_recruited_per_burst": float(np.mean(recruited)),
            "burst_interval_cv": interval_cv,
            "n_bursts": len(widths),
            "burst_threshold": float(threshold),
            "peak_bin_rate": empty["peak_bin_rate"],
            "burst_spike_fraction": float(in_bursts) / float(tt.size),
        }

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        merged_it, merged_tt = merged_spikes(signal, env)

        result = None
        if P.is_root(comm=comm):
            gids = getattr(getattr(env, "system", None), "gids", None)
            result = self._decode(
                merged_it,
                merged_tt,
                len(gids) if gids is not None else len(set(merged_it)),
            )

        return P.broadcast(result, comm=comm)


class RecruitmentOrder(Decoding):
    """Position of units in a burst

    - ``unit_participation``: median over units of the share of bursts with a
      spike within `window` of the peak.
    - ``unit_between_rate``: median rate further than `quiet` from every
      peak.
    - ``order_spread``: the SD across units of their reproducible typical
      time.
    - ``order_reliability``: Spearman of the even and odd centroids.
    - ``unit_spikes_per_burst``: median over units of spikes per joined burst.
    - ``unit_active_between_fraction``: share of units firing at least
      `active_rate` between bursts
    - ``between_time_rho``: Spearman, over units, of the rate between bursts
      against the typical time in the burst.
    """

    bin_size: float = 10.0
    mad_k: float = 5.0
    floor_fraction: float = 0.05
    min_floor: float = 3.0
    merge: float = 100.0
    window: float = 150.0
    quiet: float = 300.0
    min_unit_spikes: int = 5
    active_rate: float = 0.1

    def burst_peaks(self, tt, n_units: int | None = None) -> np.ndarray:
        """Burst peak times (ms) of merged spikes from `n_units` units."""
        tt = np.sort(np.asarray(tt, dtype=np.float64))
        n_bins = max(1, int(float(self.duration) // self.bin_size))
        counts, _ = np.histogram(tt, bins=n_bins, range=(0.0, n_bins * self.bin_size))
        return self._peaks(tt, counts, n_units)

    def _peaks(self, tt, counts, n_units=None) -> np.ndarray:
        if n_units is None:
            n_units = 1
        median = float(np.median(counts))
        mad = float(np.median(np.abs(counts - median))) or 1.0
        threshold = max(
            median + self.mad_k * 1.4826 * mad,
            self.floor_fraction * n_units,
            self.min_floor,
        )
        hi = counts >= threshold
        edges = np.diff(np.concatenate([[0], hi.astype(np.int8), [0]]))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        spans: list[list[float]] = []
        for a, b in zip(starts, stops, strict=True):
            b0, b1 = a * self.bin_size, b * self.bin_size
            if spans and b0 - spans[-1][1] < self.merge:
                spans[-1][1] = b1
            else:
                spans.append([b0, b1])
        peaks = []
        for b0, b1 in spans:
            m = (tt >= b0 - 50.0) & (tt < b1 + 50.0)
            lo = b0 - 50.0
            prof, _ = np.histogram(
                tt[m], bins=max(1, int((b1 - b0 + 100.0) // 5.0)), range=(lo, b1 + 50.0)
            )
            peaks.append(lo + 5.0 * (int(np.argmax(prof)) + 0.5))
        return np.unique(np.asarray(peaks, dtype=np.float64))

    def _decode(self, it, tt, n_units: int | None = None, peaks=None) -> dict:
        it = np.asarray(it)
        tt = np.asarray(tt, dtype=np.float64)
        nan = float("nan")
        out = {
            "n_bursts": 0,
            "unit_participation": nan,
            "unit_between_rate": nan,
            "order_spread": nan,
            "order_reliability": nan,
            "unit_spikes_per_burst": nan,
            "unit_active_between_fraction": nan,
            "between_time_rho": nan,
        }
        units = [np.sort(tt[it == u]) for u in np.unique(it)]
        units = [s for s in units if len(s) >= self.min_unit_spikes]
        if not units:
            return out
        if peaks is None:
            n = len(units) if n_units is None else int(n_units)
            n_bins = max(1, int(float(self.duration) // self.bin_size))
            allt = np.sort(np.concatenate(units))
            counts, _ = np.histogram(
                allt, bins=n_bins, range=(0.0, n_bins * self.bin_size)
            )
            peaks = self._peaks(allt, counts, n)
        else:
            peaks = np.unique(np.asarray(peaks, dtype=np.float64))
        out["n_bursts"] = len(peaks)
        if len(peaks) == 0:
            return out

        duration = float(self.duration)
        covered = (
            (
                np.minimum(peaks + self.quiet, duration)
                - np.maximum(peaks - self.quiet, 0.0)
            )
            .clip(0)
            .sum()
        )
        free_s = max(duration - covered, 0.0) / 1000.0
        participation, between, per_burst = [], [], []
        for s in units:
            a = np.searchsorted(s, peaks - self.window)
            b = np.searchsorted(s, peaks + self.window)
            participation.append(float(np.mean(b > a)))
            joined = (b - a)[b > a]
            per_burst.append(float(joined.mean()) if joined.size else nan)
            j = np.searchsorted(peaks, s)
            near = np.zeros(len(s), bool)
            for k in (j - 1, j):
                ok = (k >= 0) & (k < len(peaks))
                near[ok] |= np.abs(s[ok] - peaks[k[ok]]) < self.quiet
            between.append(float((~near).sum()) / free_s if free_s > 0 else nan)
        out["unit_participation"] = float(np.median(participation))
        out["unit_spikes_per_burst"] = float(np.nanmedian(per_burst))
        if free_s > 0:
            out["unit_between_rate"] = float(np.nanmedian(between))
            out["unit_active_between_fraction"] = float(
                np.mean(np.asarray(between) >= self.active_rate)
            )
        if len(peaks) < 4:
            return out

        edges = np.arange(-self.window, self.window + 5.0, 5.0)
        mids = 0.5 * (edges[1:] + edges[:-1])

        def centroid(s, rate, chosen):
            a = np.searchsorted(s, chosen - self.window)
            b = np.searchsorted(s, chosen + self.window)
            rel = np.concatenate(
                [s[x:y] - p for x, y, p in zip(a, b, chosen, strict=True)]
            )
            h = np.histogram(rel, edges)[0] - rate * 0.005 * len(chosen)
            h = h.clip(0)
            return float((h * mids).sum() / h.sum()) if h.sum() >= 2 else nan

        even, odd = peaks[0::2], peaks[1::2]
        c1 = np.array(
            [
                centroid(s, 0.0 if np.isnan(r) else r, even)
                for s, r in zip(units, between, strict=True)
            ]
        )
        c2 = np.array(
            [
                centroid(s, 0.0 if np.isnan(r) else r, odd)
                for s, r in zip(units, between, strict=True)
            ]
        )
        ok = ~np.isnan(c1) & ~np.isnan(c2)
        from scipy.stats import spearmanr

        if ok.sum() >= 5:
            cov = float(np.cov(c1[ok], c2[ok])[0, 1])
            out["order_spread"] = float(np.sqrt(max(cov, 0.0)))
            out["order_reliability"] = float(spearmanr(c1[ok], c2[ok])[0])
        if free_s > 0:
            # all spikes, background included: when a unit fires around a burst
            rate = np.asarray(between, dtype=float)
            typical = np.array([centroid(s, 0.0, peaks) for s in units])
            usable = ~np.isnan(typical) & ~np.isnan(rate)
            if usable.sum() >= 5 and (rate[usable] >= self.active_rate).sum() >= 3:
                out["between_time_rho"] = float(
                    spearmanr(rate[usable], typical[usable])[0]
                )
        return out

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        merged_it, merged_tt = merged_spikes(signal, env)
        result = None
        if P.is_root(comm=comm):
            result = self._decode(merged_it, merged_tt)
        return P.broadcast(result, comm=comm)


class UnitCoordination(Decoding):
    """How a population's rate is spread over its units.

    - ``unit_rate_median``, ``unit_rate_cv``: across units.
    - ``unit_top10_share``: share of all spikes fired by the top `top_fraction`
      of units.
    - ``unit_corr_median``: median pairwise correlation of `bin_size` counts,
      over the units firing at least `min_rate` (NaN under `min_corr_units`).
    - ``coordination_excess``: multi-unit events (>= `event_units` units within
      `event`, then `event_dead` dead) against the same spikes each
      jittered uniformly by +-`jitter`, as (observed + 1) / (jittered + 1).
    """

    bin_size: float = 50.0
    min_rate: float = 0.2
    min_corr_units: int = 3
    top_fraction: float = 0.1
    event_units: int = 3
    event: float = 20.0
    event_dead: float = 100.0
    jitter: float = 500.0
    seed: int = 0

    def _events(self, it, tt) -> int:
        order = np.argsort(tt, kind="stable")
        t, u = np.asarray(tt, dtype=float)[order], np.asarray(it)[order]
        count, i = 0, 0
        while i < len(t):
            j = np.searchsorted(t, t[i] + self.event)
            if len(np.unique(u[i:j])) >= self.event_units:
                count += 1
                i = np.searchsorted(t, t[i] + self.event_dead)
            else:
                i += 1
        return count

    def decode(self, it, tt, units) -> dict:
        it = np.asarray(it, dtype=np.int64)
        tt = np.asarray(tt, dtype=np.float64)
        duration = float(self.duration)
        rates = np.array([np.sum(it == u) for u in units], dtype=float) / (
            duration / 1000.0
        )
        nan = float("nan")
        out = {
            "unit_rate_median": nan,
            "unit_rate_cv": nan,
            "unit_top10_share": nan,
            "unit_corr_median": nan,
            "coordination_excess": nan,
        }
        if not len(rates) or rates.sum() <= 0:
            return out
        top = np.sort(rates)[::-1]
        keep = max(1, int(len(top) * self.top_fraction))
        out["unit_rate_median"] = float(np.median(rates))
        out["unit_rate_cv"] = float(rates.std() / rates.mean())
        out["unit_top10_share"] = float(top[:keep].sum() / top.sum())
        edges = np.arange(0.0, duration + self.bin_size, self.bin_size)
        active = [u for u, r in zip(units, rates, strict=True) if r >= self.min_rate]
        if len(active) >= self.min_corr_units:
            counts = np.array(
                [np.histogram(tt[it == u], edges)[0] for u in active], float
            )
            cc = np.corrcoef(counts)
            out["unit_corr_median"] = float(
                np.nanmedian(cc[np.triu_indices(len(active), 1)])
            )
        rng = np.random.default_rng(self.seed)
        jittered = tt + rng.uniform(-self.jitter, self.jitter, len(tt))
        out["coordination_excess"] = float(
            (self._events(it, tt) + 1) / (self._events(it, jittered) + 1)
        )
        return out

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        merged_it, merged_tt = merged_spikes(signal, env)
        result = None
        if P.is_root(comm=comm):
            units = [int(g) for g in env.system.gids]
            result = self.decode(
                merged_it if merged_it is not None else [],
                merged_tt if merged_tt is not None else [],
                units,
            )
        return P.broadcast(result, comm=comm)


class PeakSynchrony(Decoding):
    """Peak fraction of active units co-firing in a single `bin_size` bin.

    Returns dict with:
        max_synchronous_peak
        max_bin_count
        n_active_units
    """

    bin_size: float = 2.0

    def __call__(self, signal: Run, env=None):
        merged_it, merged_tt = merged_spikes(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration = float(self.duration)
            peak = 0.0
            max_count = 0
            n_active = 0
            if merged_tt:
                n_active = len(set(merged_it))
                n_bins = max(1, int(duration / self.bin_size))
                counts, _ = np.histogram(merged_tt, bins=n_bins, range=(0.0, duration))
                max_count = int(np.max(counts))
                if n_active > 0:
                    peak = float(max_count) / float(n_active)

            result = {
                "max_synchronous_peak": float(peak),
                "max_bin_count": int(max_count),
                "n_active_units": int(n_active),
            }

        return P.broadcast(result, comm=env.comm)


class PairwiseChannelCorrelation(Decoding):
    """Mean pairwise Pearson correlation across per-unit binned spike counts.

    Returns dict with:
        mean_pairwise_correlation
        n_pairs
    """

    bin_size: float = 20.0
    min_units: int = 2

    def __call__(self, signal: Run, env=None):
        merged_it, merged_tt = merged_spikes(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration = float(self.duration)
            mean_corr = 0.0
            n_pairs = 0
            if merged_tt:
                merged_it_arr = np.asarray(merged_it)
                merged_tt_arr = np.asarray(merged_tt)
                n_bins = max(1, int(duration / self.bin_size))
                unit_ids = np.unique(merged_it_arr)
                rows = []
                for uid in unit_ids:
                    ts = merged_tt_arr[merged_it_arr == uid]
                    counts, _ = np.histogram(ts, bins=n_bins, range=(0.0, duration))
                    rows.append(counts)
                if len(rows) >= self.min_units:
                    M = np.asarray(rows, dtype=np.float64)
                    stds = M.std(axis=1)
                    valid = stds > 0
                    if int(valid.sum()) >= self.min_units:
                        Mv = M[valid]
                        Mv = (Mv - Mv.mean(axis=1, keepdims=True)) / Mv.std(
                            axis=1, keepdims=True
                        )
                        C = (Mv @ Mv.T) / Mv.shape[1]
                        iu = np.triu_indices(C.shape[0], k=1)
                        if iu[0].size > 0:
                            mean_corr = float(np.mean(C[iu]))
                            n_pairs = int(iu[0].size)

            result = {
                "mean_pairwise_correlation": float(mean_corr),
                "n_pairs": int(n_pairs),
            }

        return P.broadcast(result, comm=env.comm)


class PerUnitFiringRate(Decoding):
    """Per-unit firing rates (Hz) and summary statistics.

    Returns dict with:
        per_unit_rates
        max_rate
        min_rate
        mean_rate
        rate_cv
        n_units
    """

    def __call__(self, signal: Run, env=None):
        merged = merged_spike_ids(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            duration_s = float(self.duration) / 1000.0
            rates: dict = {}
            if merged:
                arr = np.asarray(merged)
                uids, counts = np.unique(arr, return_counts=True)
                rates = {
                    int(u): float(c / duration_s)
                    for u, c in zip(uids, counts, strict=False)
                }

            rate_arr = np.asarray(list(rates.values())) if rates else np.array([])
            result = {
                "per_unit_rates": rates,
                "max_rate": float(rate_arr.max()) if rate_arr.size else 0.0,
                "min_rate": float(rate_arr.min()) if rate_arr.size else 0.0,
                "mean_rate": (float(rate_arr.mean()) if rate_arr.size else 0.0),
                "rate_cv": (
                    float(rate_arr.std() / rate_arr.mean())
                    if rate_arr.size and rate_arr.mean() > 0
                    else 0.0
                ),
                "n_units": int(rate_arr.size),
            }

        return P.broadcast(result, comm=env.comm)


class PopulationFiringRates(Decoding):
    """Mean firing rate (Hz) per simulated population.

    Buckets spike gids by ``system.population_ranges`` and divides
    each population's spike count by (simulated cells in that population x seconds).
    The denominator uses env.cells, so it is correct under ``selection()``
    subsampling. Returns ``{"rates": {pop: Hz}}``.
    """

    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times

        ranges = env.system.population_ranges
        pops = sorted(ranges, key=lambda p: ranges[p][0])  # ascending start gid
        starts = np.array([ranges[p][0] for p in pops], dtype=np.int64)
        ends = np.array([ranges[p][0] + ranges[p][1] for p in pops], dtype=np.int64)

        # local spike counts per population (vectorized gid -> population bucket)
        spikes = np.zeros(len(pops), dtype=np.int64)
        if it is not None and tt is not None and len(it):
            gids = np.asarray(it, dtype=np.int64)
            idx = np.searchsorted(starts, gids, side="right") - 1
            valid = (idx >= 0) & (gids < ends[idx])
            spikes += np.bincount(idx[valid], minlength=len(pops))

        # local simulated cell count per population (correct under selection())
        cells = np.array([len(env.cells.get(p, {})) for p in pops], dtype=np.int64)

        # reduce both across ranks in one Allreduce
        spikes, cells = P.reduce_sum(spikes, cells, all=True, comm=env.comm)

        duration_s = float(self.duration) / 1000.0
        return {
            "rates": {
                p: float(s / (c * duration_s + 1e-9))
                for p, s, c in zip(pops, spikes, cells, strict=False)
                if c > 0
            }
        }


class PopulationActiveFraction(Decoding):
    """Fraction of a population's cells firing per time bin, per population.

    Each cell counts once per bin however often it fires, so the fraction is
    over cells rather than spikes. The denominator is the population's
    simulated cell count (``env.cells``), so it stays correct under
    ``selection()``. Returns the mean and standard deviation across bins as
    ``{"mean_active_fraction": {pop: f}, "std_active_fraction": {pop: f}}``.

    Unlike :class:`ActiveFraction`, which asks whether a cell was ever active
    over the whole window, this resolves activity in time. A population where
    every cell fires once is very different from one where a tenth of it fires
    ten times.
    """

    bin_size: float = 50.0

    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times

        ranges = env.system.population_ranges
        pops = sorted(ranges, key=lambda p: ranges[p][0])  # ascending start gid
        starts = np.array([ranges[p][0] for p in pops], dtype=np.int64)
        ends = np.array([ranges[p][0] + ranges[p][1] for p in pops], dtype=np.int64)

        n_bins = max(1, round(float(self.duration) / self.bin_size))
        active = np.zeros((len(pops), n_bins), dtype=np.int64)

        if it is not None and tt is not None and len(it):
            gids = np.asarray(it, dtype=np.int64)
            times = np.asarray(tt, dtype=np.float64)
            pop_idx = np.searchsorted(starts, gids, side="right") - 1
            bin_idx = np.floor(times / self.bin_size).astype(np.int64)
            valid = (
                (pop_idx >= 0)
                & (gids < ends[np.clip(pop_idx, 0, len(pops) - 1)])
                & (bin_idx >= 0)
                & (bin_idx < n_bins)
            )
            # collapse repeat spikes of one cell within one bin to a single count
            cell_bins = np.unique(
                np.stack([pop_idx[valid], bin_idx[valid], gids[valid]]), axis=1
            )
            np.add.at(active, (cell_bins[0], cell_bins[1]), 1)

        cells = np.array([len(env.cells.get(p, {})) for p in pops], dtype=np.int64)
        active, cells = P.reduce_sum(active, cells, all=True, comm=env.comm)

        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        peak: dict[str, float] = {}
        ratio: dict[str, float] = {}
        for i, p in enumerate(pops):
            count = int(cells[i])
            if count <= 0:
                continue
            fraction = np.asarray(active[i], dtype=np.float64) / count
            mean[p] = float(fraction.mean())
            std[p] = float(fraction.std())
            peak[p] = float(fraction.max())
            ratio[p] = float(peak[p] / mean[p]) if mean[p] > 0 else 0.0

        return {
            "mean_active_fraction": mean,
            "std_active_fraction": std,
            "peak_active_fraction": peak,
            "participation_ratio": ratio,
            "bin_size": float(self.bin_size),
            "n_bins": int(n_bins),
        }


def baks(spike_times, time, alpha: float = 4.77, beta: float | None = None):
    """Bayesian Adaptive Kernel Smoother rate estimate.

    Kernel smoothing with a bandwidth inferred per time point under a Bayesian
    prior, after Ahmadi et al. (https://github.com/nurahmadi/BAKS).

    Args:
        spike_times: Spike times in ms
        time: Time points to estimate the rate at, in ms
        alpha: Shape parameter of the bandwidth prior
        beta: Scale parameter; ``None`` uses the reference default
            ``n_spikes ** 0.42``

    Returns:
        ``(rate, h)`` rate in Hz at each time point, and the adaptive
        bandwidth used there in ms
    """
    from scipy.special import gamma

    # the estimator is defined in seconds (its prior scale is 1/b s^2)
    spikes = np.asarray(spike_times, dtype=np.float64).reshape(-1) / 1000.0
    t = np.asarray(time, dtype=np.float64).reshape(-1) / 1000.0
    n = spikes.size
    if n == 0:
        return np.zeros_like(t), np.zeros_like(t)

    b = float(n) ** (0.42 if beta is None else float(beta))

    # (n_spikes, n_time)
    delta = t[None, :] - spikes[:, None]
    base = delta**2 / 2.0 + 1.0 / b
    h = (gamma(alpha) / gamma(alpha + 0.5)) * (
        (base ** (-alpha)).sum(axis=0) / (base ** (-alpha - 0.5)).sum(axis=0)
    )

    # kernels are evaluated only within 6 bandwidths, as in the reference
    within = np.abs(delta) <= 6.0 * h[None, :]
    exponent = np.full(delta.shape, -np.inf)
    scale = np.broadcast_to(h[None, :], delta.shape)
    exponent[within] = -(delta[within] ** 2) / (2.0 * scale[within] ** 2)
    rate = ((1.0 / (np.sqrt(2.0 * np.pi) * h[None, :])) * np.exp(exponent)).sum(axis=0)

    return rate, h * 1000.0


class PopulationSpikeDensity(Decoding):
    """Per-population rate and activity features from a spike-density estimate.

    Each cell's rate is estimated with :func:`baks` on ``temporal_resolution``
    bins over the window, and the population features are reduced from those
    estimates in a way a spike count cannot reproduce:

    - ``mean_rate`` averages over active cells only. A cell counts as active
      when its mean estimated rate is above zero, which needs at least two
      spikes in the window (one spike leaves the estimate identically zero), so
      a population where a tenth of the cells fire fast does not read as a slow
      population.
    - ``mean_rate_population`` averages the same per-cell estimates over every
      simulated cell, silent ones included.
    - ``fraction_active`` is those active cells over the population's simulated
      cell count.
    - ``mean/std_fraction_active_per_bin`` interpolate each cell's rate onto
      ``stability_resolution`` bins and count it active in a bin when the
      estimate there reaches ``active_threshold``. Unlike
      :class:`PopulationActiveFraction`, which asks whether a cell spiked in a
      bin, this asks whether the smoothed rate says it was firing so a cell
      stays active across the gaps between its spikes.
    - ``rate_cv`` is ``std/mean`` of that per-bin fraction: how steadily the
      population fires.

    Returns each as ``{population: value}``, plus ``n_total``/``n_active``.
    """

    temporal_resolution: float = 2.0
    stability_resolution: float = 2.0
    active_threshold: float | dict[str, float] = 0.01
    baks_alpha: float = 4.77
    baks_beta: float | None = None

    def _thresholds(self, pops: list[str]) -> np.ndarray:
        if isinstance(self.active_threshold, dict):
            unknown = sorted(set(self.active_threshold) - set(pops))
            if unknown:
                raise ValueError(
                    f"active_threshold names {unknown}, which the system has no "
                    f"population for; it has {sorted(pops)}"
                )
            return np.array(
                [float(self.active_threshold.get(p, 0.0)) for p in pops],
                dtype=np.float64,
            )
        return np.full(len(pops), float(self.active_threshold), dtype=np.float64)

    def __call__(self, signal: Run, env=None):
        it, tt = signal.spike_ids, signal.spike_times

        ranges = env.system.population_ranges
        pops = sorted(ranges, key=lambda p: ranges[p][0])  # ascending start gid
        starts = np.array([ranges[p][0] for p in pops], dtype=np.int64)
        ends = np.array([ranges[p][0] + ranges[p][1] for p in pops], dtype=np.int64)

        time_bins = np.arange(0.0, float(self.duration), self.temporal_resolution)
        if time_bins.size < 2:
            raise ValueError(
                f"a {self.duration} ms window holds fewer than two "
                f"{self.temporal_resolution} ms density bins"
            )

        t_start, t_stop = float(time_bins[0]), float(time_bins[-1])
        stability_bins = np.arange(
            t_start, t_stop + self.temporal_resolution, self.stability_resolution
        )
        centers = stability_bins + self.stability_resolution / 2.0

        thresholds = self._thresholds(pops)
        n_active = np.zeros(len(pops), dtype=np.int64)
        rate_sum = np.zeros(len(pops), dtype=np.float64)
        active_per_bin = np.zeros((len(pops), centers.size), dtype=np.int64)

        if it is not None and tt is not None and len(it):
            gids = np.asarray(it, dtype=np.int64)
            times = np.asarray(tt, dtype=np.float64)
            keep = (times >= t_start) & (times <= t_stop)
            gids, times = gids[keep], times[keep]

            order = np.argsort(gids, kind="stable")
            gids, times = gids[order], times[order]
            unique, offsets = np.unique(gids, return_index=True)
            trains = np.split(times, offsets[1:])
            pop_of = np.searchsorted(starts, unique, side="right") - 1

            for k, gid in enumerate(unique):
                i = int(pop_of[k])
                if i < 0 or gid >= ends[i]:
                    continue
                spikes = trains[k]
                if spikes.size < 2:
                    continue
                rate = baks(
                    spikes,
                    time_bins,
                    alpha=self.baks_alpha,
                    beta=self.baks_beta,
                )[0]
                mean_rate = float(rate.mean())
                if mean_rate > 0.0:
                    n_active[i] += 1
                    rate_sum[i] += mean_rate
                interpolated = np.interp(centers, time_bins, rate)
                active_per_bin[i] += interpolated >= thresholds[i]

        cells = np.array([len(env.cells.get(p, {})) for p in pops], dtype=np.int64)
        n_active, rate_sum, active_per_bin, cells = P.reduce_sum(
            n_active, rate_sum, active_per_bin, cells, all=True, comm=env.comm
        )

        mean_rate: dict = {}
        mean_rate_population: dict = {}
        fraction_active: dict = {}
        mean_fraction: dict = {}
        std_fraction: dict = {}
        rate_cv: dict = {}
        totals: dict = {}
        actives: dict = {}
        for i, p in enumerate(pops):
            total = int(cells[i])
            if total <= 0:
                continue
            active = int(n_active[i])
            totals[p] = total
            actives[p] = active
            mean_rate[p] = float(rate_sum[i] / active) if active else 0.0
            mean_rate_population[p] = float(rate_sum[i] / total)
            fraction_active[p] = active / total
            fraction = np.asarray(active_per_bin[i], dtype=np.float64) / total
            mean_fraction[p] = float(fraction.mean())
            std_fraction[p] = float(fraction.std())
            rate_cv[p] = (
                float(std_fraction[p] / mean_fraction[p]) if mean_fraction[p] else 0.0
            )

        return {
            "mean_rate": mean_rate,
            "mean_rate_population": mean_rate_population,
            "fraction_active": fraction_active,
            "mean_fraction_active_per_bin": mean_fraction,
            "std_fraction_active_per_bin": std_fraction,
            "rate_cv": rate_cv,
            "n_total": totals,
            "n_active": actives,
        }


class Stability(Decoding):
    tail: float = 1000.0
    max_rate: float = 20.0
    min_rate: float = 0.05
    bin_size: float = 100.0

    def __call__(self, signal: Run, env=None):
        merged_spikes_ = merged_spike_times(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            merged_spikes = merged_spikes_

            merged_spikes = np.array(merged_spikes) if merged_spikes else np.array([])

            duration = float(self.duration)
            n_bins = max(1, int(duration / self.bin_size))
            bin_edges = np.linspace(0, duration, n_bins + 1)

            if len(merged_spikes) > 0:
                hist, _ = np.histogram(merged_spikes, bins=bin_edges)
                rates = hist / (self.bin_size / 1000.0)  # Convert to Hz
            else:
                rates = np.zeros(n_bins)

            tail_start_bin = max(0, int((duration - self.tail) / self.bin_size))
            tail_rates = rates[tail_start_bin:]
            tail_mean = float(np.mean(tail_rates)) if len(tail_rates) > 0 else 0.0
            global_mean = float(np.mean(rates)) if len(rates) > 0 else 0.0

            has_nan = bool(np.any(np.isnan(rates)) or np.any(np.isinf(rates)))

            is_runaway = tail_mean > self.max_rate
            is_quiescent = global_mean < self.min_rate
            is_stable = not is_runaway and not is_quiescent and not has_nan

            result = {
                "is_stable": bool(is_stable),
                "is_runaway": bool(is_runaway),
                "is_quiescent": bool(is_quiescent),
                "has_nan": bool(has_nan),
                "tail_mean": tail_mean,
                "global_mean": global_mean,
                "max_rate": float(self.max_rate),
                "min_rate": float(self.min_rate),
            }

        return P.broadcast(result, comm=env.comm)


class LFP(Decoding):
    channels: list[int] | None = None
    downsample_rate: float = 1000.0
    lowpass: float | None = None
    lowpass_order: int = 4
    compute_band_power: bool | dict[str, tuple[float, float]] = False
    nperseg: int = 2048  # Welch window length for band power
    noverlap: int | None = None  # Welch overlap (None = nperseg//2)

    def __call__(self, signal: Run, env=None):
        mp = signal.current

        if mp is not None:
            local_potential = env.potential_recording(conditions=signal.conditions())
            if local_potential is not None:
                local_potential = np.asarray(local_potential, dtype=np.float32)
        else:
            local_potential = None

        potential = P.reduce_sum(local_potential, all=False, comm=env.comm)

        result = None
        if P.is_root(comm=env.comm):
            if potential is not None and potential.size > 0:
                lfp = np.array(potential, dtype=np.float32)  # [n_channels, T]

                n_samples = lfp.shape[1]
                original_dt = self.duration / n_samples if n_samples > 0 else 0.1
                original_rate = 1000.0 / original_dt

                if self.channels is not None:
                    lfp = lfp[self.channels, :]

                if self.lowpass is not None and self.lowpass < original_rate / 2:
                    nyq = original_rate / 2
                    normalized_cutoff = self.lowpass / nyq
                    b, a = butter(self.lowpass_order, normalized_cutoff, btype="low")
                    lfp = filtfilt(b, a, lfp, axis=1).astype(np.float32)

                downsample_factor = int(original_rate / self.downsample_rate)
                if downsample_factor > 1:
                    lfp = lfp[:, ::downsample_factor]
                    sample_rate = original_rate / downsample_factor
                else:
                    sample_rate = original_rate

                result = {
                    "lfp": lfp,
                    "sample_rate": float(sample_rate),
                    "n_channels": int(lfp.shape[0]),
                    "n_samples": int(lfp.shape[1]),
                }

                if self.compute_band_power:
                    if isinstance(self.compute_band_power, dict):
                        bands = self.compute_band_power
                    else:
                        bands = {
                            "delta": (1.0, 4.0),
                            "theta": (4.0, 8.0),
                            "alpha": (8.0, 13.0),
                            "beta": (13.0, 30.0),
                            "gamma": (30.0, 80.0),
                        }

                    result.update(self._compute_band_power(lfp, sample_rate, bands))
            else:
                result = {
                    "lfp": np.array([], dtype=np.float32),
                    "sample_rate": self.downsample_rate,
                    "n_channels": 0,
                    "n_samples": 0,
                }

        return P.broadcast(result, comm=env.comm)

    def _compute_band_power(
        self,
        lfp: np.ndarray,
        sample_rate: float,
        bands: dict[str, tuple[float, float]],
    ) -> dict:
        noverlap = self.noverlap if self.noverlap is not None else self.nperseg // 2

        # average across channels if multi-channel
        if lfp.ndim == 2:
            freqs, psd = welch(
                lfp.mean(axis=0),
                fs=sample_rate,
                nperseg=min(self.nperseg, lfp.shape[1]),
                noverlap=min(noverlap, lfp.shape[1] // 2),
            )
        else:
            freqs, psd = welch(
                lfp,
                fs=sample_rate,
                nperseg=min(self.nperseg, len(lfp)),
                noverlap=min(noverlap, len(lfp) // 2),
            )

        result = {}
        df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
        total_power = float(np.trapezoid(psd, freqs)) if len(freqs) > 1 else 0.0

        for band_name, (f_low, f_high) in bands.items():
            mask = (freqs >= f_low) & (freqs <= f_high)
            if np.sum(mask) > 1:
                band_power = float(np.trapezoid(psd[mask], freqs[mask]))
            elif np.sum(mask) == 1:
                band_power = float(psd[mask][0] * df)
            else:
                band_power = 0.0
            result[band_name] = band_power

        result["broadband"] = total_power

        if total_power > 0:
            for band_name in bands:
                result[f"{band_name}_relative"] = result[band_name] / total_power

        return result


class AvalancheAnalysis(Decoding):
    """Analyzes neuronal avalanches

    Detects avalanches as continuous sequences of active bins (bins with >0 spikes),
    separated by silent bins. Computes avalanche statistics (power-law distribution)
    and branching ratio (ideally around 1)

    Args:
        duration: Duration of the analysis window in ms
        bin_width: Time bin size in ms (default: 4.0, approx avg ISI at critical state)

    Returns: dict
        - n_avalanches: Number of detected avalanches
        - mean_size: Mean avalanche size (total spikes per avalanche)
        - mean_duration: Mean avalanche duration in bins
        - branching_ratio: mean(n_{t+1} / n_t) across all avalanche bins
        - size_power_law_exponent: Exponent from power law fit
        - size_power_law_r2: R² goodness of fit for power law
    """

    bin_width: float = 4.0

    def __call__(self, signal: Run, env=None):
        merged_spikes_ = merged_spike_times(signal, env)

        result = None
        if P.is_root(comm=env.comm):
            merged_spikes = merged_spikes_
            merged_spikes = np.sort(merged_spikes)

            if len(merged_spikes) > 0:
                t_start = merged_spikes[0]
                t_end = merged_spikes[-1]
                if t_end > t_start:
                    n_bins = int((t_end - t_start) / self.bin_width) + 1
                    counts, _ = np.histogram(
                        merged_spikes,
                        bins=n_bins,
                        range=(t_start, t_start + n_bins * self.bin_width),
                    )
                else:
                    counts = np.array([len(merged_spikes)])

                is_active = counts > 0
                is_active_padded = np.concatenate(([0], is_active, [0]))
                diff = np.diff(is_active_padded.astype(int))
                starts = np.where(diff == 1)[0]
                ends = np.where(diff == -1)[0]

                sizes = []
                durations = []

                for s, e in zip(starts, ends, strict=False):
                    avalanche_counts = counts[s:e]
                    sizes.append(np.sum(avalanche_counts))
                    durations.append(e - s)

                ratios = []
                for s, e in zip(starts, ends, strict=False):
                    if e > s + 1:
                        av_counts = counts[s:e]
                        ancestors = av_counts[:-1]
                        descendants = av_counts[1:]
                        valid = ancestors > 0
                        if np.any(valid):
                            ratios.extend(descendants[valid] / ancestors[valid])

                sigma = float(np.mean(ratios)) if ratios else 0.0

                # power law fit (R^2) for sizes
                # log(P(s)) ~ -alpha * log(s)
                r_squared = 0.0
                alpha = 0.0
                if len(sizes) > 10:
                    try:
                        max_size = max(sizes)
                        if max_size > 1:
                            bins = np.logspace(0, np.log10(max_size), 20)
                            hist, edges = np.histogram(sizes, bins=bins)
                            centers = (edges[:-1] + edges[1:]) / 2
                            mask = hist > 0
                            if np.sum(mask) > 2:
                                log_x = np.log10(centers[mask])
                                log_y = np.log10(hist[mask] / np.sum(hist))
                                # linear regression: log(P) = -alpha * log(s) + intercept
                                slope, intercept = np.polyfit(log_x, log_y, 1)
                                alpha = -slope  # power law exponent
                                y_pred = slope * log_x + intercept
                                ss_res = np.sum((log_y - y_pred) ** 2)
                                ss_tot = np.sum((log_y - np.mean(log_y)) ** 2)
                                if ss_tot > 0:
                                    r_squared = 1 - (ss_res / ss_tot)
                    except Exception:
                        pass

                result = {
                    "n_avalanches": len(sizes),
                    "mean_size": float(np.mean(sizes)) if sizes else 0.0,
                    "mean_duration": float(np.mean(durations)) if durations else 0.0,
                    "branching_ratio": float(sigma),
                    "size_power_law_exponent": float(alpha),
                    "size_power_law_r2": float(r_squared),
                }
            else:
                result = {
                    "n_avalanches": 0,
                    "mean_size": 0.0,
                    "mean_duration": 0.0,
                    "branching_ratio": 0.0,
                    "size_power_law_exponent": 0.0,
                    "size_power_law_r2": 0.0,
                }

        return P.broadcast(result, comm=env.comm)


def stimulus_response(
    it: np.ndarray,
    tt: np.ndarray,
    n_units: int,
    onset: float,
    *,
    window: float | None = None,
    pre: float = 1000.0,
    post: float = 500.0,
    bin_size: float = 10.0,
    tail: float = 4000.0,
    threshold_k: float = 3.0,
) -> dict:
    if tt.size == 0:
        return {}
    extent = float(window) if window is not None else float(tt.max() + bin_size)
    if onset - pre < 0 or onset + post > extent:
        return {}

    n_units = max(int(n_units), 1)
    pre_mask = (tt >= onset - pre) & (tt < onset)
    post_mask = (tt >= onset) & (tt < onset + post)

    baseline_rate = float(pre_mask.sum()) / (pre / 1000.0) / n_units
    response_rate = float(post_mask.sum()) / (post / 1000.0) / n_units

    f: dict = {
        "evoked_rate": response_rate - baseline_rate,
        "response_gain": (
            response_rate / baseline_rate if baseline_rate > 0 else float("nan")
        ),
    }

    f |= _histogram(
        tt,
        n_units,
        onset,
        pre=pre,
        post=post,
        bin_size=bin_size,
        tail=tail,
        threshold_k=threshold_k,
    )
    responded = responders(
        it,
        pre_mask,
        post_mask,
        width=_bincount_width(it, n_units),
        pre=pre,
        post=post,
    )
    f["response_probability"] = float(responded.sum()) / n_units
    return f


def _bincount_width(it, n_units: int) -> int:
    return max(int(it.max()) + 1 if it.size else 0, int(n_units))


def _histogram(tt, n_units, onset, *, pre, post, bin_size, tail, threshold_k) -> dict:
    """Peak, latency and duration off the peri-stimulus histogram."""
    scale = 1000.0 / bin_size / n_units  # counts per bin -> Hz per unit

    n_pre = max(1, int(pre // bin_size))
    pre_counts, _ = np.histogram(
        tt, bins=n_pre, range=(onset - n_pre * bin_size, onset)
    )
    median = float(np.median(pre_counts))
    mad = float(np.median(np.abs(pre_counts - median)))
    threshold = median + threshold_k * 1.4826 * max(mad, 1.0 / 1.4826)

    n_post = max(1, int(post // bin_size))
    post_counts, _ = np.histogram(
        tt, bins=n_post, range=(onset, onset + n_post * bin_size)
    )
    peak = int(np.argmax(post_counts))

    f = {"response_peak": float(post_counts[peak]) * scale}

    if post_counts[peak] > threshold:
        f["response_latency"] = (peak + 0.5) * bin_size
    else:
        f["response_latency"] = float("nan")

    n_tail = max(1, int(tail // bin_size))
    tail_counts, _ = np.histogram(
        tt, bins=n_tail, range=(onset, onset + n_tail * bin_size)
    )
    above = np.flatnonzero(tail_counts > threshold)
    if above.size == 0:
        f["response_duration"] = float("nan")
        return f

    start = int(above[0])
    quiet = tail_counts[start:] <= threshold
    settled = np.flatnonzero(
        np.convolve(quiet.astype(int), np.ones(3, dtype=int), mode="valid") == 3
    )
    f["response_duration"] = (
        float(settled[0] * bin_size) if settled.size else float("nan")
    )
    return f


def responders(it, pre_mask, post_mask, *, width, pre, post) -> np.ndarray:
    expected = post / pre  # scale a baseline count to the response window
    pre_counts = np.bincount(it[pre_mask], minlength=width).astype(np.float64)
    post_counts = np.bincount(it[post_mask], minlength=width).astype(np.float64)

    return post_counts > pre_counts * expected + 1.0


def recruitment_threshold(curve: dict[float, float], *, recruited: float = 0.5) -> dict:
    if len(curve) < 2:
        return {}

    amplitudes = sorted(curve)
    probabilities = [curve[a] for a in amplitudes]
    above = [a for a in amplitudes if curve[a] >= recruited]

    if not above:
        return {
            "censored": "above",
            "below": None,
            "above": None,
            "highest_tested": amplitudes[-1],
            "probability_at_highest": probabilities[-1],
            "amplitudes": amplitudes,
            "probabilities": probabilities,
            "recruited": float(recruited),
        }

    crossing = min(above)
    lower = [a for a in amplitudes if a < crossing]
    return {
        "censored": None if lower else "below",
        "below": max(lower) if lower else None,
        "above": crossing,
        "highest_tested": amplitudes[-1],
        "probability_at_highest": probabilities[-1],
        "amplitudes": amplitudes,
        "probabilities": probabilities,
        "recruited": float(recruited),
    }


def sorted_spikes(signal: Run, env=None):
    it, tt = merged_spikes(signal, env)
    order = np.argsort(np.asarray(tt), kind="stable") if tt else []
    return (
        np.asarray(it, dtype=np.int64)[order],
        np.asarray(tt, dtype=np.float64)[order],
    )


def unit_count(env) -> int:
    gids = getattr(getattr(env, "system", None), "gids", None)
    return max(len(gids) if gids is not None else 0, 1)


def electrode_positions(env) -> dict:
    coordinates = getattr(getattr(env, "io", None), "electrode_coordinates", None)
    if coordinates is None:
        return {}
    return {int(row[0]): (float(row[1]), float(row[2])) for row in coordinates}


class StimulusResponse(Decoding):
    """What a network does in post after a pulse.

    Measured against the baseline immediately before it, in the same window, so
    drift and a quiet electrode cancel in the ratio.
    """

    onset: float = 0.0
    pre: float = 1000.0
    post: float = 500.0
    bin_size: float = 10.0
    tail: float = 4000.0
    threshold_k: float = 3.0

    def setup(self, env):
        return env.record_spikes()

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        it, tt = sorted_spikes(signal, env)

        result = None
        if P.is_root(comm=comm):
            result = stimulus_response(
                it,
                tt,
                unit_count(env),
                float(self.onset),
                window=float(self.duration),
                pre=self.pre,
                post=self.post,
                bin_size=self.bin_size,
                tail=self.tail,
                threshold_k=self.threshold_k,
            )

        return P.broadcast(result, comm=comm)


class RecruitmentCurve(Decoding):
    schedule: list[tuple[float, float]] = Field(default_factory=list)
    """`(pulse time in ms from the start of this run, amplitude in mV)`."""

    pre: float = 1000.0
    post: float = 500.0
    recruited: float = 0.5

    def setup(self, env):
        return env.record_spikes()

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        it, tt = sorted_spikes(signal, env)

        result = None
        if P.is_root(comm=comm):
            units = unit_count(env)
            extent = float(self.duration)
            width = _bincount_width(it, units)

            by_amplitude: dict[float, list[float]] = {}
            for at, amplitude in self.schedule:
                by_amplitude.setdefault(float(amplitude), []).append(
                    self._recruited(it, tt, float(at), extent, units, width)
                )

            curve = {a: float(np.median(v)) for a, v in by_amplitude.items() if v}
            result = {
                "curve": curve,
                **recruitment_threshold(curve, recruited=self.recruited),
            }

        return P.broadcast(result, comm=comm)

    def _recruited(self, it, tt, at: float, extent: float, units: int, width: int):
        """Fraction of the array that answered this one pulse."""
        if tt.size == 0 or at - self.pre < 0 or at + self.post > extent:
            return 0.0

        pre_mask = (tt >= at - self.pre) & (tt < at)
        post_mask = (tt >= at) & (tt < at + self.post)
        responded = responders(
            it, pre_mask, post_mask, width=width, pre=self.pre, post=self.post
        )
        return float(responded.sum()) / units


class ExtracellularRecruitment(Decoding):
    """Response function of a cell under an extracellular sweep."""

    schedule: list[tuple[float, float]] = Field(default_factory=list)
    """`(pulse time in ms from the start of this run, amplitude)`."""

    pre: float = 50.0
    post: float = 20.0
    recruited: float = 0.5
    """Fraction of units that have to answer for an amplitude to count."""

    min_spikes: int = 1
    """Spikes in the response window that count as one unit answering."""

    ceiling: float | None = None
    """Peak potential above which the response is not a spike.
      `None` skips the measurement and its voltage recording.
    """

    units: int | None = None
    """How many cells over. `None` reads the graph."""

    section: str | None = "soma"
    voltage_dt: float | None = 0.025

    def setup(self, env):
        env = env.record_spikes()
        if self.ceiling is not None:
            options = {"sections": None if self.section is None else [self.section]}
            if self.voltage_dt is not None:
                options["dt"] = self.voltage_dt
            env = env.record_voltage(**options)
        return env

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        merged = signal.gather(comm=comm) if self.ceiling is not None else signal

        result = None
        if P.is_root(comm=comm):
            result = self._read(merged, env)
        return P.broadcast(result, comm=comm)

    def _read(self, signal: Run, env) -> dict:
        it, tt = sorted_spikes(signal, env)
        units = int(self.units) if self.units else unit_count(env)
        extent = float(self.duration)
        width = _bincount_width(it, units)

        answered: dict[float, list[float]] = {}
        peaks: dict[float, list[float]] = {}
        for at, amplitude in self.schedule:
            at, amplitude = float(at), float(amplitude)
            answered.setdefault(amplitude, []).append(
                self._answered(it, tt, at, extent, units, width)
            )
            peak = self._peak(signal, env, at)
            if peak is not None:
                peaks.setdefault(amplitude, []).append(peak)

        curve = {a: float(np.median(v)) for a, v in answered.items() if v}
        by_amplitude = {a: float(np.max(v)) for a, v in peaks.items() if v}
        return {
            "curve": curve,
            "peak": by_amplitude,
            **self._edges(curve, by_amplitude),
        }

    def _edges(self, curve: dict, by_amplitude: dict) -> dict:
        rungs = sorted(curve)
        recruits = [a for a in rungs if curve[a] >= self.recruited]
        threshold = recruits[0] if recruits else None

        block = None
        if threshold is not None:
            above = [a for a in rungs if a > threshold and curve[a] < self.recruited]
            block = above[0] if above else None

        ceiling = None
        if self.ceiling is not None:
            over = [
                a for a in sorted(by_amplitude) if by_amplitude[a] > float(self.ceiling)
            ]
            ceiling = over[0] if over else None

        upper = [x for x in (block, ceiling) if x is not None]
        band = (
            float(min(upper) / threshold)
            if upper and threshold
            else (float("inf") if threshold else float("nan"))
        )
        return {
            "threshold_uA": threshold,
            "block_uA": block,
            "ceiling_uA": ceiling,
            "band": band,
        }

    def _answered(self, it, tt, at: float, extent: float, units: int, width: int):
        """Fraction of the units that answered this one pulse."""
        if tt.size == 0 or at - self.pre < 0 or at + self.post > extent:
            return 0.0
        pre_mask = (tt >= at - self.pre) & (tt < at)
        post_mask = (tt >= at) & (tt < at + self.post)
        expected = self.post / self.pre
        pre_counts = np.bincount(it[pre_mask], minlength=width).astype(np.float64)
        post_counts = np.bincount(it[post_mask], minlength=width).astype(np.float64)
        responded = (post_counts >= self.min_spikes) & (
            post_counts > pre_counts * expected
        )
        return float(responded.sum()) / units

    def _peak(self, signal: Run, env, at: float) -> float | None:
        """Highest potential any recorded section reached over one pulse."""
        if self.ceiling is None:
            return None
        vv = np.asarray(signal.voltage if signal.voltage is not None else [])
        if not len(vv):
            return None
        dt = float(getattr(env, "voltage_recording_dt", None) or self.voltage_dt or 0.1)
        lo = int(at / dt)
        hi = int((at + self.post) / dt)
        if hi <= lo or lo >= vv.shape[1]:
            return None
        return float(np.max(vv[:, lo : min(hi, vv.shape[1])]))


def population_gids(env) -> dict[int, str]:
    ranges = getattr(getattr(env, "system", None), "population_ranges", None) or {}
    return {
        gid: name
        for name, (start, count) in ranges.items()
        for gid in range(int(start), int(start) + int(count))
    }


def peristimulus(tt, it, onsets, pre: float, post: float):
    """Spikes relative to each pulse, pooled over trials."""
    times, ids = [], []
    tt, it = np.asarray(tt), np.asarray(it)
    for at in onsets:
        relative = tt - float(at)
        keep = (relative >= -pre) & (relative < post)
        times.append(relative[keep])
        ids.append(it[keep])

    if not times:
        return np.empty(0), np.empty(0, dtype=np.int64)
    return np.concatenate(times), np.concatenate(ids).astype(np.int64)


class PeriStimulusHistogram(Decoding):
    """Spikes per trial per bin, aligned to every pulse of a train."""

    onsets: list[float] = Field(default_factory=list)
    pre: float = 50.0
    post: float = 150.0
    bin_size: float = 5.0
    populations: list[str] | None = None

    def setup(self, env):
        return env.record_spikes()

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        it, tt = sorted_spikes(signal, env)

        result = None
        if P.is_root(comm=comm):
            edges = np.arange(-self.pre, self.post + self.bin_size, self.bin_size)
            relative, ids = peristimulus(tt, it, self.onsets, self.pre, self.post)
            trials = max(len(self.onsets), 1)

            groups: dict[str, np.ndarray] = {}
            if self.populations is None:
                groups["all"] = np.ones(len(relative), dtype=bool)
                sizes = {"all": unit_count(env)}
            else:
                where = population_gids(env)
                sizes = {}
                for name in self.populations:
                    members = {g for g, p in where.items() if p == name}
                    groups[name] = np.isin(ids, list(members))
                    sizes[name] = max(len(members), 1)

            result = {
                "edges": edges,
                "n_trials": trials,
                "n_units": sizes,
                "counts": {
                    name: np.histogram(relative[mask], bins=edges)[0] / trials
                    for name, mask in groups.items()
                },
                "spike_times": relative,
                "spike_ids": ids,
            }

        return P.broadcast(result, comm=comm)


def spike_waveforms(trace, times, spikes, *, pre: float, post: float, dt: float):
    """Spike-aligned cutouts, aligned on the peak rather than the crossing."""
    n_pre, n_post = round(pre / dt), round(post / dt)
    out = []
    for at in spikes:
        centre = int(np.searchsorted(times, at))
        lo, hi = centre - n_pre, centre + n_post
        if lo < 0 or hi >= len(trace):
            continue
        shift = int(np.argmax(trace[lo:hi])) - n_pre
        lo, hi = lo + shift, hi + shift
        if lo < 0 or hi >= len(trace):
            continue
        out.append(trace[lo:hi])

    return np.asarray(out)


def waveform_shape(waves, *, pre: float, dt: float) -> dict:
    """Peak, half-width and after-hyperpolarisation of a mean waveform."""
    if len(waves) == 0:
        return {}

    mean = np.asarray(waves).mean(axis=0)
    peak = float(mean.max())
    threshold = float(np.median(mean[: max(1, int(2.0 / dt))]))
    half = threshold + 0.5 * (peak - threshold)
    above = np.flatnonzero(mean >= half)
    after = mean[int(np.argmax(mean)) :]

    return {
        "threshold": threshold,
        "peak": peak,
        "amplitude": peak - threshold,
        "half_width": (
            float((above[-1] - above[0]) * dt) if len(above) > 1 else float("nan")
        ),
        "ahp": float(after.min()) - threshold,
        "n_spikes": len(waves),
    }


class Waveforms(Decoding):
    """Spike-aligned voltage cutouts, and the shape of their mean."""

    pre: float = 4.0
    post: float = 10.0
    section: str | None = "soma"
    populations: list[str] | None = None
    max_spikes: int = 500

    voltage_gids: list[int] | None = None
    voltage_dt: float | None = 0.025

    def setup(self, env):
        env = env.record_spikes()
        options = {
            "gids": self.voltage_gids,
            "sections": None if self.section is None else [self.section],
        }
        if self.voltage_dt is not None:
            options["dt"] = self.voltage_dt
        return env.record_voltage(**options)

    def __call__(self, signal: Run, env=None):
        comm = getattr(env, "comm", None)
        merged = signal.gather(comm=comm)

        result = None
        if P.is_root(comm=comm):
            result = self._waveforms(merged, env)
        return P.broadcast(result, comm=comm)

    def _waveforms(self, signal: Run, env) -> dict:
        iv = np.asarray(signal.voltage_ids if signal.voltage_ids is not None else [])
        vv = np.asarray(signal.voltage if signal.voltage is not None else [])
        sv = signal.voltage_sections
        it = np.asarray(signal.spike_ids if signal.spike_ids is not None else [])
        tt = np.asarray(signal.spike_times if signal.spike_times is not None else [])

        if self.section is not None and sv is not None and len(iv):
            keep = np.asarray(sv) == self.section
            iv, vv = iv[keep], vv[keep]

        dt = float(getattr(env, "voltage_recording_dt", self.voltage_dt or 0.1))
        times = np.arange(vv.shape[1]) * dt if len(vv) else np.empty(0)
        where = population_gids(env)

        rows: dict[str, list] = {}
        for row, gid in enumerate(iv.astype(np.int64)):
            name = where.get(int(gid), "all") if self.populations is not None else "all"
            if self.populations is not None and name not in self.populations:
                continue
            cut = spike_waveforms(
                vv[row],
                times,
                tt[it == gid][: self.max_spikes],
                pre=self.pre,
                post=self.post,
                dt=dt,
            )
            if len(cut):
                rows.setdefault(name, []).append(cut)

        result = {"dt": dt, "pre": self.pre, "waveforms": {}, "shape": {}}
        for name, cuts in rows.items():
            waves = np.vstack(cuts)
            result["waveforms"][name] = waves
            result["shape"][name] = waveform_shape(waves, pre=self.pre, dt=dt)

        return result


def _merge_intervals(intervals: list[tuple[float, float]]) -> np.ndarray:
    out: list[list[float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.asarray(out, float).reshape(-1, 2)


@dataclass
class CausalBurst:
    """A burst detected causally from a streaming pooled rate."""

    onset: float
    onset_decided: float
    end: float | None = None
    end_decided: float | None = None
    peak: float = 0.0


class CausalBurstDetector:
    """Causal 1 ms exponential-rate hysteresis burst detector."""

    def __init__(
        self,
        on_rate: float,
        off_rate: float | None = None,
        *,
        n_channels: int = 60,
        min_duration: float = 20.0,
        hold: float = 50.0,
        tau: float = 10.0,
        exclude: np.ndarray | None = None,
    ):
        self.on = float(on_rate)
        self.off = float(on_rate if off_rate is None else off_rate)
        self.n_channels = max(int(n_channels), 1)
        self.min_bins = max(round(min_duration), 1)
        self.hold_bins = max(round(hold), 1)
        self.decay = math.exp(-1.0 / tau)
        self.rate = 0.0
        self.state = "quiet"
        self._t0 = 0
        self._cnt = 0
        self.exclude = (
            np.zeros((0, 2))
            if exclude is None
            else _merge_intervals(
                [
                    (float(a), float(b))
                    for a, b in np.asarray(exclude, float).reshape(-1, 2)
                ]
            )
        )
        self.bursts: list[CausalBurst] = []
        self.held = 0

    def excluded(self, t: float) -> bool:
        k = int(np.searchsorted(self.exclude[:, 0], t, side="right")) - 1
        return bool(k >= 0 and t < self.exclude[k, 1])

    def add_pulse(self, start: float, width: float, *, after: float = 20.0) -> None:
        """Exclude ``[start, start + width + after)`` from triggering new burst onsets."""
        existing = [(float(a), float(b)) for a, b in self.exclude]
        existing.append((float(start), float(start) + float(width) + float(after)))
        self.exclude = _merge_intervals(existing)

    @property
    def in_burst(self) -> bool:
        return self.state in ("burst", "below")

    def step(self, t: int, count: float) -> str | None:
        """Advance by one 1 ms bin at ``t``; returns ``'onset'``, ``'end'``, or ``None``."""
        x = count / self.n_channels * 1000.0
        self.rate = (1.0 - self.decay) * x + self.decay * self.rate
        r = self.rate
        if self.in_burst and self.bursts:
            b = self.bursts[-1]
            b.peak = max(b.peak, r)
        if self.state == "candidate":
            if r <= self.off:
                self.state = "quiet"
            else:
                self._cnt += 1
                if self._cnt == self.min_bins:
                    self.state = "burst"
                    self.bursts.append(CausalBurst(float(self._t0), float(t), peak=r))
                    return "onset"
                return None
        if self.state == "quiet":
            if r > self.on and r > self.off:
                if self.excluded(t):
                    self.held += 1
                    return None
                if self.min_bins == 1:
                    self.state = "burst"
                    self.bursts.append(CausalBurst(float(t), float(t), peak=r))
                    return "onset"
                self.state, self._t0, self._cnt = "candidate", t, 1
            return None
        if self.state == "burst":
            if r > self.off:
                return None
            self.state, self._t0, self._cnt = "below", t, 0
        if self.state == "below":
            if r > self.off:
                self.state = "burst"
                return None
            self._cnt += 1
            if self._cnt == self.hold_bins:
                self.state = "quiet"
                b = self.bursts[-1]
                b.end = float(self._t0)
                b.end_decided = float(self._t0 + self._cnt - 1)
                return "end"
        return None

    def run(self, counts: np.ndarray, t0: float = 0.0) -> list[CausalBurst]:
        """Feed a 1 ms binned count array starting at ``t0`` (ms), fast-forwarding quiet zeros."""
        c = np.asarray(counts, float)
        thr = min(self.on, self.off)
        nz = np.flatnonzero(c)
        i, n = 0, len(c)
        while i < n:
            if self.state == "quiet":
                k = int(np.searchsorted(nz, i))
                if k >= len(nz):
                    break
                j = int(nz[k])
                if j > i:
                    self.rate *= self.decay ** (j - i)
                    i = j
                if (
                    self.rate * self.decay
                    + (1.0 - self.decay) * c[i] / self.n_channels * 1000.0
                    <= thr
                ):
                    self.step(int(t0) + i, c[i])
                    i += 1
                    continue
            self.step(int(t0) + i, c[i])
            i += 1
        return self.bursts

    @classmethod
    def detect(
        cls,
        counts: np.ndarray,
        t0: float,
        on_rate: float,
        off_rate: float | None = None,
        *,
        n_channels: int = 60,
        min_duration: float = 20.0,
        hold: float = 50.0,
        tau: float = 10.0,
        exclude: np.ndarray | None = None,
    ) -> list[CausalBurst]:
        """Run a fresh detector over 1 ms binned ``counts`` starting at ``t0``."""
        det = cls(
            on_rate,
            off_rate,
            n_channels=n_channels,
            min_duration=min_duration,
            hold=hold,
            tau=tau,
            exclude=exclude,
        )
        return det.run(counts, t0=t0)
