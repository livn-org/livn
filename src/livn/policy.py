from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as _np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from livn.utils import Jsonable

if TYPE_CHECKING:
    from livn.types import Array

_USES_JAX = False

if "ax" in os.environ.get("LIVN_BACKEND", ""):
    import jax.numpy as _jnp

    _USES_JAX = True


def _zeros(n_steps: int, n_channels: int):
    if _USES_JAX:
        return _jnp.zeros((n_steps, n_channels), dtype=_jnp.float32)
    return _np.zeros((n_steps, n_channels), dtype=_np.float32)


def _write(inputs, rows: slice, channel, value):
    """`inputs[rows, channel] = value`, on whichever array library is in play."""
    if _USES_JAX:
        return inputs.at[rows, channel].set(value)
    inputs[rows, channel] = value
    return inputs


class Policy(BaseModel, Jsonable):
    """Produces a channel-space action array, given an optional observation.

    Mirrors the RL convention `policy(observation) -> action`, with the action
    sitting upstream of the IO layer: it is what the array is told to do, not
    what any cell receives.
    """

    model_config = ConfigDict(extra="forbid")

    input_units: str | None = None

    _rendered: Any = PrivateAttr(default=None)

    def __call__(self, observation: Any = None) -> Array:
        raise NotImplementedError

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if not name.startswith("_"):
            # a changed field describes a different command
            self._rendered = None

    def render(self) -> Array:
        if self._rendered is None:
            rendered = _np.asarray(self(None))
            rendered.flags.writeable = False
            self._rendered = rendered
        return self._rendered

    def as_input_units(self, units: str | None) -> Policy:
        if units is None or self.input_units is None or self.input_units == units:
            return self
        raise ValueError(
            f"{type(self).__name__} uses {self.input_units!r}, "
            f"but the array it is driving reads {units!r}."
        )

    @property
    def extent(self) -> float | None:
        """How long the command runs, or `None` when it does not say.

        Used to refuse a run too short to deliver it."""
        return None

    def window(self, start: float, stop: float, dt: float) -> Array:
        full = self.render()
        lo = max(0, round(start / dt))
        hi = max(lo, round(stop / dt))
        if lo >= len(full):
            return _zeros(max(0, hi - lo), full.shape[-1])
        window = full[lo:hi]
        if len(window) < hi - lo:
            pad = _zeros(hi - lo - len(window), full.shape[-1])
            window = _np.concatenate([window, pad], axis=0)
        return window

    def serialize(self) -> dict:
        return self.model_dump()

    @classmethod
    def unserialize(cls, data: dict) -> Policy:
        return cls(**{k: v for k, v in data.items() if k != "class"})


class ElectrodePolicy(Policy):
    """A policy that drives named channels of an array of known width."""

    input_units: str | None = "uA"
    """Electrode inputs are currents"""

    n_channels: int | None = Field(default=None, gt=0)
    """Total channels on the array. `None` until an array is in hand."""

    channels: list[int] = []
    """Which of them this policy drives."""

    dt: float = Field(default=1.0, gt=0)
    """Timestep of the produced array, in ms."""

    @model_validator(mode="after")
    def _channels_fit_the_array(self):
        if self.n_channels is None or not self.channels:
            return self
        out_of_range = [c for c in self.channels if not 0 <= c < self.n_channels]
        if out_of_range:
            raise ValueError(
                f"channels {out_of_range} are outside a {self.n_channels}-channel "
                "array; a command written there would be silently dropped"
            )
        return self

    def for_array(
        self, n_channels: int, channels: list[int] | None = None, **overrides
    ):
        data = self.model_dump()
        data["n_channels"] = n_channels
        if channels is not None:
            data["channels"] = list(channels)
        data.update(overrides)
        return type(self)(**data)

    def _resolved(self) -> tuple[int, _np.ndarray]:
        if self.n_channels is None or not self.channels:
            raise ValueError(
                f"{type(self).__name__} has no array to drive -- set `n_channels` "
                "and `channels`, or call `.for_array(...)` once the geometry is "
                "known"
            )
        return self.n_channels, _np.asarray(self.channels)


class BiphasicPulsePolicy(ElectrodePolicy):
    """A charge-balanced biphasic pulse train.

    Each pulse is `phase_duration` of one polarity, `interphase_gap` of
    nothing, then `phase_duration` of the other so every pulse integrates to
    zero, which is what keeps a real electrode from polarising.
    """

    n_channels: int = Field(gt=0)
    channels: list[int]
    dt: float = Field(default=0.05, gt=0)

    amplitude_uA: float = 1.5
    phase_duration: float = Field(default=0.2, gt=0)
    """Duration of each phase, in ms (default 200 us)."""

    interphase_gap: float = Field(default=0.05, ge=0)
    """Gap between the two phases, in ms (default 50 us)."""

    pulse_times: list[float] = [0.0]
    """Onset of each pulse, in ms."""

    cathodic_first: bool = True

    @field_validator("pulse_times")
    @classmethod
    def _at_least_one_pulse(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("a pulse train needs at least one pulse time")
        return v

    def __call__(self, observation: Any = None) -> Array:
        n_channels, channels = self._resolved()
        ch_tuple = tuple(int(c) for c in channels)
        single = self.phase_duration + self.interphase_gap + self.phase_duration
        stop = float(self.pulse_times[-1]) + single
        events = [
            (float(t), ch_tuple, single, self.amplitude_uA) for t in self.pulse_times
        ]
        return _render_events(
            events,
            Biphasic(
                interphase_gap=self.interphase_gap,
                cathodic_first=self.cathodic_first,
            ),
            n_channels=n_channels,
            start=0.0,
            stop=stop,
            dt=self.dt,
            strict=False,
        )


class MonophasicPulsePolicy(ElectrodePolicy):
    """A rectangular pulse train of one polarity."""

    n_channels: int = Field(gt=0)
    channels: list[int]

    amplitude_uA: float | list[float] = 1.5
    pulse_width: float = Field(default=1.0, gt=0)
    """Duration of each pulse, in ms."""

    pulse_times: list[float] = [0.0]
    """Onset of each pulse, in ms."""

    @field_validator("pulse_times")
    @classmethod
    def _at_least_one_pulse(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("a pulse train needs at least one pulse time")
        return v

    @model_validator(mode="after")
    def _amplitude_matches_the_channels(self):
        if isinstance(self.amplitude_uA, list) and len(self.amplitude_uA) != len(
            self.channels
        ):
            raise ValueError(
                f"{len(self.amplitude_uA)} amplitudes for {len(self.channels)} "
                "channels; a per-channel amplitude names one value per channel, "
                "in the same order"
            )
        return self

    def __call__(self, observation: Any = None) -> Array:
        n_channels, channels = self._resolved()
        ch_tuple = tuple(int(c) for c in channels)
        amp: float | tuple[float, ...] = (
            tuple(float(a) for a in self.amplitude_uA)
            if isinstance(self.amplitude_uA, list)
            else float(self.amplitude_uA)
        )
        stop = float(self.pulse_times[-1]) + self.pulse_width
        events = [(float(t), ch_tuple, self.pulse_width, amp) for t in self.pulse_times]
        return _render_events(
            events,
            Monophasic(),
            n_channels=n_channels,
            start=0.0,
            stop=stop,
            dt=self.dt,
            strict=False,
        )


class PulseSweepPolicy(ElectrodePolicy):
    """One pulse per trial, cycling through a set of amplitudes."""

    amplitudes_uA: tuple[float | tuple[float, ...], ...] = (300.0, 400.0, 500.0, 600.0)
    """The amplitudes to sweep, in the order they are first delivered."""

    repeats: int = Field(default=8, ge=1)
    """Trials per amplitude."""

    trial: float = Field(default=2000.0, gt=0)
    """Spacing between pulses.

    Has to leave the network back at steady state before the next pulse, since
    a response is measured against the baseline immediately before it."""

    onset: float = Field(default=1000.0, ge=0)
    """Where the pulse falls inside its trial, and so how much precedes it."""

    pulse: float = Field(default=0.2, gt=0)
    """Total width of the biphasic pulse, half to each phase."""

    order: tuple[int, ...] = ()
    """Amplitude index per trial. Empty cycles through them in turn.

    A fixed pseudorandom sequence keeps adjacent trials from sharing an
    amplitude; cycling achieves the same and is reproducible."""

    start: float = Field(default=0.0, ge=0)
    """Where the sweep begins, so a run can hold a free-running stretch first."""

    total: float | None = Field(default=None, gt=0)
    """Length of the produced array. `None` ends it with the last trial."""

    dt: float = Field(default=0.1, gt=0)

    @field_validator("amplitudes_uA")
    @classmethod
    def _at_least_one_amplitude(cls, v: tuple) -> tuple:
        if not v:
            raise ValueError("a sweep needs at least one amplitude")
        return v

    @model_validator(mode="after")
    def _every_pattern_names_one_value_per_channel(self):
        widths = {len(a) for a in self.amplitudes_uA if isinstance(a, tuple)}
        if len(widths) > 1:
            raise ValueError(f"the sweep mixes patterns of {sorted(widths)} channels")
        if widths and self.channels:
            width = next(iter(widths))
            if width != len(self.channels):
                raise ValueError(
                    f"{width} amplitudes for {len(self.channels)} channels"
                )
        return self

    @model_validator(mode="after")
    def _the_pulse_fits_its_trial(self):
        if self.onset >= self.trial:
            raise ValueError(
                f"the pulse falls at {self.onset:g} ms of a {self.trial:g} ms "
                "trial, which is outside it"
            )
        if self.onset + self.pulse > self.trial:
            raise ValueError("the pulse does not fit inside its trial")
        if self.order and len(self.order) != self.n_trials:
            raise ValueError(
                f"order names {len(self.order)} trials but the sweep runs "
                f"{self.n_trials}"
            )
        if self.order and max(self.order) >= len(self.amplitudes_uA):
            raise ValueError(
                f"order names amplitude {max(self.order)} but only "
                f"{len(self.amplitudes_uA)} were given"
            )
        return self

    @property
    def n_trials(self) -> int:
        return len(self.amplitudes_uA) * self.repeats

    @property
    def duration(self) -> float:
        """How long the sweep itself lasts, excluding `start`."""
        return self.n_trials * self.trial

    @property
    def extent(self) -> float:
        return self.start + self.duration

    def schedule(
        self, start: float | None = None
    ) -> list[tuple[float, float | tuple[float, ...]]]:
        """`(pulse time, amplitude)` per trial, in order.

        Times are absolute, so `start` is where the stimulated segment
        begins after whatever free-running stretch precedes it.
        """
        start = self.start if start is None else start
        order = self.order or tuple(
            i % len(self.amplitudes_uA) for i in range(self.n_trials)
        )
        return [
            (
                start + trial * self.trial + self.onset,
                self.amplitudes_uA[index],
            )
            for trial, index in enumerate(order)
        ]

    def window(self, start: float, stop: float, dt: float) -> Array:
        return self._render(start, stop, dt, strict=False)

    def __call__(self, observation: Any = None) -> Array:
        total = self.start + self.duration if self.total is None else self.total
        return self._render(0.0, total, self.dt, strict=True)

    def _render(self, start: float, stop: float, dt: float, strict: bool) -> Array:
        n_channels, channels = self._resolved()
        ch_tuple = tuple(int(c) for c in channels)
        events = [(at, ch_tuple, self.pulse, amp) for at, amp in self.schedule()]
        return _render_events(
            events,
            Biphasic(),
            n_channels=n_channels,
            start=start,
            stop=stop,
            dt=dt,
            strict=strict,
        )


class Waveform(BaseModel, Jsonable):
    """Serializable pulse shape rendered over a discrete number of samples."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def render(self, n_steps: int, amplitude: float, *, dt: float = 1.0) -> _np.ndarray:
        raise NotImplementedError


class Monophasic(Waveform):
    """Constant rectangular pulse of height ``amplitude``."""

    def render(self, n_steps: int, amplitude: float, *, dt: float = 1.0) -> _np.ndarray:
        del dt
        return _np.full(n_steps, float(amplitude), dtype=_np.float32)


class Biphasic(Waveform):
    """Charge-balanced rectangular pulse with optional interphase gap."""

    interphase_gap: float = Field(default=0.0, ge=0)
    cathodic_first: bool = True

    def render(self, n_steps: int, amplitude: float, *, dt: float = 1.0) -> _np.ndarray:
        out = _np.zeros(n_steps, dtype=_np.float32)
        first = -float(amplitude) if self.cathodic_first else float(amplitude)
        gap_steps = int(self.interphase_gap / dt) if self.interphase_gap > 0.0 else 0
        phase = max(1, (n_steps - gap_steps) // 2)
        out[: min(n_steps, phase)] = first
        second_start = phase + gap_steps
        if second_start < n_steps:
            out[second_start : min(n_steps, second_start + phase)] = -first
        return out


class Schedule(BaseModel, Jsonable):
    """Serializable generator of event onset times."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def times(self) -> list[float]:
        raise NotImplementedError


class ExplicitTimes(Schedule):
    """Explicit list of pulse onset times."""

    onsets: tuple[float, ...] = (0.0,)

    def times(self) -> list[float]:
        return [float(t) for t in self.onsets]


class Periodic(Schedule):
    """Regularly spaced onset times starting at ``start`` every ``period``."""

    start: float = 0.0
    period: float = Field(default=500.0, gt=0)
    count: int | None = Field(default=None, ge=0)
    stop: float | None = None

    def times(self) -> list[float]:
        if self.count is not None:
            return [self.start + i * self.period for i in range(self.count)]
        if self.stop is not None:
            out: list[float] = []
            t = self.start
            while t < self.stop:
                out.append(t)
                t += self.period
            return out
        raise ValueError("Periodic schedule requires either `count` or `stop`")


class Selector(BaseModel, Jsonable):
    """Serializable rule assigning ``(channels, width, amplitude)`` to each event."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def select(
        self, n_events: int
    ) -> list[tuple[tuple[int, ...], float, float | tuple[float, ...]]]:
        raise NotImplementedError


class Fixed(Selector):
    """Apply the same channels, width, and amplitude to every event."""

    channels: tuple[int, ...] = (0,)
    width: float = Field(default=1.0, gt=0)
    amplitude: float | tuple[float, ...] = 1.0

    def select(
        self, n_events: int
    ) -> list[tuple[tuple[int, ...], float, float | tuple[float, ...]]]:
        return [(self.channels, self.width, self.amplitude) for _ in range(n_events)]


class Sweep(Selector):
    """Cycle through a fixed tuple of amplitudes (optionally permuted by ``order``)."""

    channels: tuple[int, ...] = (0,)
    amplitudes: tuple[float | tuple[float, ...], ...] = (1.0,)
    width: float = Field(default=0.2, gt=0)
    order: tuple[int, ...] = ()

    def select(
        self, n_events: int
    ) -> list[tuple[tuple[int, ...], float, float | tuple[float, ...]]]:
        order = self.order or tuple(i % len(self.amplitudes) for i in range(n_events))
        return [
            (self.channels, self.width, self.amplitudes[idx])
            for idx in order[:n_events]
        ]


class RandomPick(Selector):
    """Deterministically sample one channel, width, and amplitude per event."""

    channels: tuple[int, ...] = (0, 1, 2)
    widths: tuple[float, ...] = (10.0, 25.0)
    amplitudes: tuple[float, ...] = (1.0,)
    seed: int = 42

    def select(
        self, n_events: int
    ) -> list[tuple[tuple[int, ...], float, float | tuple[float, ...]]]:
        rng = _np.random.default_rng(self.seed)
        out: list[tuple[tuple[int, ...], float, float | tuple[float, ...]]] = []
        for _ in range(n_events):
            ch = int(rng.choice(self.channels))
            w = (
                float(self.widths[0])
                if len(self.widths) == 1
                else float(rng.choice(self.widths))
            )
            amp = (
                float(self.amplitudes[0])
                if len(self.amplitudes) == 1
                else float(rng.choice(self.amplitudes))
            )
            out.append(((ch,), w, amp))
        return out


def _render_events(
    events: list[tuple[float, tuple[int, ...], float, float | tuple[float, ...]]],
    waveform: Waveform,
    *,
    n_channels: int,
    start: float,
    stop: float,
    dt: float,
    strict: bool = False,
) -> Array:
    """Stamp ``(onset, channels, width, amplitude)`` events onto ``(n_steps, n_channels)``."""
    n_steps = max(0, round((stop - start) / dt))
    inputs = _zeros(n_steps, n_channels)

    for onset, channels, width, amplitude in events:
        rel = onset - start
        if rel + width <= 0 or rel >= stop - start:
            if strict:
                raise ValueError(
                    f"a pulse at {onset:g} ms does not fit in a {stop - start:g} ms run"
                )
            continue
        first = round(rel / dt)
        pulse_steps = max(1, round(width / dt))
        last = first + pulse_steps
        wave_start = 0
        if first < 0:
            if strict:
                raise ValueError(
                    f"a pulse at {onset:g} ms does not fit in a {stop - start:g} ms run"
                )
            wave_start = -first
            first = 0
        if last > n_steps:
            if strict:
                raise ValueError(
                    f"a pulse at {onset:g} ms does not fit in a {stop - start:g} ms run"
                )
            last = n_steps
        if first >= last:
            continue
        ch_arr = _np.asarray(channels, dtype=_np.int64)
        amps = _np.broadcast_to(_np.asarray(amplitude, dtype=_np.float64), ch_arr.shape)
        for ch, amp in zip(ch_arr, amps, strict=False):
            if amp == 0.0:
                continue
            wave = waveform.render(pulse_steps, float(amp), dt=dt)[
                wave_start : wave_start + (last - first)
            ]
            if _USES_JAX:
                inputs = inputs.at[slice(first, last), int(ch)].set(wave)
            else:
                inputs[first:last, int(ch)] = wave

    return inputs


class ScheduledPolicy(Policy):
    """Composable policy factored into ``Schedule x Selector x Waveform``."""

    n_channels: int = Field(gt=0)
    dt: float = Field(default=1.0, gt=0)
    duration: float | None = Field(default=None, gt=0)
    schedule: Schedule
    selector: Selector
    waveform: Waveform = Field(default_factory=Monophasic)

    def events(
        self,
    ) -> list[tuple[float, tuple[int, ...], float, float | tuple[float, ...]]]:
        onsets = self.schedule.times()
        chosen = self.selector.select(len(onsets))
        return [(t, ch, w, amp) for t, (ch, w, amp) in zip(onsets, chosen, strict=True)]

    @property
    def extent(self) -> float | None:
        if self.duration is not None:
            return self.duration
        evs = self.events()
        if not evs:
            return 0.0
        return max(t + w for t, _, w, _ in evs)

    def window(self, start: float, stop: float, dt: float) -> Array:
        return _render_events(
            self.events(),
            self.waveform,
            n_channels=self.n_channels,
            start=start,
            stop=stop,
            dt=dt,
            strict=False,
        )

    def __call__(self, observation: Any = None) -> Array:
        del observation
        stop = self.extent or 0.0
        return _render_events(
            self.events(),
            self.waveform,
            n_channels=self.n_channels,
            start=0.0,
            stop=stop,
            dt=self.dt,
            strict=False,
        )
