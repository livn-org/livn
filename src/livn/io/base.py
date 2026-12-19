"""IO

i = neuron_gid
c = channel_id
x = x coordinate
y = y coordinate
z = z coordinate
p = payload value (distance, induction strength etc.)
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as _np

from livn.backend import backend
from livn.utils import (
    Jsonable,
    class_path,
    import_instance,
    is_traced,
    lnp,
    with_fields,
)

if TYPE_CHECKING:
    import gymnasium

    from livn.stimulus import Stimulus
    from livn.types import Array, Float, Int

_USES_JAX = False

if "ax" in backend():
    import equinox as eqx
    import jax.numpy as np

    _USES_JAX = True
    Module = eqx.Module

    def static_field(default):
        return eqx.field(default=default, static=True)

else:
    import numpy as np

    Module = object

    def static_field(default):
        return dataclasses.field(default=default)


def _plain(value):
    """A JSON-ready copy of a field value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, _np.floating)):
        return float(value)
    return _np.asarray(value, dtype=float).tolist()


class Component(Module):
    if not _USES_JAX:

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            dataclasses.dataclass(cls)

    def serialize(self) -> dict:
        document = {"cls": class_path(self)}
        for f in dataclasses.fields(self):
            document[f.name] = _plain(getattr(self, f.name))
        return document

    def set_params(self, params: dict):
        known = {f.name for f in dataclasses.fields(self)}
        unknown = sorted(k for k in params if k not in known)
        if unknown:
            raise KeyError(
                f"{unknown} are not parameters of {type(self).__name__}; "
                f"its parameters are {sorted(known)}"
            )

        def coerce(old, new):
            if old is None or (
                isinstance(old, (float, int)) and not isinstance(old, bool)
            ):
                return None if new is None else float(new)
            if isinstance(old, bool):
                return bool(new)
            return lnp().asarray(new, dtype=getattr(old, "dtype", None))

        return with_fields(
            self, **{k: coerce(getattr(self, k), v) for k, v in params.items()}
        )


DEFAULT_MAX_STIMULUS_GB = 5.0
MAX_STIMULUS_GB_ENV = "LIVN_MAX_STIMULUS_GB"


def _max_stimulus_bytes() -> float:
    """The ceiling in bytes; `0` or `inf` in the environment removes it."""
    given = os.environ.get(MAX_STIMULUS_GB_ENV)
    if given is None:
        return DEFAULT_MAX_STIMULUS_GB * 2**30
    try:
        limit = float(given)
    except ValueError:
        raise ValueError(
            f"{MAX_STIMULUS_GB_ENV}={given!r} is not a number of gigabytes"
        ) from None
    return float("inf") if limit <= 0 else limit * 2**30


def _check_stimulus_size(n_timesteps: int, n_gids: int, itemsize: int, n_reached=None):
    limit = _max_stimulus_bytes()
    size = float(n_timesteps) * float(n_gids) * float(itemsize)
    if size <= limit:
        return

    reach = ""
    if n_reached is not None and n_reached < n_gids:
        reach = f", of which {n_reached:,} are within reach of the driven channels"
    from livn.stimulus import STIMULUS_CHUNK_MB_ENV

    raise MemoryError(
        f"a [{n_timesteps:,} x {n_gids:,}] stimulus of "
        f"{itemsize}-byte values is {size / 2**30:.1f} GiB, over the "
        f"{limit / 2**30:.1f} GiB ceiling.\n"
        f"A stimulus is dense in time and cells: {n_timesteps:,} timesteps over "
        f"{n_gids:,} cells{reach}. Pass a `Policy` to `run` rather than an "
        "array as a policy is expanded onto cells one "
        f"window at a time and never held whole ({STIMULUS_CHUNK_MB_ENV} sizes "
        f"the window). Raise {MAX_STIMULUS_GB_ENV} (in GiB) to override."
    )


def section_labels(neuron_coordinates):
    """`(gids, sections)` for every coordinate row."""
    import numpy as _np

    gids = _np.asarray(neuron_coordinates)[:, 0].astype(_np.int64)
    seen: dict[int, int] = {}
    sections = _np.empty(len(gids), dtype=_np.int64)
    for row, gid in enumerate(gids):
        gid = int(gid)
        sections[row] = seen.get(gid, 0)
        seen[gid] = sections[row] + 1
    return gids, sections


def coupled_sections(neuron_coordinates, cell_induction, dense: bool = False):
    """`(gids, sections, keep)` for non-zero columns."""
    import numpy as _np

    from livn.utils import is_traced

    if dense and is_traced(cell_induction):
        gids, sections = section_labels(neuron_coordinates)
        keep = _np.arange(len(gids), dtype=_np.int64)
        return gids, sections, keep

    induction = _np.asarray(cell_induction)
    n_rows = len(_np.asarray(neuron_coordinates))

    if dense:
        reached = _np.any(induction != 0.0, axis=0)
    else:
        columns = _np.arange(len(induction)) % max(1, n_rows)
        reached = _np.zeros(n_rows, dtype=bool)
        _np.logical_or.at(reached, columns, induction[:, 2] != 0.0)

    keep = _np.flatnonzero(reached)
    gids, sections = section_labels(neuron_coordinates)
    return gids[keep], sections[keep], keep


def _empty_array():
    return np.array([])


class IO(Jsonable):
    """
    IO

    partial-like utility to maintain state
    associated with an IO transformation
    """

    @classmethod
    def from_directory(cls, directory: str, comm=None):
        return cls.from_json(
            os.path.join(directory, cls.__name__.lower() + ".json"), comm=comm
        )

    def serialize(self) -> dict:
        return {}

    def parameter_children(self) -> dict:
        return {}

    def set_params(self, params: dict) -> IO:
        children = self.parameter_children()
        own: dict = {}
        nested: dict = {}
        for key, value in params.items():
            head, _, rest = key.partition("-")
            if rest and head in children:
                nested.setdefault(head, {})[rest] = value
            else:
                own[key] = value

        for name, values in nested.items():
            setattr(self, name, children[name].set_params(values))

        for name, value in own.items():
            if not hasattr(self, name):
                raise KeyError(
                    f"{name!r} is not a parameter of {type(self).__name__}"
                    + (f"; its children are {sorted(children)}" if children else "")
                )
            setattr(self, name, float(value))

        self.invalidate()
        return self

    def invalidate(self) -> None:
        if getattr(self, "_cell_induction", None) is not None:
            self._cell_induction = None
        self._induction_cache = None
        if getattr(self, "cell_measurement", None) is not None:
            self.cell_measurement = None
        for child in self.parameter_children().values():
            if hasattr(child, "invalidate"):
                child.invalidate()

    @property
    def num_channels(self) -> int:
        raise NotImplementedError("Please specify an IO")

    @property
    def input_units(self) -> str:
        """What the `channel_inputs` of `cell_stimulus` are measured in."""
        raise NotImplementedError("Please specify an IO")

    @property
    def channel_ids(self) -> Int[Array, " n_channel_ids"]:
        raise NotImplementedError("Please specify an IO")

    def reach(
        self, neuron_coordinates: Float[Array, "n_coords ixyz=4"]
    ) -> Float[Array, "n_channels n_coords"]:
        """Field induced per unit command at each coordinate row, per channel."""
        raise NotImplementedError("Please specify an IO")

    def distances(
        self, neuron_coordinates: Float[Array, "n_coords ixyz=4"]
    ) -> Float[Array, "n_sources*n_coords cip=3"]:
        """Triplets `[channel_id, gid, distance]` of every channel and coordinate row."""
        raise NotImplementedError("Please specify an IO")

    def _get_input_space(self) -> gymnasium.Space:
        import gymnasium

        return gymnasium.spaces.Box(low=0.0, high=1.0, shape=(self.num_channels,))

    @property
    def input_space(self) -> gymnasium.Space:
        if not hasattr(self, "_input_space"):
            self._input_space = self._get_input_space()
        return self._input_space

    def cell_stimulus(
        self,
        neuron_coordinates: Float[Array, "n_coords ixyz=4"],
        channel_inputs: Float[Array, "batch timestep n_channels"],
        dt: float = 1.0,
    ) -> Stimulus:
        """Transforms channel inputs into neural inputs."""
        raise NotImplementedError("Please specify an IO")

    def channel_recording(
        self,
        neuron_coordinates: Float[Array, "n_coords ixyz=4"],
        ii: Float[Array, " i"],
        *recordings: Float[Array, " _"],
    ) -> tuple[dict[int, Array], ...]:
        """Transforms neural recordings identified by their gids into per channel recordings"""
        raise NotImplementedError("Please specify an IO")

    def source_gain(
        self,
        distances: Float[Array, "n_distances cip=3"],
    ) -> Float[Array, "n_channels n_recording_coords"]:
        """Compute the per-recording-coordinate gain matrix

        Parameters
        - distances: triplets [channel_id, gid, distance] as returned by `self.distances(...)`
        """
        raise NotImplementedError("Please specify an IO")

    @property
    def needs_dt(self) -> bool:
        """Whether `potential_recording` needs the sampling interval."""
        return False

    def potential_recording(
        self,
        distances: Float[Array, "n_distances cip=3"],
        membrane_currents_uA: Float[Array, "n_neurons timestep"],
        dt: float | None = None,
        key=None,
    ) -> Float[Array, "n_channels timestep"]:
        """Estimate the voltage recorded from the channels

        Parameters
        - distances: triplets [channel_id, gid, distance] as returned by `self.distances(...)`.
        - membrane_currents_uA: current per neuron index (aligned with the coordinate order
            used to compute `distances`). Shape must be (n_neurons, timestep).
        - dt: sampling interval in ms; required when the medium or a transfer filters in time.
        - key: random key for stochastic transfers (`Noise`); without one they pass the signal on.
        """
        raise NotImplementedError("Please specify an IO")

    @property
    def recording(self):
        from livn.io.recording import stack

        return stack()

    def recording_device(self) -> IO:
        return self

    def stimulating_device(self) -> IO:
        return self

    def observe(self, conditions=None, recording=None, key=None):
        """The channel signal `[n_channels, timestep]` of `recording` under `conditions`."""
        from livn.conditions import Conditions
        from livn.io.recording import as_composition

        recording = self.recording if recording is None else as_composition(recording)
        conditions = Conditions() if conditions is None else conditions
        return recording(conditions, key=key, io=self)


class _Static:
    def __init__(self, value):
        self.value = value

    def _members(self):
        return self.value if isinstance(self.value, tuple) else (self.value,)

    def __eq__(self, other):
        if not isinstance(other, _Static):
            return False
        a, b = self._members(), other._members()
        return len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True))

    def __hash__(self):
        return hash(tuple(id(x) for x in self._members()))


def _unique(*devices):
    seen: list = []
    for device in devices:
        if not any(device is other for other in seen):
            seen.append(device)
    return seen


def _bound(device, medium, transfers):
    bound = copy.copy(device)
    if hasattr(bound, "medium"):
        bound.medium = medium
    bound._stack = transfers
    return bound


def _device(spec):
    device = import_instance(spec)
    if not isinstance(device, IO) or isinstance(device, ComposedIO | InputDevices):
        raise TypeError(
            f"a device is a single IO such as MEA or LightArray, not {spec!r}"
        )
    return device


def _input_devices(spec, out_device) -> list:
    if spec is None:
        return [out_device]
    spec = import_instance(spec) if not isinstance(spec, list | tuple) else spec
    if isinstance(spec, InputDevices):
        spec = spec.devices
    if not isinstance(spec, list | tuple):
        return [_device(spec)]
    if not spec:
        raise ValueError("inputs=[] names no stimulating device")
    return [out_device if d == "outputs" else _device(d) for d in spec]


class InputDevices(IO):
    """Several stimulating devices in one preparation, e.g. two light sources."""

    def __init__(self, devices):
        devices = [_device(d) for d in devices]
        if len(devices) < 2:
            raise ValueError("InputDevices groups two or more stimulating devices")
        self.devices = tuple(devices)

    @classmethod
    def _of(cls, devices) -> InputDevices:
        new = cls.__new__(cls)
        new.devices = tuple(devices)
        return new

    def serialize(self) -> dict:
        def document(device):
            doc = {"cls": class_path(device), **device.serialize()}
            doc.pop("medium", None)
            return doc

        return {"devices": [document(d) for d in self.devices]}

    def parameter_children(self) -> dict:
        return {str(k): d for k, d in enumerate(self.devices)}

    def set_params(self, params: dict) -> InputDevices:
        devices = list(self.devices)
        for key, value in params.items():
            head, _, rest = key.partition("-")
            if not head.isdigit() or int(head) >= len(devices) or not rest:
                raise KeyError(
                    f"{key!r}: a device of InputDevices is addressed by its "
                    f"position, '<0..{len(devices) - 1}>-<parameter>'"
                )
            if rest.partition("-")[0] == "medium":
                raise KeyError(f"{key!r}: the medium is shared, address it as '{rest}'")
            devices[int(head)].set_params({rest: value})
        self.devices = tuple(devices)
        return self

    def invalidate(self) -> None:
        for device in self.devices:
            device.invalidate()

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(int(d.num_channels) for d in self.devices)

    @property
    def num_channels(self) -> int:
        return sum(self.sizes)

    @property
    def channel_ids(self) -> Int[Array, " n_channel_ids"]:
        return np.arange(self.num_channels, dtype=np.int32)

    @property
    def input_units(self) -> str | None:
        """The devices' common unit, or `None` when they differ."""
        units = {d.input_units for d in self.devices}
        return units.pop() if len(units) == 1 else None

    def split(self, channel_inputs) -> list:
        """The columns of `channel_inputs` `[..., n_channels]` each device commands."""
        channel_inputs = np.asarray(channel_inputs)
        if channel_inputs.shape[-1] != self.num_channels:
            raise ValueError(
                f"{channel_inputs.shape[-1]} input channels for devices of "
                f"{list(self.sizes)} channels ({self.num_channels} in all)"
            )
        edges = _np.cumsum((0, *self.sizes))
        return [
            channel_inputs[..., int(lo) : int(hi)]
            for lo, hi in itertools.pairwise(edges)
        ]

    def cell_stimulus(self, neuron_coordinates, channel_inputs, **kwargs):
        from livn.stimulus import ComposedStimulus

        return ComposedStimulus(
            *(
                device.cell_stimulus(neuron_coordinates, part, **kwargs)
                for device, part in zip(
                    self.devices, self.split(channel_inputs), strict=True
                )
            )
        )

    def reach(self, neuron_coordinates):
        """Each device's field per unit command, rows concatenated in channel order."""
        return np.concatenate(
            [np.asarray(d.reach(neuron_coordinates)) for d in self.devices], axis=0
        )


class ComposedIO(IO):
    """A stimulating device and a recording device in one preparation."""

    def __init__(self, inputs=None, outputs=None, medium=None, recording=None):
        from livn.io.medium import Medium
        from livn.io.recording import as_composition, is_transfer, stack
        from livn.io.transfer import Transfer

        if outputs is None:
            raise ValueError(
                "ComposedIO needs outputs: a device or [device, *transfers]"
            )

        stages = list(outputs) if isinstance(outputs, list | tuple) else [outputs]
        out_device = _device(stages[0])
        transfers = tuple(import_instance(t) for t in stages[1:])
        for k, t in enumerate(transfers, start=1):
            if callable(t) and not is_transfer(t):
                raise TypeError(
                    f"outputs[{k}] is {type(t).__name__}, a source of signal rather "
                    "than a transfer of it; compose it with the device's projection, "
                    "recording=Chain(Sum(extracellular=ExtracellularPotential(), ...), *transfers)"
                )
            if not isinstance(t, Transfer):
                raise TypeError(
                    f"outputs[{k}] is {type(t).__name__}, but every element after "
                    "the device must be a Transfer (channel to channel); only the "
                    "first element is a device"
                )
        if recording is None:
            recording = stack(*transfers)
        elif transfers:
            raise TypeError(
                "pass the transfers in recording=Chain(...) or in outputs=[device, "
                "*transfers], not both"
            )
        else:
            recording = as_composition(import_instance(recording))
        in_devices = _input_devices(inputs, out_device)

        if medium is None:
            media = [
                d.medium
                for d in _unique(*in_devices, out_device)
                if hasattr(d, "medium")
            ]
            default = Medium().serialize()
            chosen = [m for m in media if m.serialize() != default]
            if any(m.serialize() != chosen[0].serialize() for m in chosen[1:]):
                raise ValueError(
                    "the inputs and outputs devices carry different media; pass the "
                    "one `medium=` the composition uses"
                )
            medium = chosen[0] if chosen else Medium()
        else:
            medium = import_instance(medium)

        self._medium = medium
        self._recording = recording
        transfers = self.transfers
        self.outputs = _bound(out_device, medium, transfers)
        bound = [
            self.outputs if d is out_device else _bound(d, medium, transfers)
            for d in in_devices
        ]
        self.inputs = bound[0] if len(bound) == 1 else InputDevices._of(bound)

    def _devices(self) -> list:
        """Every device once: the recording device and each stimulating one."""
        inputs = self.inputs
        group = inputs.devices if isinstance(inputs, InputDevices) else (inputs,)
        return _unique(self.outputs, *group)

    @property
    def medium(self):
        return self._medium

    @medium.setter
    def medium(self, medium):
        self._medium = medium
        for device in self._devices():
            if hasattr(device, "medium"):
                device.medium = medium

    @property
    def recording(self):
        return self._recording

    @recording.setter
    def recording(self, recording):
        from livn.io.recording import as_composition

        self._recording = as_composition(recording)
        for device in self._devices():
            device._stack = self.transfers

    @property
    def transfers(self) -> tuple:
        from livn.io.recording import Chain

        recording = self._recording
        return tuple(recording.transfers) if isinstance(recording, Chain) else ()

    def recording_device(self) -> IO:
        return self.outputs

    def stimulating_device(self) -> IO:
        return self.inputs

    def __getattr__(self, name):
        # a single MEA that stimulates and records is still addressed as `io.<attr>`
        if name in (
            "inputs",
            "outputs",
            "_recording",
            "_medium",
        ) or name.startswith("__"):
            raise AttributeError(name)
        for device in (self.outputs, self.inputs):
            if hasattr(device, name):
                return getattr(device, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def parameter_children(self) -> dict:
        return {
            "inputs": self.inputs,
            "outputs": self.outputs,
            "medium": self.medium,
            "recording": self.recording,
        }

    def set_params(self, params: dict) -> ComposedIO:
        children = self.parameter_children()
        nested: dict = {}
        for key, value in params.items():
            head, _, rest = key.partition("-")
            if not rest or head not in children:
                raise KeyError(
                    f"{key!r} is not a parameter of {type(self).__name__}; "
                    f"its children are {sorted(children)}"
                )
            if head in ("inputs", "outputs") and rest.partition("-")[0] == "medium":
                raise KeyError(f"{key!r}: the medium is shared, address it as '{rest}'")
            nested.setdefault(head, {})[rest] = value

        for head, values in nested.items():
            updated = children[head].set_params(values)
            if head == "medium":
                self.medium = updated
            elif head == "recording":
                self.recording = updated
        self.invalidate()
        return self

    def invalidate(self) -> None:
        for device in self._devices():
            device.invalidate()

    def serialize(self) -> dict:
        from livn.io.recording import is_stack

        def document(device):
            doc = {"cls": class_path(device), **device.serialize()}
            doc.pop("medium", None)
            return doc

        if self.inputs is self.outputs:
            inputs = None
        elif isinstance(self.inputs, InputDevices):
            inputs = [
                "outputs" if d is self.outputs else document(d)
                for d in self.inputs.devices
            ]
        else:
            inputs = document(self.inputs)
        if not is_stack(self.recording):
            return {
                "inputs": inputs,
                "outputs": document(self.outputs),
                "medium": self.medium.serialize(),
                "recording": self.recording.serialize(),
            }
        stages = [document(self.outputs), *(t.serialize() for t in self.transfers)]
        return {
            "inputs": inputs,
            "outputs": stages if self.transfers else stages[0],
            "medium": self.medium.serialize(),
        }

    @property
    def needs_dt(self) -> bool:
        return self.outputs.needs_dt or self.recording.needs_dt

    @property
    def num_channels(self) -> int:
        return self.outputs.num_channels

    @property
    def input_units(self) -> str:
        return self.inputs.input_units

    @property
    def channel_ids(self) -> Int[Array, " n_channel_ids"]:
        return self.outputs.channel_ids

    def cell_stimulus(
        self,
        neuron_coordinates: Float[Array, "n_coords ixyz=4"],
        channel_inputs: Float[Array, "batch timestep n_channels"],
        **kwargs,
    ):
        return self.inputs.cell_stimulus(neuron_coordinates, channel_inputs, **kwargs)

    def reach(self, neuron_coordinates: Float[Array, "n_coords ixyz=4"]):
        return self.inputs.reach(neuron_coordinates)

    def channel_recording(
        self,
        neuron_coordinates: Float[Array, "n_coords ixyz=4"] | None,
        ii: Float[Array, " i"],
        *recordings: Float[Array, " _"],
    ) -> tuple[dict[int, Array], ...]:
        return self.outputs.channel_recording(neuron_coordinates, ii, *recordings)

    def source_gain(
        self,
        distances: Float[Array, "n_distances cip=3"],
    ) -> Float[Array, "n_channels n_recording_coords"]:
        return self.outputs.source_gain(distances)

    def potential_recording(
        self,
        distances: Float[Array, "n_distances cip=3"],
        membrane_currents_uA: Float[Array, "n_neurons timestep"],
        dt: float | None = None,
        key=None,
    ) -> Float[Array, "n_channels timestep"]:
        from livn.conditions import Conditions
        from livn.io.recording import apply, is_stack
        from livn.io.transfer import stage_key

        if not is_stack(self.recording):
            raise TypeError(
                "potential_recording(distances, ...) projects a plain stack; this "
                "IO's recording composition is evaluated by io.observe(conditions)"
            )
        signal = self.outputs.potential_recording(
            distances, membrane_currents_uA, dt=dt
        )
        conditions = Conditions(membrane_currents_uA=membrane_currents_uA, dt=dt)
        for k, (name, transfer) in enumerate(self.recording.items()[1:]):
            signal = apply(
                transfer,
                conditions,
                key=stage_key(key, k),
                signal=signal,
                io=self,
                name=name,
            )
        return signal

    def distances(
        self, neuron_coordinates: Float[Array, "n_coords ixyz=4"]
    ) -> Float[Array, "n_sources*n_coords cip=3"]:
        return self.outputs.distances(neuron_coordinates)


if _USES_JAX:
    import jax

    def _composed_flatten(io):
        children = (io._medium, io._recording)
        origin = io.__dict__.get("_origin")
        if (
            origin is not None
            and io.inputs is origin[1][0]
            and io.outputs is origin[1][1]
        ):
            return children, origin[0]
        return children, _Static((io.inputs, io.outputs))

    def _composed_unflatten(aux, children):
        from livn.io.recording import Chain

        medium, recording = children
        inputs, outputs = aux.value
        io = ComposedIO.__new__(ComposedIO)
        io._medium = medium
        io._recording = recording
        transfers = tuple(recording.transfers) if isinstance(recording, Chain) else ()
        io.outputs = _bound(outputs, medium, transfers)

        def rebound(device):
            return (
                io.outputs if device is outputs else _bound(device, medium, transfers)
            )

        io.inputs = (
            InputDevices._of(rebound(d) for d in inputs.devices)
            if isinstance(inputs, InputDevices)
            else rebound(inputs)
        )
        io._origin = (aux, (io.inputs, io.outputs))
        return io

    jax.tree_util.register_pytree_node(
        ComposedIO, _composed_flatten, _composed_unflatten
    )


def calculate_distances(
    source: Float[Array, "n_sources cxyz=4"],
    coords: Float[Array, "n_coords cxyz=4"],
) -> Float[Array, "n_sources*n_coords cip=3"]:
    """
    Calculate the Euclidean distances between each electrode and each coordinate.
    """
    xp = _np if not is_traced(source, coords) else np
    source = xp.asarray(source)
    coords = xp.asarray(coords)

    ex, ey, ez = source[:, 1], source[:, 2], source[:, 3]
    cx, cy, cz = coords[:, 1], coords[:, 2], coords[:, 3]

    ex = ex[:, xp.newaxis]
    ey = ey[:, xp.newaxis]
    ez = ez[:, xp.newaxis]

    distances = xp.sqrt((ex - cx) ** 2 + (ey - cy) ** 2 + (ez - cz) ** 2)

    channel_ids = xp.repeat(source[:, 0], len(coords))
    gids = xp.tile(coords[:, 0], len(source))

    return xp.column_stack((channel_ids, gids, distances.flatten()))


def channel_recording(
    ci: Float[Array, "n ci_"], ii: Float[Array, " i"], *recordings: Float[Array, " _"]
) -> tuple[dict[int, Array], ...]:
    """Given channel-neuron mapping, converts recording into per-channel recording"""
    r = tuple(defaultdict(_empty_array) for _ in range(len(recordings) + 1))
    ii = np.array(ii)
    for channel in np.unique(ci[:, 0]):
        gids = ci[ci[:, 0] == channel, 1].astype(int)
        channel_mask = np.isin(ii, gids)
        r[0][int(channel)] = ii[channel_mask]
        for q in range(len(recordings)):
            r[q + 1][int(channel)] = np.array(recordings[q])[channel_mask]

    if len(recordings) == 0:
        return dict(r[0])

    return tuple(dict(x) for x in r)


if _USES_JAX:

    def with_amplitude(distances, amplitudes):
        """`distances` with its last column replaced."""
        if not is_traced(distances, amplitudes):
            out = _np.array(distances, copy=True)
            out[:, -1] = amplitudes
            return out
        return np.asarray(distances).at[:, -1].set(amplitudes)

    def relative_distance(
        distances: Float[Array, "n_distances cip=3"],
        boundary: float,
        filter_out_of_bounds: bool = False,
    ) -> Float[Array, "n_distances cip=3"]:
        """
        Normalizes the distances within a boundary radius to [0, 1]
        and optionally discards out-of-bounds distances.
        """
        if not is_traced(distances):
            distances = _np.array(distances, copy=True)
            if filter_out_of_bounds:
                distances = distances[distances[:, -1] <= boundary]
            distances[:, -1] = distances[:, -1] / boundary
            return distances
        distances = np.array(distances)
        if filter_out_of_bounds:
            distances = distances[distances[:, -1] <= boundary]
        return distances.at[:, -1].set(distances[:, -1] / boundary)

    def induction_matrix(
        cell_induction: Float[Array, "n_inductions cip=3"],
        n_gids: int | None = None,
        *,
        n_channels: int | None = None,
        keep: Int[Array, " n_keep"] | None = None,
        dtype=None,
    ):
        per_coordinate = n_gids is not None
        induction_rows = _np.asarray(cell_induction)
        if n_gids is None:
            n_gids = len(np.unique(cell_induction[:, 1]))
        if n_channels is None:
            n_channels = len(_np.unique(induction_rows[:, 0]))

        channel_ids = induction_rows[:, 0].astype(int)
        amplitudes = cell_induction[:, 2]
        gids = induction_rows[:, 1].astype(int)

        matrix = np.zeros(
            (n_channels, n_gids), dtype=np.float32 if dtype is None else dtype
        )
        if per_coordinate:
            columns = _np.arange(induction_rows.shape[0]) % n_gids
        else:
            _unique, columns = np.unique(gids, return_inverse=True, size=n_gids)
        matrix = matrix.at[channel_ids, columns].set(amplitudes)
        n_reached = int(_np.count_nonzero(induction_rows[:, 2])) or None
        if keep is not None:
            matrix = matrix[:, keep]
        return matrix, n_reached

    def calculate_cell_stimulus(
        electrode_stimulus: Float[Array, "batch timestep n_channels"],
        c_induction: Float[Array, "n_inductions cip=3"] | None = None,
        n_gids: int | None = None,
        keep: Int[Array, " n_keep"] | None = None,
        matrix=None,
        n_reached: int | None = None,
    ) -> Float[Array, "batch timestep n_gids"]:
        stimulus = np.asarray(electrode_stimulus)
        _batch_size, n_timesteps, n_channels = electrode_stimulus.shape
        dtype = np.promote_types(stimulus.dtype, np.float32)

        if matrix is None:
            matrix, n_reached = induction_matrix(
                c_induction, n_gids, n_channels=n_channels, keep=keep, dtype=dtype
            )
        _check_stimulus_size(
            n_timesteps,
            matrix.shape[1],
            dtype.itemsize,
            n_reached=n_reached,
        )

        # reduce over gids -> [batch, timestep, n_gids]
        return np.einsum("btn,ng->btg", stimulus, matrix)


else:

    def with_amplitude(distances, amplitudes):
        """`distances` with its last column replaced."""
        out = np.array(distances, copy=True)
        out[:, -1] = amplitudes
        return out

    def relative_distance(
        distances: Float[Array, "n_distances cip=3"],
        boundary: float,
        filter_out_of_bounds: bool = False,
    ) -> Float[Array, "n_distances cip=3"]:
        """
        Normalizes the distances within a boundary radius to [0, 1]
        and optionally discards out-of-bounds distances.
        """
        if filter_out_of_bounds:
            distances = distances[distances[:, -1] <= boundary]
        distances[:, -1] = distances[:, -1] / boundary
        return distances

    def induction_matrix(
        cell_induction: Float[Array, "n_inductions cip=3"],
        n_gids: int | None = None,
        *,
        n_channels: int | None = None,
        keep: Int[Array, " n_keep"] | None = None,
        dtype=None,
    ):
        cell_induction = np.asarray(cell_induction)
        dtype = np.float32 if dtype is None else dtype

        channel_ids = cell_induction[:, 0].astype(int)
        gids = cell_induction[:, 1].astype(int)
        amplitudes = cell_induction[:, 2]

        if n_gids is None:
            n_gids = len(np.unique(gids))
            _, columns = np.unique(gids, return_inverse=True)
        else:
            if len(cell_induction) % n_gids:
                raise ValueError(
                    f"{len(cell_induction)} induction rows is not a whole "
                    f"number of channels over {n_gids} coordinates"
                )
            columns = np.arange(len(cell_induction)) % n_gids

        if n_channels is None:
            n_channels = len(np.unique(channel_ids))
        matrix = np.zeros((n_channels, n_gids), dtype=dtype)

        _, channel_indices = np.unique(channel_ids, return_inverse=True)
        matrix[channel_indices, columns] = amplitudes
        n_reached = int(np.count_nonzero(amplitudes)) or None
        if keep is not None:
            matrix = matrix[:, keep]
        return matrix, n_reached

    def calculate_cell_stimulus(
        electrode_stimulus: Float[Array, "batch timestep n_channels"],
        cell_induction: Float[Array, "n_inductions cip=3"] | None = None,
        n_gids: int | None = None,
        *args,
        keep: Int[Array, " n_keep"] | None = None,
        matrix=None,
        n_reached: int | None = None,
        **kwargs,
    ) -> Float[Array, "batch timestep n_gids"]:
        electrode_stimulus = np.asarray(electrode_stimulus)
        _batch_size, n_timesteps, _n_channels = electrode_stimulus.shape
        dtype = np.promote_types(electrode_stimulus.dtype, np.float32)

        if matrix is None:
            matrix, n_reached = induction_matrix(
                cell_induction,
                n_gids,
                n_channels=electrode_stimulus.shape[-1],
                keep=keep,
                dtype=dtype,
            )
        _check_stimulus_size(
            n_timesteps,
            matrix.shape[1],
            dtype.itemsize,
            n_reached=n_reached,
        )

        # reduce over gids -> [batch, timestep, n_gids]
        return np.matmul(electrode_stimulus, matrix)


def grid_positions(
    target,
    shape: tuple[int, int] = (2, 2),
    *,
    margin: float = 0.0,
    z: float = 0.0,
) -> np.ndarray:
    """Return ``(nx * ny, 4)`` float64 ``[id, x, y, z]`` coordinates on a regular grid.

    ``target`` may be a ``System`` (uses ``target.neuron_coordinates``), an
    ``(N, >=2)`` coordinate array (``[gid, x, y, ...]`` when 4+ columns, else
    ``[x, y, ...]``), or a ``(x_lo, x_hi, y_lo, y_hi)`` 4-tuple.
    ``margin`` is the fractional inset from each edge (e.g. ``0.3`` places a
    2x2 grid at 30% and 70% of the span).
    """
    import numpy as _np

    nx, ny = int(shape[0]), int(shape[1])
    if nx < 1 or ny < 1:
        raise ValueError(f"grid shape must be positive, got {shape!r}")
    if not (0.0 <= margin < 0.5):
        raise ValueError(f"margin must lie in [0, 0.5), got {margin!r}")

    if hasattr(target, "neuron_coordinates"):
        coords = _np.asarray(target.neuron_coordinates, dtype=_np.float64)
        xs, ys = coords[:, 1], coords[:, 2]
        x_lo, x_hi = float(xs.min()), float(xs.max())
        y_lo, y_hi = float(ys.min()), float(ys.max())
    elif (
        isinstance(target, (tuple, list))
        and len(target) == 4
        and all(isinstance(v, (int, float)) for v in target)
    ):
        x_lo, x_hi, y_lo, y_hi = (float(v) for v in target)
    else:
        arr = _np.asarray(target, dtype=_np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(
                "target must be a System, a (x_lo, x_hi, y_lo, y_hi) tuple, "
                "or a 2D coordinate array"
            )
        offset = 1 if arr.shape[1] >= 4 else 0
        x_lo, x_hi = float(arr[:, offset].min()), float(arr[:, offset].max())
        y_lo, y_hi = float(arr[:, offset + 1].min()), float(arr[:, offset + 1].max())

    x_span = x_hi - x_lo
    y_span = y_hi - y_lo
    xs = (
        _np.array([x_lo + 0.5 * x_span])
        if nx == 1
        else _np.linspace(x_lo + margin * x_span, x_hi - margin * x_span, nx)
    )
    ys = (
        _np.array([y_lo + 0.5 * y_span])
        if ny == 1
        else _np.linspace(y_lo + margin * y_span, y_hi - margin * y_span, ny)
    )
    rows = [
        [iy * nx + ix, float(x), float(y), float(z)]
        for iy, y in enumerate(ys)
        for ix, x in enumerate(xs)
    ]
    return _np.asarray(rows, dtype=_np.float64)


@dataclasses.dataclass(frozen=True)
class Partition:
    """Generic topological or categorical mapping of source GIDs into discrete groups."""

    group_of_gid: Any
    gids_by_group: dict[int, Any]
    labels: tuple[str, ...] | None = None
    local_gids: frozenset[int] | None = None

    @property
    def n_groups(self) -> int:
        return len(self.gids_by_group)

    def local(self, env) -> Partition:
        """Return a copy annotated with ``env``'s rank-local GIDs."""
        cells = getattr(env, "cells", None)
        if cells is None:
            return self
        gids = frozenset(int(g) for pop_cells in cells.values() for g in pop_cells)
        return dataclasses.replace(self, local_gids=gids)

    def gid_layout(
        self,
        *,
        groups: Any = None,
        local_gids: frozenset[int] | set[int] | None = None,
    ) -> tuple[_np.ndarray, _np.ndarray]:
        n_groups = int(self.n_groups)
        target_groups = range(n_groups) if groups is None else groups
        eff_local = self.local_gids if local_gids is None else local_gids
        gid_chunks: list[_np.ndarray] = []
        grp_chunks: list[_np.ndarray] = []
        for g in target_groups:
            gi = int(g)
            if gi < 0 or gi >= n_groups or gi not in self.gids_by_group:
                raise ValueError(
                    f"Invalid partition group index {gi!r} for n_groups={n_groups}"
                )
            gids_g = _np.asarray(self.gids_by_group[gi], dtype=_np.int64).ravel()
            if eff_local is not None:
                gids_g = _np.asarray(
                    [gid for gid in gids_g.tolist() if gid in eff_local],
                    dtype=_np.int64,
                )
            if len(gids_g) > 0:
                gid_chunks.append(gids_g)
                grp_chunks.append(_np.full(len(gids_g), gi, dtype=_np.int64))
        if not gid_chunks:
            return _np.empty(0, dtype=_np.int64), _np.empty(0, dtype=_np.int64)
        return _np.concatenate(gid_chunks), _np.concatenate(grp_chunks)

    @classmethod
    def from_labels(cls, gids, labels) -> Partition:
        """Build a categorical partition from per-GID labels (e.g. populations)."""
        gids_arr = _np.asarray(gids, dtype=_np.int64).ravel()
        label_arr = _np.asarray(labels, dtype=str).ravel()
        unique = tuple(sorted(set(label_arr.tolist())))
        max_gid = int(gids_arr.max()) if len(gids_arr) > 0 else 0
        group_of_gid = _np.full(max_gid + 1, -1, dtype=_np.int64)
        gids_by_group: dict[int, Any] = {}
        for idx, name in enumerate(unique):
            mask = label_arr == name
            group_of_gid[gids_arr[mask]] = idx
            gids_by_group[idx] = gids_arr[mask]
        return cls(
            group_of_gid=group_of_gid,
            gids_by_group=gids_by_group,
            labels=unique,
        )


@dataclasses.dataclass(frozen=True)
class SpatialPartition(Partition):
    """Spatial :class:`Partition` carrying site/cell centers and bounding box."""

    centers: Any = None
    bounds: tuple[float, float, float, float] | None = None

    @classmethod
    def from_grid(
        cls,
        gids,
        coords,
        shape: tuple[int, int] = (4, 4),
        *,
        quantiles: bool = False,
    ) -> SpatialPartition:
        """Partition ``gids`` at ``coords`` into an ``nx x ny`` grid (or quantiles)."""
        nx, ny = int(shape[0]), int(shape[1])
        n_groups = nx * ny
        gids_arr = _np.asarray(gids, dtype=_np.int64).ravel()
        max_gid = int(gids_arr.max()) if len(gids_arr) > 0 else 0
        group_of_gid = _np.full(max_gid + 1, -1, dtype=_np.int64)

        if coords is None or len(coords) == 0:
            order = _np.argsort(gids_arr)
            ranks = _np.empty(len(gids_arr), dtype=_np.int64)
            ranks[order] = _np.clip(
                _np.arange(len(gids_arr)) * n_groups // max(len(gids_arr), 1),
                0,
                n_groups - 1,
            )
            group_of_gid[gids_arr] = ranks
            hi = float(max(n_groups - 1, 1))
            centers = _np.column_stack(
                [_np.linspace(0.0, hi, n_groups), _np.zeros(n_groups)]
            )
            gids_by_group = {z: gids_arr[ranks == z] for z in range(n_groups)}
            return cls(
                group_of_gid=group_of_gid,
                gids_by_group=gids_by_group,
                centers=centers,
                bounds=(0.0, hi, -1.0, 1.0),
            )

        xy = _np.asarray(coords, dtype=_np.float64)
        xs, ys = xy[:, 0], xy[:, 1]
        x_lo, x_hi = float(xs.min()), float(xs.max())
        y_lo, y_hi = float(ys.min()), float(ys.max())
        if quantiles:
            x_edges = _np.quantile(xs, _np.linspace(0.0, 1.0, nx + 1)[1:-1])
            y_edges = _np.quantile(ys, _np.linspace(0.0, 1.0, ny + 1)[1:-1])
            gx = _np.searchsorted(x_edges, xs, side="left")
            gy = _np.searchsorted(y_edges, ys, side="left")
        else:
            gx = _np.clip(
                ((xs - x_lo) / max(x_hi - x_lo, 1e-6) * nx).astype(_np.int64),
                0,
                nx - 1,
            )
            gy = _np.clip(
                ((ys - y_lo) / max(y_hi - y_lo, 1e-6) * ny).astype(_np.int64),
                0,
                ny - 1,
            )
        grp = gy * nx + gx
        group_of_gid[gids_arr] = grp
        centers = _np.zeros((n_groups, 2), dtype=_np.float64)
        gids_by_group = {}
        for z in range(n_groups):
            mask = grp == z
            gids_by_group[z] = gids_arr[mask]
            if mask.any():
                centers[z, 0] = float(xs[mask].mean())
                centers[z, 1] = float(ys[mask].mean())
            else:
                centers[z, 0] = x_lo + ((z % nx + 0.5) / nx) * (x_hi - x_lo)
                centers[z, 1] = y_lo + ((z // nx + 0.5) / ny) * (y_hi - y_lo)
        return cls(
            group_of_gid=group_of_gid,
            gids_by_group=gids_by_group,
            centers=centers,
            bounds=(x_lo, x_hi, y_lo, y_hi),
        )

    @classmethod
    def from_sites(cls, gids, coords, sites) -> SpatialPartition:
        """Assign ``gids`` at ``coords`` to nearest sites (MEA, PatternedLight, or array)."""
        gids_arr = _np.asarray(gids, dtype=_np.int64).ravel()
        max_gid = int(gids_arr.max()) if len(gids_arr) > 0 else 0
        group_of_gid = _np.full(max_gid + 1, -1, dtype=_np.int64)

        if hasattr(sites, "electrode_coordinates"):
            site_xy = _np.asarray(sites.electrode_coordinates, dtype=_np.float64)[
                :, 1:3
            ]
        elif hasattr(sites, "spots"):
            site_xy = _np.asarray(sites.spots, dtype=_np.float64)[:, 1:3]
        else:
            arr = _np.asarray(sites, dtype=_np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError(
                    "sites must be an MEA/PatternedLight or a 2D array of coordinates"
                )
            site_xy = arr[:, 1:3] if arr.shape[1] >= 4 else arr[:, :2]

        if coords is None or len(coords) == 0:
            raise ValueError("nearest-site partition requires source coordinates")
        xy = _np.asarray(coords, dtype=_np.float64)[:, :2]
        d2 = ((xy[:, None, :] - site_xy[None, :, :]) ** 2).sum(axis=-1)
        grp = _np.argmin(d2, axis=1).astype(_np.int64)
        group_of_gid[gids_arr] = grp
        gids_by_group = {z: gids_arr[grp == z] for z in range(len(site_xy))}
        bounds = (
            float(xy[:, 0].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].min()),
            float(xy[:, 1].max()),
        )
        return cls(
            group_of_gid=group_of_gid,
            gids_by_group=gids_by_group,
            centers=site_xy.copy(),
            bounds=bounds,
        )

    @classmethod
    def from_env(
        cls,
        env,
        shape: tuple[int, int] = (4, 4),
        *,
        population: str | None = None,
        quantiles: bool = False,
    ) -> SpatialPartition:
        """Partition cells of ``env``."""
        from livn.utils import P

        comm = getattr(env, "comm", None)
        part: SpatialPartition | None = None
        if P.is_root(comm=comm):
            if population is not None:
                coords = _np.asarray(env.system.coordinate_array(population))
                if len(coords) > 0:
                    sim_gids = getattr(env, "selection", None)
                    if isinstance(sim_gids, dict) and population in sim_gids:
                        keep = _np.isin(
                            coords[:, 0].astype(_np.int64),
                            _np.asarray(sim_gids[population], dtype=_np.int64),
                        )
                        coords = coords[keep]
                    part = cls.from_grid(
                        coords[:, 0], coords[:, 1:], shape, quantiles=quantiles
                    )
                else:
                    start, count = env.system.population_ranges[population]
                    gids = _np.arange(
                        int(start), int(start) + int(count), dtype=_np.int64
                    )
                    part = cls.from_grid(gids, None, shape)
            else:
                coords = _np.asarray(
                    env.active_neuron_coordinates()
                    if hasattr(env, "active_neuron_coordinates")
                    else env.system.neuron_coordinates
                )
                part = cls.from_grid(
                    coords[:, 0],
                    coords[:, 1:] if coords.shape[1] > 1 else None,
                    shape,
                    quantiles=quantiles,
                )
        resolved = P.broadcast(part, comm=comm) if comm is not None else part
        assert resolved is not None
        return resolved.local(env)  # type: ignore[return-value]
