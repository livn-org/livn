from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from livn.io.base import IO, Partition, SpatialPartition, _check_stimulus_size
from livn.stimulus import CANONICAL_UNITS, Stimulus, _checked_units

_SUPPORTED_MODES = ("current",)


def _exact_int(value: Any, *, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an exact integer, got {value!r}")
    return int(value)


def validate_gids_by_group(raw_groups: Any) -> dict[int, np.ndarray]:
    if isinstance(raw_groups, (str, bytes)) or not isinstance(
        raw_groups, (Mapping, Sequence)
    ):
        raise ValueError(
            f"gids_by_group must be a mapping or sequence of GID sequences, got {type(raw_groups).__name__}"
        )
    if isinstance(raw_groups, Mapping):
        parsed_keys: list[tuple[int, Any]] = []
        seen_keys: set[int] = set()
        for raw_k, raw_v in raw_groups.items():
            k = _exact_int(raw_k, label="Partition group key")
            if k < 0 or k in seen_keys:
                raise ValueError(f"Invalid or duplicate partition group key {raw_k!r}")
            seen_keys.add(k)
            parsed_keys.append((k, raw_v))
        n_groups = len(parsed_keys)
        if seen_keys != set(range(n_groups)):
            raise ValueError(
                f"Partition group keys must be contiguous 0..{n_groups - 1}, "
                f"got {sorted(seen_keys)!r}"
            )
        items = sorted(parsed_keys, key=lambda pair: pair[0])
    else:
        items = list(enumerate(raw_groups))

    seen_gids: set[int] = set()
    out: dict[int, np.ndarray] = {}
    for g, raw_members in items:
        if isinstance(raw_members, np.ndarray):
            if raw_members.dtype == np.bool_ or not np.issubdtype(
                raw_members.dtype, np.integer
            ):
                raise ValueError(
                    f"Partition group {g} GIDs must have integer dtype, got {raw_members.dtype}"
                )
            members_list = raw_members.ravel().tolist()
        elif isinstance(raw_members, (str, bytes)) or not isinstance(
            raw_members, Sequence
        ):
            raise ValueError(
                f"Partition group {g} must be a sequence of integer GIDs, "
                f"got {type(raw_members).__name__}"
            )
        else:
            members_list = list(raw_members)

        clean: list[int] = []
        for raw_gid in members_list:
            gid = _exact_int(raw_gid, label=f"Partition group {g} GID")
            if gid < 0:
                raise ValueError(
                    f"PartitionedInput GIDs must be non-negative integers, got {gid} in group {g}"
                )
            if gid in seen_gids:
                raise ValueError(
                    f"Duplicate target GID {gid} in PartitionedInput (group {g})"
                )
            seen_gids.add(gid)
            clean.append(gid)
        out[g] = np.asarray(clean, dtype=np.int64)
    return out


def _partition_from_spec(spec: Partition | Mapping[str, Any]) -> Partition:
    if isinstance(spec, Partition):
        return spec
    if not isinstance(spec, Mapping) or "gids_by_group" not in spec:
        raise TypeError(
            "PartitionedInput requires a Partition, SpatialPartition, or partition mapping "
            f"with 'gids_by_group', got {type(spec).__name__}"
        )
    gids_by_group = validate_gids_by_group(spec["gids_by_group"])
    all_gids = [int(x) for g in gids_by_group.values() for x in g.tolist()]
    max_gid = max(all_gids) if all_gids else 0
    group_of_gid = np.full(max_gid + 1, -1, dtype=np.int64)
    for idx, arr in gids_by_group.items():
        if len(arr) > 0:
            group_of_gid[arr] = idx
    labels = (
        tuple(str(x) for x in spec["labels"])
        if spec.get("labels") is not None
        else None
    )
    centers = (
        np.asarray(spec["centers"], dtype=np.float64)
        if spec.get("centers") is not None
        else None
    )
    raw_bounds = spec.get("bounds")
    bounds = (
        (
            float(raw_bounds[0]),
            float(raw_bounds[1]),
            float(raw_bounds[2]),
            float(raw_bounds[3]),
        )
        if raw_bounds is not None and len(raw_bounds) == 4
        else None
    )
    if centers is not None or bounds is not None:
        return SpatialPartition(
            group_of_gid=group_of_gid,
            gids_by_group=gids_by_group,
            labels=labels,
            centers=centers,
            bounds=bounds,
        )
    return Partition(
        group_of_gid=group_of_gid,
        gids_by_group=gids_by_group,
        labels=labels,
    )


class PartitionedInput(IO):
    """Direct per-group stimulation over a :class:`Partition` or :class:`SpatialPartition`."""

    def __init__(
        self,
        partition: Partition | Mapping[str, Any],
        *,
        input_mode: str = "current",
        units: str | None = None,
        channel_ids: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        centers: np.ndarray | Sequence[Sequence[float]] | None = None,
        bounds: tuple[float, float, float, float] | None = None,
    ):
        partition = _partition_from_spec(partition)
        if input_mode not in _SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported input_mode {input_mode!r}; supported modes: {_SUPPORTED_MODES!r}"
            )
        eff_units = CANONICAL_UNITS[input_mode] if units is None else units
        self._units = _checked_units(input_mode, eff_units)
        self.input_mode = input_mode

        n_groups = int(partition.n_groups)
        validated = validate_gids_by_group(partition.gids_by_group)
        if len(validated) != n_groups:
            raise ValueError(
                f"Partition n_groups ({n_groups}) != gids_by_group length ({len(validated)})"
            )

        self.partition = partition

        if channel_ids is None:
            if partition.labels is not None and len(partition.labels) == n_groups:
                cids = tuple(str(x) for x in partition.labels)
            else:
                cids = tuple(f"group_{g}" for g in range(n_groups))
        else:
            cids = tuple(str(x) for x in channel_ids)
        if len(cids) != n_groups:
            raise ValueError(
                f"channel_ids length ({len(cids)}) must match n_groups ({n_groups})"
            )
        if len(set(cids)) != len(cids):
            raise ValueError(f"Duplicate channel_ids in PartitionedInput: {cids!r}")
        self._channel_ids = cids

        if labels is not None:
            lbls: tuple[str, ...] | None = tuple(str(x) for x in labels)
            if len(lbls) != n_groups:
                raise ValueError(
                    f"labels length ({len(lbls)}) must match n_groups ({n_groups})"
                )
            self.labels = lbls
        elif partition.labels is not None:
            self.labels = tuple(str(x) for x in partition.labels)
        else:
            self.labels = None

        raw_centers = (
            centers
            if centers is not None
            else (
                partition.centers if isinstance(partition, SpatialPartition) else None
            )
        )
        if raw_centers is not None:
            c_arr = np.asarray(raw_centers, dtype=np.float64)
            if c_arr.ndim != 2 or c_arr.shape[0] != n_groups or c_arr.shape[1] < 2:
                raise ValueError(
                    f"centers must have shape ({n_groups}, >=2), got {c_arr.shape}"
                )
            self.centers: np.ndarray | None = c_arr[:, :2].copy()
        else:
            self.centers = None

        raw_bounds = (
            bounds
            if bounds is not None
            else (partition.bounds if isinstance(partition, SpatialPartition) else None)
        )
        if raw_bounds is not None:
            b_tuple = tuple(float(v) for v in raw_bounds)
            if len(b_tuple) != 4:
                raise ValueError(f"bounds must have 4 elements, got {b_tuple!r}")
            self.bounds: tuple[float, float, float, float] | None = (
                b_tuple[0],
                b_tuple[1],
                b_tuple[2],
                b_tuple[3],
            )
        else:
            self.bounds = None

    @property
    def num_channels(self) -> int:
        return int(self.partition.n_groups)

    @property
    def channel_ids(self) -> tuple[str, ...]:
        return self._channel_ids

    @property
    def input_units(self) -> str:
        return self._units

    @property
    def site_xy(self) -> np.ndarray | None:
        return None if self.centers is None else self.centers.copy()

    def _get_input_space(self):
        import gymnasium

        return gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_channels,),
            dtype=np.float32,
        )

    def local(self, env) -> PartitionedInput:
        """Return a copy restricted to ``env``'s rank-local GIDs."""
        return PartitionedInput(
            self.partition.local(env),
            input_mode=self.input_mode,
            units=self._units,
            channel_ids=self._channel_ids,
            labels=self.labels,
            centers=self.centers,
            bounds=self.bounds,
        )

    def _target_layout(
        self, neuron_coordinates: Any | None
    ) -> tuple[np.ndarray, np.ndarray]:
        local_gids = self.partition.local_gids
        if neuron_coordinates is not None:
            nc = np.asarray(neuron_coordinates)
            if nc.ndim == 2:
                coord_gids = (
                    frozenset(int(g) for g in nc[:, 0].tolist())
                    if len(nc) > 0 and nc.shape[1] >= 1
                    else frozenset()
                )
                local_gids = (
                    coord_gids if local_gids is None else (local_gids & coord_gids)
                )
        return self.partition.gid_layout(local_gids=local_gids)

    def cell_stimulus(
        self,
        neuron_coordinates: Any,
        channel_inputs: Any,
        dt: float = 1.0,
    ) -> Stimulus:
        arr = np.asarray(channel_inputs, dtype=np.float32)
        autobatch = False
        if arr.ndim == 2:
            autobatch = True
            arr = arr[np.newaxis, ...]
        if arr.ndim != 3:
            raise ValueError(
                f"channel_inputs must have shape (timestep, n_channels) or "
                f"(batch, timestep, n_channels), got {arr.shape}"
            )
        if arr.shape[-1] != self.num_channels:
            raise ValueError(
                f"channel_inputs has {arr.shape[-1]} channels, expected {self.num_channels}"
            )

        all_gids, group_idx = self._target_layout(neuron_coordinates)
        _check_stimulus_size(
            int(arr.shape[-2]),
            len(all_gids),
            arr.dtype.itemsize,
            n_reached=len(all_gids),
        )
        if len(all_gids) == 0:
            out = np.zeros((*arr.shape[:-1], 0), dtype=np.float32)
        else:
            out = arr[..., group_idx].astype(np.float32, copy=False)
        if autobatch:
            out = out[0]
        return Stimulus(
            array=out,
            dt=dt,
            gids=all_gids,
            input_mode=self.input_mode,
            units=self._units,
        )

    def channel_recording(self, neuron_coordinates, ii, *recordings):
        raise NotImplementedError(f"{type(self).__name__} does not support recording")

    def potential_recording(self, distances, membrane_currents_uA, dt=None, key=None):
        raise NotImplementedError(f"{type(self).__name__} does not support recording")

    def serialize(self) -> dict[str, Any]:
        # Constructor-compatible kwargs; never serialise rank-local state or 'cls'
        part_doc: dict[str, Any] = {
            "gids_by_group": [
                np.asarray(self.partition.gids_by_group[g], dtype=np.int64).tolist()
                for g in range(self.num_channels)
            ]
        }
        if self.labels is not None:
            part_doc["labels"] = list(self.labels)
        if self.centers is not None:
            part_doc["centers"] = self.centers.tolist()
        if self.bounds is not None:
            part_doc["bounds"] = list(self.bounds)
        return {
            "partition": part_doc,
            "input_mode": self.input_mode,
            "units": self._units,
            "channel_ids": list(self._channel_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartitionedInput:
        if "partition" in data:
            return cls(
                data["partition"],
                input_mode=str(data.get("input_mode", "current")),
                units=data.get("units"),
                channel_ids=data.get("channel_ids"),
                labels=data.get("labels"),
                centers=data.get("centers"),
                bounds=data.get("bounds"),
            )
        # Flat wire adapter for livn.partitioned_input/1 RSF payload
        part_doc: dict[str, Any] = {
            "gids_by_group": data["gids_by_group"],
            "labels": data.get("labels"),
            "centers": data.get("centers"),
            "bounds": data.get("bounds"),
        }
        return cls(
            part_doc,
            input_mode=str(data.get("input_mode", "current")),
            units=data.get("units"),
            channel_ids=data.get("channel_ids"),
        )


__all__ = ["PartitionedInput"]
