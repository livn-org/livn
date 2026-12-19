from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from livn.io import IO
    from livn.run import Events, Run

__all__ = [
    "BinnedInputs",
    "Bounds",
    "Missing",
    "Recording",
    "bin_inputs",
    "bin_spikes",
    "group_sources",
    "map_blocks",
    "open",
    "spatial_project",
    "store",
]


class Missing(LookupError):
    """The recording does not hold what was promised."""


@runtime_checkable
class Recording(Protocol):
    fs: float
    io: IO | None
    channel_ids: np.ndarray
    bad_channels: np.ndarray
    metadata: dict

    @property
    def segments(self) -> int: ...

    def num_samples(self, segment: int) -> int: ...

    def valid_spans(self, segment: int) -> np.ndarray:
        """``(k, 2)`` int64 ``[start, stop)`` frame ranges of contiguous, delivered signal:
        a window inside one span crosses no lost frames and no dropped samples"""
        ...

    def read(self, segment, start, length, channels=None) -> np.ndarray:
        """float32 ``(length, channels)`` in uV; ``channels`` are channel ids"""
        ...

    def spikes(self, segment) -> Events:
        """The sorted or ground-truth units' spikes, ids = unit ids"""
        ...

    def inputs(self, segment, start, length) -> np.ndarray:
        """The delivered stimulus, float32 ``(length, k)``, a column per
        stimulus channel; raises :class:`Missing` if none."""
        ...

    def ground_truth(self, name, segment=0) -> Any: ...

    def to_run(self, segment=0, start=0, length=None) -> Run: ...

    def environment(self, frame=None, **kwargs) -> dict:
        """The conditions the recording states (e.g. temperature, ...), per
        ``(quantity, item)`` at ``frame`` or over a window (``start=``, ``length=``), each with
        its value and its ``basis``; ``{}`` for unknown."""
        ...

    def channels(self) -> dict:
        """The described channels that are not electrodes (aux inputs, digital words, the
        reference, ...) by channel name, each with its ``kind``."""
        ...


_RSF_COMPONENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "spikes": (
        "world_manifest.json",
        "rsf/**",
        "**/rsf/**",
        "traces.zarr/zarr.json",
        "**/traces.zarr/zarr.json",
        "traces.zarr/channel_ids/**",
        "**/traces.zarr/channel_ids/**",
        "traces.zarr/properties/**",
        "**/traces.zarr/properties/**",
        "traces.zarr/traces_seg*/zarr.json",
        "**/traces.zarr/traces_seg*/zarr.json",
        "ground_truth/spikes.zarr/**",
        "**/ground_truth/spikes.zarr/**",
        "ground_truth/connections.zarr/**",
        "**/ground_truth/connections.zarr/**",
        "ground_truth/stimulus_coupling.zarr/**",
        "**/ground_truth/stimulus_coupling.zarr/**",
    ),
    "traces": (
        "world_manifest.json",
        "rsf/**",
        "**/rsf/**",
        "ground_truth/spikes.zarr/**",
        "**/ground_truth/spikes.zarr/**",
        "ground_truth/connections.zarr/**",
        "**/ground_truth/connections.zarr/**",
        "ground_truth/stimulus_coupling.zarr/**",
        "**/ground_truth/stimulus_coupling.zarr/**",
        "traces.zarr/**",
        "**/traces.zarr/**",
    ),
    "all": ("**",),
}


_RSF_BUCKET_EXCLUDES: dict[str, list[str]] = {
    "spikes": [
        "**/ground_truth/voltage.zarr/**",
        "**/ground_truth/currents.zarr/**",
        "**/traces.zarr/traces_seg*/c/**",
        "ipc/**",
    ],
    "traces": [
        "**/ground_truth/voltage.zarr/**",
        "**/ground_truth/currents.zarr/**",
        "ipc/**",
    ],
    "all": [],
}


def _hf_bucket_cache_root(
    bucket_id: str, cache_dir: str | os.PathLike | None = None
) -> str:
    if cache_dir is not None:
        base = os.fspath(cache_dir)
    else:
        from huggingface_hub.constants import HF_HUB_CACHE

        base = os.path.join(HF_HUB_CACHE, "buckets")
    return os.path.join(base, bucket_id.replace("/", "--"))


def _hf_rsf_snapshot(
    uri: str,
    *,
    components: str = "all",
    revision: str | None = None,
    cache_dir: str | os.PathLike | None = None,
    token: str | bool | None = None,
) -> str:
    """Download an ``hf://<owner>/<repo>/<subpath>`` or ``hf://buckets/<owner>/<bucket>/<subpath>`` RSF session selectively."""
    if components not in _RSF_COMPONENT_PATTERNS:
        raise ValueError(
            f"unknown components {components!r}; choose one of "
            f"{sorted(_RSF_COMPONENT_PATTERNS)}"
        )
    if uri.startswith("hf://buckets/"):
        body = uri[len("hf://buckets/") :].strip("/")
        parts = body.split("/", 2)
        if len(parts) < 2:
            raise ValueError(
                f"expected hf://buckets/<owner>/<bucket>[/<subpath>], got {uri!r}"
            )
        bucket_id = f"{parts[0]}/{parts[1]}"
        subpath = parts[2].strip("/") if len(parts) == 3 else ""
        root = _hf_bucket_cache_root(bucket_id, cache_dir=cache_dir)
        dest = os.path.join(root, subpath) if subpath else root
        os.makedirs(dest, exist_ok=True)
        from huggingface_hub import HfApi

        excludes = _RSF_BUCKET_EXCLUDES[components] or None
        HfApi().sync_bucket(
            source=uri.rstrip("/"),
            dest=dest,
            exclude=excludes,
            quiet=True,
            token=token,
        )
        return dest

    body = uri[len("hf://") :].strip("/")
    parts = body.split("/", 2)
    if len(parts) < 2:
        raise ValueError(f"expected hf://<owner>/<repo>[/<subpath>], got {uri!r}")
    repo_id = f"{parts[0]}/{parts[1]}"
    subpath = parts[2].strip("/") if len(parts) == 3 else ""
    patterns = [
        f"{subpath}/{p}" if subpath else p for p in _RSF_COMPONENT_PATTERNS[components]
    ]
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        cache_dir=None if cache_dir is None else os.fspath(cache_dir),
        token=token,
        allow_patterns=patterns,
    )
    return os.path.join(root, subpath) if subpath else root


def open(
    path_or_uri: str | os.PathLike, *, backend: str | None = None, **kw
) -> Recording:
    """Open a recording.

    ``backend`` is ``"rsf"`` or ``"arrow"``; by default it is read off the location where an
    ``hf://<owner>/<repo>/<config>`` uri is downloaded (only that config's files) and opened
    as Arrow (or as RSF when ``backend="rsf"`` or the URI ends with ``.rsf``, supporting
    ``components="spikes"|"traces"|"all"``), a directory with ``traces.zarr`` (or any
    location given with ``storage=``) is an rsf session, and a saved ``datasets`` directory
    is Arrow. Keyword arguments go to the backend (``split=`` for Arrow; ``revision=``,
    ``cache_dir=``, ``token=`` for a hub uri).
    """
    location = os.fspath(path_or_uri)

    if location.startswith("hf://"):
        hub = {k: kw.pop(k) for k in ("revision", "cache_dir", "token") if k in kw}
        if backend == "rsf" or (
            backend is None and location.rstrip("/").endswith(".rsf")
        ):
            from livn.data import rsf

            components = kw.pop("components", "all")
            local = _hf_rsf_snapshot(location, components=components, **hub)
            return rsf.RsfRecording(local, **kw)
        if backend not in (None, "arrow"):
            raise ValueError(
                f"{location} is a hub dataset; choose backend='arrow' or 'rsf'"
            )
        from livn.data import arrow

        return arrow.ArrowRecording(arrow.snapshot(location, **hub), **kw)

    if backend is None:
        if "storage" in kw or os.path.isdir(os.path.join(location, "traces.zarr")):
            backend = "rsf"
        else:
            from livn.data import arrow

            if arrow.is_dataset(location):
                backend = "arrow"
            else:
                raise ValueError(
                    f"{location} is neither an rsf session (traces.zarr) nor a saved "
                    "Arrow dataset; pass backend= to say which to try"
                )

    if backend == "rsf":
        from livn.data import rsf

        return rsf.RsfRecording(location, **kw)
    if backend == "arrow":
        from livn.data import arrow

        return arrow.ArrowRecording(location, **kw)
    raise ValueError(f"unknown backend {backend!r}; choose 'rsf' or 'arrow'")


def store(run: Run | None, path: str | os.PathLike, *, backend: str = "rsf", **kw):
    """Write ``run`` with a backend: ``rsf.store(run, path, env=..., ...)`` or
    ``arrow.store(run, path, env=..., ...)``; the keywords are the backend's."""
    if backend == "rsf":
        from livn.data import rsf

        return rsf.store(run, path, **kw)
    if backend == "arrow":
        from livn.data import arrow

        return arrow.store(run, path, **kw)
    raise ValueError(f"unknown backend {backend!r}; choose 'rsf' or 'arrow'")


from livn.data.transforms import (  # noqa: E402
    BinnedInputs,
    Bounds,
    bin_inputs,
    bin_spikes,
    group_sources,
    map_blocks,
    spatial_project,
)
