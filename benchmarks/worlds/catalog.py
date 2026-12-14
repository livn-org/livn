from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

import livn
import livn.data


class WorldEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    family: str
    regime: str
    loc: int
    actuation: str = "optical"
    opsin: str | None = None
    stable: bool = True
    n_cells: int | None = None
    duration: float | None = None
    snapshot_times: tuple[float, ...] = ()
    has_voltage: bool = False
    has_currents: bool = False
    sha256: str | None = None
    path: str | None = None
    studies: dict[str, str] = Field(default_factory=dict)
    checkpoints: dict[str, dict[str, str]] = Field(default_factory=dict)

    @property
    def relpath(self) -> str:
        return self.path or f"worlds/{self.id}"

    @classmethod
    def from_directory(cls, world_dir: str | Path) -> WorldEntry:
        wdir = Path(world_dir)
        m = json.loads((wdir / "world_manifest.json").read_text())
        wid = wdir.name
        family = str(m.get("family", wid.split("_")[0]))
        parts = wid.split("_")
        regime = (
            "theta" if family == "CA1" else (parts[1] if len(parts) > 1 else "unknown")
        )
        snaps = tuple(
            float(t) for t in m.get("snapshot_times", [m.get("snapshot_t", 6000.0)])
        )
        return cls(
            id=wid,
            family=family,
            regime=regime,
            loc=int(m.get("loc", -1)),
            actuation=str(m.get("actuation", "optical")),
            opsin=m.get("opsin"),
            stable=bool(m.get("stability", {}).get("stable", True)),
            n_cells=m.get("n_cells"),
            duration=m.get("logged", {}).get("duration"),
            snapshot_times=snaps,
            has_voltage=(
                wdir / "logged.rsf" / "ground_truth" / "voltage.zarr"
            ).exists(),
            has_currents=(
                wdir / "logged.rsf" / "ground_truth" / "currents.zarr"
            ).exists(),
            path=f"worlds/{wid}",
        )


class ReleaseManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    release_version: str | None = None
    worlds: list[WorldEntry] = Field(default_factory=list)

    @classmethod
    def from_directory(cls, root: str | Path) -> ReleaseManifest:
        base = Path(root)
        mf = base / "release_manifest.json"
        if mf.is_file():
            return cls.model_validate_json(mf.read_text())
        worlds_dir = base / "worlds"
        entries = (
            [
                WorldEntry.from_directory(mp.parent)
                for mp in sorted(worlds_dir.glob("*/world_manifest.json"))
            ]
            if worlds_dir.is_dir()
            else []
        )
        return cls(worlds=entries)

    @classmethod
    def load(
        cls,
        source: str | Path,
        *,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> ReleaseManifest:
        if _is_local(source):
            return cls.from_directory(source)

        s = str(source).strip("/")
        if s.startswith("hf://buckets/"):
            body = s[len("hf://buckets/") :]
            parts = body.split("/", 2)
            if len(parts) < 2:
                raise ValueError(
                    f"expected hf://buckets/<owner>/<bucket>[/<prefix>], got {source!r}"
                )
            bucket_id = f"{parts[0]}/{parts[1]}"
            prefix = parts[2].strip("/") if len(parts) == 3 else ""
            remote = (
                f"{prefix}/release_manifest.json" if prefix else "release_manifest.json"
            )
            root = Path(livn.data._hf_bucket_cache_root(bucket_id, cache_dir=cache_dir))
            local = root / remote
            local.parent.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import HfApi

            HfApi().download_bucket_files(
                bucket_id,
                [(remote, local)],
                raise_on_missing_files=True,
            )
            return cls.model_validate_json(local.read_text())

        from huggingface_hub import hf_hub_download

        local = Path(
            hf_hub_download(
                repo_id=_hf_repo_id(source),
                filename="release_manifest.json",
                repo_type="dataset",
                revision=revision,
                cache_dir=None if cache_dir is None else str(cache_dir),
            )
        )
        return cls.model_validate_json(local.read_text())


def _is_local(source: str | Path) -> bool:
    s = str(source)
    return not s.startswith("hf://") and Path(source).exists()


def _hf_repo_id(source: str | Path) -> str:
    s = str(source).strip("/")
    return s[len("hf://") :] if s.startswith("hf://") else s


class World:
    def __init__(
        self,
        entry: WorldEntry,
        world_dir: Path,
        *,
        release_root: Path | None = None,
    ) -> None:
        self.entry = entry
        self.id = entry.id
        self.dir = Path(world_dir)
        self._release_root = release_root
        mp = self.dir / "world_manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing world_manifest.json in {self.dir}")
        self.manifest: dict[str, Any] = json.loads(mp.read_text())

    @classmethod
    def from_directory(
        cls,
        world_dir: str | Path,
        *,
        release_root: Path | None = None,
    ) -> World:
        wdir = Path(world_dir)
        return cls(WorldEntry.from_directory(wdir), wdir, release_root=release_root)

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        from benchmarks.worlds.eval import evaluate_world

        return evaluate_world(self, **kwargs)

    def logged(self) -> Any:
        rel = self.manifest.get("logged", {}).get("path", "logged.rsf")
        return livn.data.open(str(self.dir / rel))

    @property
    def ipc_dir(self) -> Path | None:
        candidate = self.dir / "ipc"
        if (candidate / "ipc_manifest.json").is_file():
            return candidate
        return None

    def ipc(self) -> dict[str, Any]:
        if self.ipc_dir is None:
            raise FileNotFoundError(
                f"World {self.id!r} has no companion IPC session ({self.dir / 'ipc'})"
            )
        return json.loads((self.ipc_dir / "ipc_manifest.json").read_text())

    def env(self, **kwargs) -> Any:
        return livn.make(self.logged(), **kwargs)

    def gym_env(self, encoding: Any, decoding: Any, **env_kwargs) -> Any:
        from livn.env.gymnasium import GymnasiumEnv

        return GymnasiumEnv(
            env=self.env(**env_kwargs),
            encoding=encoding,
            decoding=decoding,
        )

    def branches(self, *, t: float | None = None) -> pd.DataFrame:
        warmup = float(self.manifest.get("logged", {}).get("warmup", 1000.0))
        dur = float(self.manifest.get("logged", {}).get("duration", 6000.0))
        default_t = float(self.manifest.get("snapshot_t", warmup + dur))
        rows = [
            {
                "snapshot_t": float(b.get("snapshot_t", default_t)),
                "role": str(b.get("role", b["name"])),
                "name": str(b["name"]),
                "noise_stream": int(b.get("noise_stream", 0)),
                "path": str(self.dir / b["path"]),
            }
            for b in self.manifest.get("branches", ())
        ]
        df = pd.DataFrame(rows)
        if t is not None and not df.empty:
            df = df[(df["snapshot_t"] - float(t)).abs() <= 1e-3]
        return df

    def branch(self, role: str, *, t: float | None = None) -> list[Any]:
        df = self.branches()
        if df.empty:
            raise ValueError(f"World {self.id!r} has no counterfactual branches")
        target_t = float(df["snapshot_t"].max()) if t is None else float(t)
        sub = df[(df["snapshot_t"] - target_t).abs() <= 1e-3]
        sub = sub[(sub["role"] == role) | (sub["name"] == role)]
        if sub.empty:
            raise KeyError(
                f"No branch {role!r} at t={target_t}; "
                f"available roles: {sorted(df['role'].unique())}"
            )
        return [livn.data.open(p) for p in sub["path"].tolist()]

    def study_report(self, *, degradation: str = "none") -> dict[str, Any]:
        candidates: list[Path] = []
        if self._release_root is not None:
            if degradation in self.entry.studies:
                candidates.append(self._release_root / self.entry.studies[degradation])
            candidates.append(
                self._release_root / "studies" / f"{self.id}_{degradation}.json"
            )
        for p in candidates:
            if p.is_file():
                return json.loads(p.read_text())
        raise FileNotFoundError(
            f"No frozen study report for {self.id!r} (degradation={degradation!r})"
        )

    def load_baseline(
        self,
        model_name: str,
        *,
        degradation: str = "none",
        template: Any = None,
    ) -> Any:
        from livn.optimization.checkpoint import load_model

        if self._release_root is None:
            raise FileNotFoundError("No release root configured for checkpoints")
        rel = self.entry.checkpoints.get(degradation, {}).get(model_name)
        ckpt_dir = (
            self._release_root / rel
            if rel is not None
            else self._release_root
            / "checkpoints"
            / f"{self.id}_{degradation}"
            / model_name
        )
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"No checkpoint found at {ckpt_dir}")
        return load_model(ckpt_dir, like=template)


class Catalog:
    def __init__(
        self,
        df: pd.DataFrame,
        entries: dict[str, WorldEntry],
        *,
        source: str | Path,
        components: str = "spikes",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        release_version: str | None = None,
    ) -> None:
        self._df = df
        self._entries = entries
        self._source = source
        self._components = components
        self._revision = revision
        self._cache_dir = cache_dir
        self.release_version = release_version

    def _spawn(self, df: pd.DataFrame, *, components: str | None = None) -> Catalog:
        return Catalog(
            df,
            self._entries,
            source=self._source,
            components=self._components if components is None else components,
            revision=self._revision,
            cache_dir=self._cache_dir,
            release_version=self.release_version,
        )

    def __len__(self) -> int:
        return len(self._df)

    @property
    def ids(self) -> list[str]:
        return list(self._df.index)

    def to_frame(self) -> pd.DataFrame:
        df = self._df.copy()
        df.attrs["release_version"] = self.release_version
        return df

    def query(self, expr: str, **kwargs) -> Catalog:
        return self._spawn(self._df.query(expr, **kwargs))

    def worlds(self, components: str = "spikes") -> Catalog:
        return self._spawn(self._df, components=components)

    def _materialize(self, world_id: str) -> World:
        entry = self._entries[world_id]
        if _is_local(self._source):
            root = Path(self._source)
            return World(entry, root / entry.relpath, release_root=root)

        prefix = entry.relpath.rstrip("/")
        world_dir = Path(
            livn.data._hf_rsf_snapshot(
                f"hf://{_hf_repo_id(self._source)}/{prefix}",
                components=self._components,
                revision=self._revision,
                cache_dir=self._cache_dir,
            )
        )
        rel_parts = len(Path(prefix).parts)
        release_root = world_dir.parents[rel_parts - 1] if rel_parts > 0 else world_dir
        return World(entry, world_dir, release_root=release_root)

    def first(self) -> World:
        if self._df.empty:
            raise LookupError("Catalog selection is empty")
        return self._materialize(str(self._df.index[0]))

    def __getitem__(self, key: int | str) -> World:
        if isinstance(key, int):
            return self._materialize(str(self._df.index[key]))
        return self._materialize(key)

    def __iter__(self) -> Iterator[World]:
        for wid in self._df.index:
            yield self._materialize(str(wid))


def catalog(
    source: str | Path = "hf://buckets/livn-org/worlds",
    *,
    components: str = "spikes",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Catalog:
    manifest = ReleaseManifest.load(source, revision=revision, cache_dir=cache_dir)
    entries = {w.id: w for w in manifest.worlds}
    rows = [w.model_dump(exclude={"studies", "checkpoints"}) for w in manifest.worlds]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("id")
    return Catalog(
        df,
        entries,
        source=source,
        components=components,
        revision=revision,
        cache_dir=cache_dir,
        release_version=manifest.release_version,
    )


__all__ = [
    "Catalog",
    "ReleaseManifest",
    "World",
    "WorldEntry",
    "catalog",
]
