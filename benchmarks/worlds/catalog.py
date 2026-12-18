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
        family = str(m.get("family", wid.split("_")[0])).replace("_regimes", "")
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


def _normalize_role(role: str) -> str:
    return {
        "unseen_spot": "ood_site",
        "double_duration": "ood_dose",
    }.get(role, role)


class World:
    def __init__(
        self,
        entry: WorldEntry,
        world_dir: Path,
        *,
        release_root: Path | None = None,
        source: str | Path | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        release_version: str | None = None,
    ) -> None:
        self.entry = entry
        self.id = entry.id
        self.dir = Path(world_dir)
        self._release_root = release_root
        self._source = source
        self._revision = revision
        self._cache_dir = cache_dir
        self._release_version = release_version
        mp = self.dir / "world_manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing world_manifest.json in {self.dir}")
        self.manifest: dict[str, Any] = json.loads(mp.read_text())

    def _fetch_release_file(self, relpath: str) -> Path | None:
        is_remote = self._source is not None and not _is_local(self._source)
        if not is_remote and self._release_root is not None:
            local = self._release_root / relpath
            if local.is_file():
                return local
        if not is_remote or self._source is None:
            return None
        s = str(self._source).strip("/")
        if s.startswith("hf://buckets/"):
            body = s[len("hf://buckets/") :]
            parts = body.split("/", 2)
            if len(parts) < 2:
                return None
            bucket_id = f"{parts[0]}/{parts[1]}"
            prefix = parts[2].strip("/") if len(parts) == 3 else ""
            remote = f"{prefix}/{relpath}" if prefix else relpath
            root = Path(
                livn.data._hf_bucket_cache_root(bucket_id, cache_dir=self._cache_dir)
            )
            ver_dir = (
                root / f"v{self._release_version}"
                if self._release_version
                else root / "unversioned"
            )
            dest = ver_dir / remote
            if dest.is_file():
                return dest
            dest.parent.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import HfApi

            HfApi().download_bucket_files(
                bucket_id,
                [(remote, dest)],
                raise_on_missing_files=False,
            )
            return dest if dest.is_file() else None
        from huggingface_hub import hf_hub_download

        try:
            return Path(
                hf_hub_download(
                    repo_id=_hf_repo_id(self._source),
                    filename=relpath,
                    repo_type="dataset",
                    revision=self._revision,
                    cache_dir=None if self._cache_dir is None else str(self._cache_dir),
                )
            )
        except Exception:
            return None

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
        if self.entry.family == "CA1" or self.entry.actuation == "somatic_current":
            raise NotImplementedError("Use `benchmarks.interface.worlds ~ca1`")
        rec = self.logged()
        fam = self.entry.family.replace("_regimes", "")
        if "model" not in kwargs and fam in ("E", "EI", "E3I"):
            from livn.models.rcsd import ReducedCalciumSomaDendrite
            from livn.system import predefined_document

            base_doc = json.loads(Path(predefined_document(fam)).read_text())
            model_ref = base_doc.get("model")
            model_kwargs: dict[str, Any] = (
                dict(model_ref.get("kwargs") or {})
                if isinstance(model_ref, dict)
                else {}
            )
            if self.entry.actuation == "optical":
                opsin = self.entry.opsin or "ChR2H134R"
                model_kwargs.update({"input_mode": "irradiance", "opsin": opsin})
                if opsin == "RhO3c":
                    model_kwargs["opsin_params"] = {"g0_pS": 2500.0}
            else:
                model_kwargs.pop("input_mode", None)
            kwargs["model"] = ReducedCalciumSomaDendrite(**model_kwargs)
        if "params" not in kwargs:
            cand_path = (
                Path(__file__).resolve().parents[1] / "interface" / "ei_candidates.json"
            )
            if cand_path.is_file() and fam in ("E", "EI", "E3I"):
                cands = json.loads(cand_path.read_text())
                match = next(
                    (
                        c
                        for c in cands.get(fam, {}).get("solutions", ())
                        if int(c.get("loc", -1)) == int(self.entry.loc)
                    ),
                    None,
                )
                if match is not None and isinstance(match.get("params"), dict):
                    kwargs["params"] = dict(match["params"])
                    kwargs.setdefault("strict", False)
        custom_io = "io" in kwargs
        env = livn.make(rec, **kwargs)
        if not custom_io and hasattr(rec, "stimulus_channels"):
            stim_ch = rec.stimulus_channels()
            if stim_ch:
                from livn.io import (
                    MEA,
                    ComposedIO,
                    GaussianProfile,
                    Medium,
                    PatternedLight,
                )

                first_kind = stim_ch[0].get("kind")
                if first_kind == "light":
                    spots = [
                        [
                            i,
                            float(c["shape"]["x"]),
                            float(c["shape"]["y"]),
                            float(c["shape"].get("radius", 150.0)),
                        ]
                        for i, c in enumerate(stim_ch)
                    ]
                    irradiance = float(
                        stim_ch[0].get("full_scale", {}).get("value", 15.0)
                    )
                    light = PatternedLight(
                        spots,
                        irradiance=irradiance,
                        medium=Medium(optical=GaussianProfile(width=200.0)),
                    )
                    env.io = ComposedIO(inputs=light, outputs=env.system.default_io())
                elif (
                    first_kind in ("electrode", "electrical")
                    and self.entry.actuation == "electrical"
                ):
                    coords = [
                        [
                            i,
                            float(c["shape"]["x"]),
                            float(c["shape"]["y"]),
                            5.0,
                        ]
                        for i, c in enumerate(stim_ch)
                    ]
                    stim_mea = MEA(coords, input_radius=400.0)
                    env.io = ComposedIO(
                        inputs=stim_mea, outputs=env.system.default_io()
                    )
        return env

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
                "role": _normalize_role(str(b.get("role", b["name"]))),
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
        norm_role = _normalize_role(role)
        sub = df[(df["snapshot_t"] - target_t).abs() <= 1e-3]
        sub = sub[(sub["role"] == norm_role) | (sub["name"] == role)]
        if sub.empty:
            raise KeyError(
                f"No branch {role!r} at t={target_t}; "
                f"available roles: {sorted(df['role'].unique())}"
            )
        return [livn.data.open(p) for p in sub["path"].tolist()]

    def study_report(self, *, degradation: str = "none") -> dict[str, Any]:
        rel_candidates: list[str] = []
        if degradation in self.entry.studies:
            rel_candidates.append(self.entry.studies[degradation])
        rel_candidates.append(f"studies/{self.id}_{degradation}.json")
        for rel in rel_candidates:
            p = self._fetch_release_file(rel)
            if p is not None and p.is_file():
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
        n_channels: int | None = None,
        context: int = 10,
    ) -> Any:
        rel = self.entry.checkpoints.get(degradation, {}).get(model_name)
        rel_candidates = [
            *([] if rel is None else [rel]),
            f"checkpoints/{self.id}_{degradation}/{model_name}.eqx",
            f"checkpoints/{self.id}_{degradation}/{model_name}",
        ]
        is_remote = self._source is not None and not _is_local(self._source)
        ckpt_path: Path | None = None
        for r in rel_candidates:
            if not is_remote and self._release_root is not None:
                cand = self._release_root / r
                if cand.exists():
                    ckpt_path = cand
                    break
            fetched = self._fetch_release_file(r)
            if fetched is not None and fetched.exists():
                ckpt_path = fetched
                break
        if ckpt_path is None:
            raise FileNotFoundError(
                f"No checkpoint found for {self.id!r}/{model_name!r} "
                f"(degradation={degradation!r})"
            )
        if ckpt_path.is_file() and ckpt_path.suffix == ".eqx":
            import equinox as eqx
            import jax
            import numpy as np

            from livn.optimization import surrogates

            if template is None:
                n_obs = (
                    n_channels
                    if n_channels is not None
                    else (8 if degradation == "channel_drop_50" else 16)
                )
                template = surrogates.make(
                    model_name,
                    n_obs,
                    3,
                    context=context,
                    train_obs=np.ones((context + 1, n_obs), dtype=np.float32),
                    key=jax.random.key(0),
                )
            return eqx.tree_deserialise_leaves(ckpt_path, template)
        from livn.optimization.checkpoint import load_model

        return load_model(ckpt_path, like=template)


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
        return World(
            entry,
            world_dir,
            release_root=release_root,
            source=self._source,
            revision=self._revision,
            cache_dir=self._cache_dir,
            release_version=self.release_version,
        )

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
