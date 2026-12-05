import hashlib
import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

SCHEMA = "livn.model/1"


def _array(value):
    if isinstance(value, jax.Array) and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        return np.asarray(jax.random.key_data(value))
    return np.asarray(value)


def _contract(model, architecture):
    if architecture is None and any(
        callable(leaf) and getattr(leaf, "__closure__", None)
        for leaf in jax.tree_util.tree_leaves(model)
    ):
        raise ValueError("captured callables require an explicit architecture contract")
    return json.loads(json.dumps(architecture, allow_nan=False))


def _structure(value, *, include_values=False):
    if value is None:
        return None
    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        description = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if include_values:
            description["sha256"] = hashlib.sha256(_array(value).tobytes()).hexdigest()
        return {"array": description}
    if callable(getattr(value, "model_dump", None)):
        return {
            "config_class": f"{type(value).__module__}.{type(value).__qualname__}",
            "config": value.model_dump(mode="json"),
        }
    if is_dataclass(value):
        return {
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                field.name: _structure(
                    getattr(value, field.name),
                    include_values=include_values
                    or field.metadata.get("static", False),
                )
                for field in fields(value)
            },
        }
    if isinstance(value, dict):
        return {
            "dict": {
                str(k): _structure(v, include_values=include_values)
                for k, v in value.items()
            }
        }
    if isinstance(value, (tuple, list)):
        return {
            type(value).__name__: [
                _structure(v, include_values=include_values) for v in value
            ]
        }
    children, tree = jax.tree_util.tree_flatten(
        value, is_leaf=lambda node: node is not value
    )
    node = tree.node_data()
    if node is not None:
        cls, auxiliary = node
        return {
            "pytree": f"{cls.__module__}.{cls.__qualname__}",
            "auxiliary": _structure(auxiliary, include_values=True),
            "children": [
                _structure(child, include_values=include_values) for child in children
            ],
        }
    if callable(value):
        module = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", getattr(value, "__name__", None))
        if module is None or name is None:
            raise TypeError(
                "checkpoint callable must have a stable module-qualified name"
            )
        # configuration, not code, defines artifact compatibility
        return {"callable": f"{module}.{name}"}
    if isinstance(value, (bool, int, float, complex)) and not include_values:
        return {"scalar": type(value).__name__, "dtype": _array(value).dtype.str}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(
        f"unsupported checkpoint architecture value: {type(value).__name__}"
    )


def save_model(path, model, metadata=None, *, architecture=None):
    """Atomically export a model as numeric leaves and JSON."""
    path = Path(path)
    architecture = _contract(model, architecture)
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves, _ = jax.tree_util.tree_flatten(model)
    arrays, specs = {}, []
    for i, leaf in enumerate(leaves):
        if (
            callable(leaf)
            or isinstance(leaf, str)
            or callable(getattr(leaf, "model_dump", None))
        ):
            continue  # trusted static values are supplied by the template.
        value = _array(leaf)
        if value.dtype.kind not in "biufc":
            raise TypeError(f"checkpoint leaf {i} is not a numeric array/scalar")
        name = f"leaf_{i:06d}"
        arrays[name] = value
        specs.append(
            {
                "name": name,
                "index": i,
                "shape": list(value.shape),
                "dtype": value.dtype.str,
                "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            }
        )
    manifest = {
        "schema": SCHEMA,
        "structure": _structure(model),
        "architecture": architecture,
        "leaves": specs,
        "metadata": metadata or {},
    }
    arrays["manifest"] = np.frombuffer(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8
    )
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def load_model(path, *, like, architecture=None):
    """Load arrays after shape/dtype/structure validation against ``like``."""
    original, structure = jax.tree_util.tree_flatten(like)
    architecture = _contract(like, architecture)
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest"].tobytes().decode())
        if manifest.get("schema") != SCHEMA or manifest.get("structure") != _structure(
            like
        ):
            raise ValueError(
                "checkpoint schema or model structure does not match template"
            )
        if manifest.get("architecture") != architecture:
            raise ValueError("checkpoint architecture does not match template contract")
        specs = manifest["leaves"]
        expected_indices = [
            i
            for i, leaf in enumerate(original)
            if not callable(leaf)
            and not isinstance(leaf, str)
            and not callable(getattr(leaf, "model_dump", None))
        ]
        if [spec["index"] for spec in specs] != expected_indices:
            raise ValueError("checkpoint leaf count does not match template")
        loaded = list(original)
        for spec in specs:
            old = original[spec["index"]]
            value = archive[spec["name"]]
            expected = _array(old)
            if (
                list(value.shape) != spec["shape"]
                or value.dtype.str != spec["dtype"]
                or value.shape != expected.shape
                or value.dtype != expected.dtype
            ):
                raise ValueError("checkpoint leaf shape/dtype does not match template")
            if hashlib.sha256(value.tobytes()).hexdigest() != spec["sha256"]:
                raise ValueError("checkpoint leaf checksum mismatch")
            if isinstance(old, jax.Array) and jax.dtypes.issubdtype(
                old.dtype, jax.dtypes.prng_key
            ):
                loaded[spec["index"]] = jax.random.wrap_key_data(
                    jnp.asarray(value), impl=jax.random.key_impl(old)
                )
                continue
            loaded[spec["index"]] = (
                jnp.asarray(value)
                if isinstance(old, jax.Array)
                else value.copy()
                if isinstance(old, np.ndarray)
                else old.dtype.type(value.item())
                if isinstance(old, np.generic)
                else value.item()
                if value.ndim == 0
                else value.copy()
            )
    return jax.tree_util.tree_unflatten(structure, loaded), manifest["metadata"]
