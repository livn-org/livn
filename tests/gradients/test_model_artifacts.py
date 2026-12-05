import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from livn.optimization.checkpoint import load_model, save_model


def test_artifact_restores_numeric_scalars_arrays_and_typed_keys(tmp_path):
    model = {
        "weights": jnp.arange(3.0),
        "gain": 2.5,
        "key": jax.random.key(42),
        "scalar": np.array(3, dtype=np.int16),
    }
    path = tmp_path / "model.npz"
    save_model(
        path, model, {"source": "test"}, architecture={"name": "fixture", "version": 1}
    )
    template = {**model, "gain": 0.0, "weights": jnp.zeros(3), "key": jax.random.key(0)}
    restored, metadata = load_model(
        path, like=template, architecture={"name": "fixture", "version": 1}
    )
    assert metadata == {"source": "test"}
    assert restored["gain"] == 2.5
    assert isinstance(restored["scalar"], np.ndarray)
    np.testing.assert_array_equal(restored["weights"], model["weights"])
    np.testing.assert_array_equal(
        jax.random.key_data(restored["key"]), jax.random.key_data(model["key"])
    )
    with pytest.raises(ValueError, match="architecture"):
        load_model(path, like=template, architecture={"name": "fixture", "version": 2})
    with pytest.raises(ValueError, match="structure"):
        load_model(path, like={**template, "weights": jnp.zeros(4)})
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    manifest = json.loads(arrays["manifest"].tobytes())
    name = manifest["leaves"][0]["name"]
    arrays[name] = arrays[name] + 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        load_model(path, like=template, architecture={"name": "fixture", "version": 1})


def test_artifact_loads_in_a_fresh_process_without_importing_saved_code(tmp_path):
    path = tmp_path / "weights.npz"
    save_model(path, {"w": jnp.array([2.0, 3.0])}, architecture="linear/1")
    code = """
import sys
import jax.numpy as jnp
from livn.optimization.checkpoint import load_model
model, _ = load_model(sys.argv[1], like={'w': jnp.zeros(2)}, architecture='linear/1')
assert float(model['w'].sum()) == 5.0
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    assert result.returncode == 0, result.stderr


def test_captured_callable_requires_explicit_contract(tmp_path):
    scale = 2.0
    model = {"activation": lambda x: x * scale, "w": jnp.ones(2)}
    path = tmp_path / "closure.npz"
    with pytest.raises(ValueError, match="architecture"):
        save_model(path, model)
    save_model(path, model, architecture={"activation": "scale/1", "scale": scale})
    loaded, _ = load_model(
        path, like=model, architecture={"activation": "scale/1", "scale": scale}
    )
    assert loaded["activation"] is model["activation"]


def test_registered_pytree_preserves_static_auxiliary_contract(tmp_path):
    @jax.tree_util.register_pytree_node_class
    class Model:
        def __init__(self, weight, mode):
            self.weight, self.mode = weight, mode

        def tree_flatten(self):
            return (self.weight,), self.mode

        @classmethod
        def tree_unflatten(cls, auxiliary, children):
            return cls(children[0], auxiliary)

    path = tmp_path / "custom.npz"
    save_model(path, Model(jnp.array(2.0), "linear"))
    loaded, _ = load_model(path, like=Model(jnp.array(0.0), "linear"))
    assert loaded.weight == 2.0
    with pytest.raises(ValueError, match="structure"):
        load_model(path, like=Model(jnp.array(0.0), "other"))
