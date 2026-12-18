import pytest

from livn.types import Capability
from testing import backend_supports, supports


class _NoDeclaration:
    pass


class _Declares:
    capabilities = frozenset({Capability.SIMULATION})


def test_a_backend_that_declares_nothing_supports_nothing():
    assert not supports(_NoDeclaration, "simulation")
    assert not supports(_NoDeclaration(), "mpi")


def test_asking_for_several_means_all_of_them():
    assert supports(_Declares, "simulation")
    assert not supports(_Declares, "simulation", "mpi")


def test_a_name_no_capability_has_is_refused_rather_than_skipped():
    with pytest.raises(ValueError, match="not a valid Capability"):
        supports(_Declares, "sumilation")


@pytest.mark.extended
def test_every_capability_is_a_difference_between_backends():
    declared = {}
    for name in ("default", "neuron", "brian2", "diffrax", "native"):
        module = pytest.importorskip(
            f"livn.backend.{name}",
            reason=f"{name} is not installed",
            exc_type=ImportError,
        )
        declared[name] = module.Env.capabilities

    universal = set(Capability).intersection(*declared.values())
    assert not universal, (
        "every backend declares "
        f"{sorted(c.value for c in universal)}, so asking about it can only "
        "return True. Drop it from Capability and gate those tests on "
        "something that still distinguishes."
    )


def test_the_selected_backend_answers_for_itself():
    from livn.env import Env

    for capability in Capability:
        assert backend_supports(capability.value) == (capability in Env.capabilities)


def test_capability_spec_target_filtering_and_validation():
    assert Capability.spec("simulation", Capability.NOISE) == frozenset(
        {Capability.SIMULATION, Capability.NOISE}
    )
    mode = {"current": "cpu"}

    class _Backend:
        capabilities = Capability.spec(
            "simulation",
            "threads:cpu",
            "snapshot:cpu|hybrid",
            target=lambda: mode["current"],
        )

    assert supports(_Backend, "simulation", "threads", "snapshot")
    assert supports(_Backend(), "simulation", "threads", "snapshot")
    mode["current"] = "hybrid"
    assert supports(_Backend, "simulation", "snapshot")
    assert not supports(_Backend, "threads")
    mode["current"] = "gpu"
    assert supports(_Backend, "simulation")
    assert not supports(_Backend, "snapshot")

    with pytest.raises(ValueError, match="not a valid Capability"):
        Capability.spec("snapshott:cpu", target=lambda: "cpu")
    with pytest.raises(ValueError, match="target"):
        Capability.spec("snapshot:cpu")


def test_native_openacc_mode_omits_snapshot_and_threads(monkeypatch):
    native_env = pytest.importorskip("livn.backend.native.env")

    monkeypatch.delenv("LIVN_NATIVE_GPU", raising=False)
    assert supports(native_env.Env, Capability.SNAPSHOT, Capability.THREADS)

    monkeypatch.setenv("LIVN_NATIVE_GPU", "managed")
    assert not supports(native_env.Env, Capability.SNAPSHOT)
    assert not supports(native_env.Env, Capability.THREADS)
    assert supports(native_env.Env, Capability.SIMULATION)


def test_neuron_coreneuron_mode_omits_snapshot_and_per_gid_voltage(monkeypatch):
    neuron_backend = pytest.importorskip("livn.backend.neuron")

    monkeypatch.delenv("LIVN_CORENEURON", raising=False)
    assert supports(neuron_backend.Env, Capability.SNAPSHOT, Capability.PER_GID_VOLTAGE)

    monkeypatch.setenv("LIVN_CORENEURON", "1")
    assert not supports(neuron_backend.Env, Capability.SNAPSHOT)
    assert not supports(neuron_backend.Env, Capability.PER_GID_VOLTAGE)
    assert supports(neuron_backend.Env, Capability.SIMULATION)
