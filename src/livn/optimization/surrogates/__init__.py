"""Predictive surrogates, history encoders and statistical baselines."""

from typing import Any

from .bandit import LinUCB
from .coupled_glm import CoupledGLM, StimulusGLM
from .exp_filter import ExpFilterBank
from .latent_ode import ControlledLatentODE
from .null import EmpiricalNull
from .pets_ensemble import ProbabilisticEnsemble
from .s5 import S5, S5SSM
from .stndt import STNDT, CausalSTNDT, STNDTConfig

_REGISTRY: dict[str, Any] = {
    "null": EmpiricalNull,
    "empiricalnull": EmpiricalNull,
    "stimulus_glm": StimulusGLM,
    "stimulusglm": StimulusGLM,
    "coupled_glm": CoupledGLM,
    "coupledglm": CoupledGLM,
    "s5": S5,
    "pets_ensemble": ProbabilisticEnsemble,
    "probabilisticensemble": ProbabilisticEnsemble,
    "latent_ode": ControlledLatentODE,
    "controlledlatentode": ControlledLatentODE,
    "stndt": CausalSTNDT,
    "causalstndt": CausalSTNDT,
    "exp_filter": ExpFilterBank,
    "expfilterbank": ExpFilterBank,
    "linucb": LinUCB,
    "bandit": LinUCB,
}


def make(
    name: str,
    n_channels: int,
    n_actions: int = 0,
    *,
    context: int = 10,
    train_obs=None,
    observation_kind: str = "count",
    key=None,
    **kwargs,
):
    """Instantiate a surrogate, encoder, or bandit by canonical or class name."""
    cls = _REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown surrogate {name!r}; choose one of "
            f"{sorted({'null', 'stimulus_glm', 'coupled_glm', 's5', 'pets_ensemble', 'latent_ode', 'stndt', 'exp_filter', 'linucb'})}"
        )
    return cls.make(
        n_channels,
        n_actions,
        context=context,
        train_obs=train_obs,
        observation_kind=observation_kind,
        key=key,
        **kwargs,
    )


__all__ = [
    "S5",
    "S5SSM",
    "STNDT",
    "CausalSTNDT",
    "ControlledLatentODE",
    "CoupledGLM",
    "EmpiricalNull",
    "ExpFilterBank",
    "LinUCB",
    "ProbabilisticEnsemble",
    "STNDTConfig",
    "StimulusGLM",
    "make",
]
