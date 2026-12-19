from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from livn.optimization.data import split_inputs
from livn.optimization.distributions import Moments as Distribution
from livn.optimization.distributions import (
    normal_log_prob,
    normal_sample,
    poisson_log_prob,
    poisson_sample,
)


class History(NamedTuple):
    observations: Any  # [T, C], or [B, T, C] in ForecastBatch
    actions: Any  # [T, A], or [B, T, A] in ForecastBatch


class ForecastBatch(NamedTuple):
    history: History
    actions: Any  # [B, H, A]
    observations: Any  # [B, H, C]

    @classmethod
    def from_arrays(
        cls, observations, actions, *, context: int, horizon: int, stride: int = 1
    ) -> "ForecastBatch":
        observations = np.asarray(observations)
        actions = np.asarray(actions)
        if observations.ndim != 2 or actions.ndim != 2:
            raise ValueError(
                "observations and actions must have shape [time, features]"
            )
        if len(observations) != len(actions):
            raise ValueError("observations and actions must have identical time axes")
        if min(context, horizon, stride) < 1:
            raise ValueError("context, horizon and stride must be positive")
        if not np.isfinite(observations).all() or not np.isfinite(actions).all():
            raise ValueError(
                "non-finite observations/actions require explicit preprocessing"
            )
        origins = range(context, len(observations) - horizon + 1, stride)
        if len(origins) == 0:
            raise ValueError("recording is shorter than context + horizon")
        return cls(
            History(
                np.stack([observations[t - context : t] for t in origins]),
                np.stack([actions[t - context : t] for t in origins]),
            ),
            np.stack([actions[t : t + horizon] for t in origins]),
            np.stack([observations[t : t + horizon] for t in origins]),
        )

    @classmethod
    def from_window(cls, window, *, gap: float = 0.0) -> "ForecastBatch":
        if gap != 0:
            raise ValueError("the causal adapter requires gap=0")
        if window.context is None or window.prediction is None or window.inputs is None:
            raise ValueError(
                "Window must contain continuous context, prediction and inputs"
            )
        mask = getattr(window, "channel_mask", None)
        if mask is not None and not np.asarray(mask, dtype=bool).all():
            raise ValueError(
                "missing/bad channels require an explicit masked-model adapter"
            )
        context, prediction, inputs = (
            np.asarray(value)
            for value in (window.context, window.prediction, window.inputs)
        )
        if context.ndim == 2:
            context, prediction, inputs = (
                context[None],
                prediction[None],
                inputs[None],
            )
        if context.ndim != 3 or prediction.ndim != 3 or inputs.ndim != 3:
            raise ValueError("Window arrays must have [batch,time,features] shape")
        if (
            context.shape[0] != prediction.shape[0]
            or context.shape[0] != inputs.shape[0]
        ):
            raise ValueError("Window batch axes differ")
        if (
            context.shape[-1] != prediction.shape[-1]
            or min(context.shape[1], prediction.shape[1]) < 1
        ):
            raise ValueError(
                "Window needs matching channels and nonempty history/future"
            )
        boundary = context.shape[1]
        if inputs.shape[1] != boundary + prediction.shape[1]:
            raise ValueError("Window input timeline is inconsistent with gap=0")
        if not all(np.isfinite(value).all() for value in (context, prediction, inputs)):
            raise ValueError("Window contains non-finite observations or actions")
        past, future = split_inputs(inputs, boundary)
        return cls(History(context, past), future, prediction)


def sample(distribution, kind, n_samples, *, key):
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if kind == "count":
        return poisson_sample(distribution.mean, key=key, sample_shape=(n_samples,))
    if kind == "continuous":
        return normal_sample(*distribution, key=key, sample_shape=(n_samples,))
    raise ValueError(f"unknown observation kind: {kind!r}")


def log_prob(distribution, observations, kind):
    if kind == "count":
        return jnp.sum(poisson_log_prob(distribution.mean, observations))
    if kind == "continuous":
        return jnp.sum(
            normal_log_prob(distribution.mean, distribution.variance, observations)
        )
    raise ValueError(f"unknown observation kind: {kind!r}")


def sample_model(model, history, actions, n_samples, *, key):
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if hasattr(model, "sample"):
        return model.sample(history, actions, n_samples, key=key)
    if not getattr(model, "conditional_independent", False):
        raise TypeError("model must supply sample or declare conditional_independent")
    return sample(
        model.predict(history, actions), model.observation_kind, n_samples, key=key
    )


def score_model(model, history, actions, observations):
    if hasattr(model, "score"):
        return model.score(history, actions, observations)
    if not getattr(model, "conditional_independent", False):
        raise TypeError("exact score unavailable for this model")
    return log_prob(
        model.predict(history, actions), observations, model.observation_kind
    )


def validation_nll_array(model, val_batch):
    horizon = int(val_batch.actions.shape[1])
    n_channels = int(val_batch.observations.shape[-1])
    scores = jax.vmap(lambda h, a, y, m=model: score_model(m, h, a, y))(
        val_batch.history, val_batch.actions, val_batch.observations
    )
    return -jnp.mean(scores) / (horizon * n_channels)


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_effective_fit_config(
    model: Any,
    *,
    learning_rate: float = 1e-2,
    **kwargs: Any,
) -> dict[str, Any]:
    resolved_kwargs = dict(kwargs)
    eff_lr = float(learning_rate)
    if hasattr(model, "fit_spec"):
        for name, value in model.fit_spec().items():
            if name == "max_learning_rate":
                eff_lr = min(eff_lr, float(value))
            else:
                resolved_kwargs.setdefault(name, value)
    return {
        "learning_rate": eff_lr,
        "kwargs": resolved_kwargs,
    }


def fit_model(
    model,
    batch,
    *,
    steps=100,
    learning_rate=1e-2,
    key=None,
    objective=None,
    val_batch=None,
    eval_every=25,
    observer=None,
    compute_tracker: Any = None,
    **kwargs,
):
    import dataclasses
    import os

    import equinox as eqx
    import optax

    from livn.optimization.fit import fit
    from livn.optimization.train import (
        Best,
        Callback,
        EqxCheckpointer,
        Validate,
    )

    eff_cfg = resolve_effective_fit_config(
        model,
        learning_rate=learning_rate,
        **kwargs,
    )
    learning_rate = eff_cfg["learning_rate"]
    kwargs = eff_cfg["kwargs"]

    resume = bool(kwargs.pop("resume", True))
    kwargs["resume"] = resume

    if "checkpoint" in kwargs and kwargs["checkpoint"] is not None:
        kwargs["checkpoint"] = EqxCheckpointer.normalize(kwargs["checkpoint"])
    ckpt_obj = kwargs.get("checkpoint")
    ckpt_dir = (
        Path(ckpt_obj.directory)
        if ckpt_obj is not None and hasattr(ckpt_obj, "directory")
        else None
    )

    best_holder: dict[str, Any] = {
        "model": model,
        "loss": float("inf"),
        "state": None,
        "step": None,
        "filename": None,
        "sha256": None,
        "run_config": None,
    }
    val_cb = None
    if val_batch is not None:
        is_ensemble = hasattr(model, "fit_batch") and hasattr(model, "members")

        def _reconstruct(state):
            if is_ensemble:
                members = eqx.combine(state.theta, model.members)
                return eqx.tree_at(lambda m: m.members, model, members)
            return eqx.combine(state.theta, model)

        def _val_fn(state):
            cand = _reconstruct(state)
            val_nll = float(validation_nll_array(cand, val_batch))
            if observer is not None:
                observer(int(state.step), cand, val_nll, state)
            return {"nll": val_nll}

        def _on_improve(step, value, state):
            del step
            val = float(value)
            if not np.isfinite(val):
                return
            completed_step = int(state.step)
            cand = _reconstruct(state)
            best_holder["model"] = cand
            best_holder["loss"] = val
            best_holder["state"] = (
                dataclasses.replace(state) if dataclasses.is_dataclass(state) else state
            )
            best_holder["step"] = completed_step
            best_holder["run_config"] = (
                dict(compute_tracker.run_config)
                if compute_tracker is not None and compute_tracker.run_config
                else None
            )
            if ckpt_dir is not None and jax.process_index() == 0:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                tmp = ckpt_dir / f"_fit_model_best_step_{completed_step:08d}.tmp"
                eqx.tree_serialise_leaves(tmp, cand)
                digest = _sha256_file(tmp)
                rel_name = (
                    f"_fit_model_best_step_{completed_step:08d}_{digest[:12]}.eqx"
                )
                os.replace(tmp, ckpt_dir / rel_name)
                best_holder["filename"] = rel_name
                best_holder["sha256"] = digest

        class _BestPersist(Callback):
            def state_dict(self):
                if best_holder["step"] is None:
                    return None
                return {
                    "step": int(best_holder["step"]),
                    "loss": float(best_holder["loss"]),
                    "filename": best_holder["filename"],
                    "sha256": best_holder["sha256"],
                    "run_config": best_holder["run_config"],
                }

            def load_state_dict(self, d):
                if not isinstance(d, dict) or "step" not in d or "loss" not in d:
                    raise RuntimeError(
                        "Best checkpoint recovery failed (malformed_best_state): "
                        "missing step or loss in _BestPersist state"
                    )
                rel_name = d.get("filename")
                expected_sha = d.get("sha256")
                if not rel_name or not expected_sha:
                    raise RuntimeError(
                        "Best checkpoint recovery failed (missing_best_reference): "
                        "saved winner metadata lacks filename or sha256 digest"
                    )
                if Path(str(rel_name)).name != str(rel_name):
                    raise RuntimeError(
                        f"Best checkpoint recovery failed (invalid_best_filename): {rel_name!r}"
                    )
                if ckpt_dir is None:
                    raise RuntimeError(
                        "Best checkpoint recovery failed (missing_checkpoint_dir): "
                        "cannot locate saved winner without a checkpoint directory"
                    )
                saved_cfg = d.get("run_config")
                curr_cfg = (
                    compute_tracker.run_config
                    if compute_tracker is not None and compute_tracker.run_config
                    else None
                )
                if (
                    saved_cfg is not None
                    and curr_cfg is not None
                    and saved_cfg != curr_cfg
                ):
                    raise RuntimeError(
                        "Best checkpoint recovery failed (stale_best_checkpoint): "
                        "run_config mismatch"
                    )
                bp = ckpt_dir / str(rel_name)
                if not bp.is_file():
                    raise RuntimeError(
                        f"Best checkpoint recovery failed (missing_best_checkpoint): {bp} not found"
                    )
                actual_sha = _sha256_file(bp)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Best checkpoint recovery failed (corrupt_best_checkpoint): "
                        f"digest mismatch for {rel_name} ({actual_sha[:12]} != {str(expected_sha)[:12]})"
                    )
                best_holder["model"] = eqx.tree_deserialise_leaves(bp, model)
                best_holder["step"] = int(d["step"])
                best_holder["loss"] = float(d["loss"])
                best_holder["filename"] = str(rel_name)
                best_holder["sha256"] = str(expected_sha)
                best_holder["run_config"] = saved_cfg
                best_holder["state"] = None

        val_cb = Validate(_val_fn, every=eval_every, start=True)
        best_cb = Best(
            monitor="validation.nll", on_improve=_on_improve, validate=val_cb
        )
        callbacks = [
            *list(kwargs.pop("callbacks", ())),
            val_cb,
            best_cb,
            _BestPersist(),
        ]
        kwargs["callbacks"] = callbacks

    if compute_tracker is not None:
        compute_tracker.bind_fit(
            model=model,
            train_batch=batch,
            val_batch=val_batch,
            steps_budget=steps,
            learning_rate=learning_rate,
            validate_cb=val_cb,
            val_fn=validation_nll_array if val_batch is not None else None,
            val_args=(model, val_batch) if val_batch is not None else (),
            checkpoint=ckpt_obj,
            resume=resume,
        )

        kwargs["callbacks"] = [*list(kwargs.pop("callbacks", ())), compute_tracker]
        kwargs["analyze"] = compute_tracker.analyze

    def _restore_best(res):
        if compute_tracker is not None:
            if val_batch is not None and not compute_tracker.incomplete_accounting:
                hist_step, _ = compute_tracker.earliest_scheduled_winner()
                if best_holder["step"] != hist_step:
                    raise RuntimeError(
                        "Best checkpoint recovery failed (winner_history_mismatch): "
                        f"persisted winner step {best_holder['step']} != scheduled history winner {hist_step}"
                    )
            compute_tracker.selected_step_from_best = (
                int(best_holder["step"])
                if best_holder["step"] is not None
                else (
                    None if val_batch is not None else compute_tracker.completed_steps
                )
            )
        if (
            val_batch is None
            or best_holder["step"] is None
            or not np.isfinite(best_holder["loss"])
        ):
            return res
        best_state = best_holder["state"]
        updates: dict[str, Any] = {"model": best_holder["model"]}
        if best_state is not None:
            updates["state"] = best_state
            if hasattr(res, "theta") and hasattr(best_state, "theta"):
                updates["theta"] = best_state.theta
            if hasattr(res, "_internal") and hasattr(best_state, "theta"):
                updates["_internal"] = best_state.theta
        elif hasattr(res, "state") and res.state is not None:
            if dataclasses.is_dataclass(res.state):
                updates["state"] = dataclasses.replace(
                    res.state, step=int(best_holder["step"])
                )
        return dataclasses.replace(res, **updates)

    if hasattr(model, "fit_batch"):
        res = model.fit_batch(
            batch,
            steps=steps,
            learning_rate=learning_rate,
            key=key,
            objective=objective,
            **kwargs,
        )
        return _restore_best(res)

    kwargs.setdefault("params", eqx.is_inexact_array)
    if objective is None:

        def objective(current, data, *, key=None):
            if hasattr(current, "negative_log_likelihood"):
                return current.negative_log_likelihood(data, key=key)
            values = jax.vmap(lambda h, a, y: score_model(current, h, a, y))(
                data.history, data.actions, data.observations
            )
            return -jnp.mean(values)

    optimizer = kwargs.pop("optimizer", optax.adam(learning_rate))
    res = fit(
        model,
        objective=objective,
        data=batch,
        steps=steps,
        optimizer=optimizer,
        key=key,
        **kwargs,
    )
    return _restore_best(res)


__all__ = [
    "Distribution",
    "ForecastBatch",
    "History",
    "fit_model",
    "log_prob",
    "sample",
    "sample_model",
    "score_model",
]
