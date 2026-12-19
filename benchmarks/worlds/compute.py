from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any, Literal

from livn.optimization.compute import COUNTING_VERSION
from livn.optimization.train import Callback

COMPUTE_SCHEMA = "worlds_compute/4"
EventKind = Literal["scheduled", "resume"]


def scheduled_selection_cost(
    step: int,
    *,
    update_flops: int,
    val_flops: int,
    eval_every: int,
) -> int:
    """Cumulative fixed-schedule selection cost ``C(t) = t * U + (1 + floor(t / k)) * V``."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    if (
        isinstance(eval_every, bool)
        or not isinstance(eval_every, int)
        or eval_every <= 0
    ):
        raise ValueError(f"eval_every must be a positive integer, got {eval_every!r}")
    if (
        isinstance(update_flops, bool)
        or not isinstance(update_flops, int)
        or update_flops < 0
        or isinstance(val_flops, bool)
        or not isinstance(val_flops, int)
        or val_flops < 0
    ):
        raise ValueError("FLOP counts must be non-negative integers")
    n_vals = 1 + (step // eval_every)
    return int(step * update_flops + n_vals * val_flops)


def affordable_endpoint(
    cap: int,
    *,
    update_flops: int,
    val_flops: int,
    eval_every: int,
) -> int | None:
    """Largest scheduled validation step with ``C(step) <= cap``, or ``None`` if ``cap < V``."""
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        raise ValueError(f"cap must be a non-negative integer, got {cap!r}")
    if (
        isinstance(eval_every, bool)
        or not isinstance(eval_every, int)
        or eval_every <= 0
    ):
        raise ValueError(f"eval_every must be a positive integer, got {eval_every!r}")
    if (
        isinstance(update_flops, bool)
        or not isinstance(update_flops, int)
        or update_flops <= 0
        or isinstance(val_flops, bool)
        or not isinstance(val_flops, int)
        or val_flops < 0
    ):
        raise ValueError(
            f"update_flops must be a positive integer and val_flops non-negative, got {update_flops!r}, {val_flops!r}"
        )
    if cap < val_flops:
        return None
    block = eval_every * update_flops + val_flops
    n_blocks = (cap - val_flops) // block
    return int(eval_every * n_blocks)


def _require_int(value: Any, name: str, *, allow_none: bool = False) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"Malformed validation event: {name} cannot be None")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Malformed validation event: {name} must be an integer, got {value!r}"
        )
    return int(value)


def _batch_shape_summary(batch: Any) -> list[list[int]] | None:
    if batch is None:
        return None
    if hasattr(batch, "shape"):
        return [[int(s) for s in batch.shape]]
    if isinstance(batch, tuple) and hasattr(batch, "_fields"):
        vals = [getattr(batch, f, None) for f in batch._fields]
    elif dataclasses.is_dataclass(batch) and not isinstance(batch, type):
        vals = [getattr(batch, f.name, None) for f in dataclasses.fields(batch)]
    elif isinstance(batch, Mapping):
        vals = [batch[k] for k in sorted(batch)]
    else:
        vals = [
            getattr(batch, attr, None)
            for attr in sorted(getattr(batch, "__dict__", ()))
        ]
    shapes: list[list[int]] = []
    for val in vals:
        if hasattr(val, "shape"):
            shapes.append([int(s) for s in val.shape])
        elif val is not None and not isinstance(val, (int, float, str, bool, bytes)):
            nested = _batch_shape_summary(val)
            if nested:
                shapes.extend(nested)
    return shapes or None


@dataclasses.dataclass(frozen=True)
class ComputeProfile:
    counting_version: str
    status: str
    reason: Any = None
    update_flops: int | None = None
    validation_flops_per_call: int | None = None
    update_breakdown: dict[str, Any] | None = None
    validation_breakdown: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.update_flops is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "counting_version": self.counting_version,
            "status": self.status,
            "reason": self.reason,
            "update_flops": self.update_flops,
            "validation_flops_per_call": self.validation_flops_per_call,
            "update_profile": self.update_breakdown,
            "validation_profile": self.validation_breakdown,
        }


@dataclasses.dataclass(frozen=True)
class ValidationEvent:
    step: int
    kind: EventKind
    val_nll: float | None
    best_step_so_far: int | None = None
    cumulative_updates: int = 0
    cumulative_validations: int = 0
    cumulative_flops: int | None = None

    def to_dict(self) -> dict[str, Any]:
        clean_nll = (
            None
            if self.val_nll is None or not math.isfinite(float(self.val_nll))
            else float(self.val_nll)
        )
        return {
            "step": int(self.step),
            "kind": self.kind,
            "val_nll": clean_nll,
            "best_step_so_far": self.best_step_so_far,
            "cumulative_updates": int(self.cumulative_updates),
            "cumulative_validations": int(self.cumulative_validations),
            "cumulative_flops": self.cumulative_flops,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ValidationEvent:
        """Strictly parse a validation event from JSON or checkpoint metadata."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Malformed validation event (expected mapping): {data!r}")
        if "step" not in data or "val_nll" not in data:
            raise ValueError(
                f"Malformed validation event (missing step/val_nll): {data!r}"
            )
        step = _require_int(data["step"], "step")
        assert step is not None
        if step < 0:
            raise ValueError(f"Malformed validation event: negative step {step}")

        raw_kind = data.get("kind", "scheduled")
        if raw_kind not in ("scheduled", "resume"):
            raise ValueError(f"Malformed validation event: unknown kind {raw_kind!r}")
        kind: EventKind = raw_kind

        raw_nll = data["val_nll"]
        if raw_nll is None:
            nll: float | None = None
        elif isinstance(raw_nll, bool) or not isinstance(raw_nll, (int, float)):
            raise ValueError(f"Malformed val_nll in event at step {step}: {raw_nll!r}")
        else:
            f_val = float(raw_nll)
            nll = f_val if math.isfinite(f_val) else None

        best_so_far = _require_int(
            data.get("best_step_so_far"), "best_step_so_far", allow_none=True
        )
        cum_u = _require_int(data.get("cumulative_updates", 0), "cumulative_updates")
        cum_v = _require_int(
            data.get("cumulative_validations", 0), "cumulative_validations"
        )
        cum_f = _require_int(
            data.get("cumulative_flops"), "cumulative_flops", allow_none=True
        )
        assert cum_u is not None and cum_v is not None
        return cls(
            step=step,
            kind=kind,
            val_nll=nll,
            best_step_so_far=best_so_far,
            cumulative_updates=cum_u,
            cumulative_validations=cum_v,
            cumulative_flops=cum_f,
        )


@dataclasses.dataclass(frozen=True)
class ComputeRecord:
    status: str
    schema: str = COMPUTE_SCHEMA
    reason: Any = None
    counting_version: str | None = COUNTING_VERSION
    n_trainable_params: int | None = None
    steps_budget: int | None = None
    completed_steps: int | None = None
    selected_step: int | None = None
    validation_enabled: bool = True
    eval_every: int | None = None
    n_validations: int = 0
    n_scheduled_validations: int = 0
    n_resume_validations: int = 0
    fit_s_raw: float = 0.0
    trace_s_raw: float = 0.0
    update_flops: int | None = None
    validation_flops_per_call: int | None = None
    total_training_flops: int | None = None
    validation_flops: int | None = None
    resume_validation_flops: int | None = None
    selection_cost_flops: int | None = None
    scheduled_selection_cost_flops: int | None = None
    flops_to_selected_checkpoint: int | None = None
    events: tuple[dict[str, Any], ...] = ()
    update_profile: dict[str, Any] | None = None
    validation_profile: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["events"] = list(self.events)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


class ComputeTracker(Callback):
    def __init__(self, *, config: Mapping[str, Any] | None = None) -> None:
        self._extra_config: dict[str, Any] = dict(config) if config else {}
        self._bound: bool = False
        self.eval_every: int | None = None
        self.steps_budget: int = 0
        self.validation_enabled: bool = False
        self._validate_cb: Any = None
        self._val_fn: Any = None
        self._val_args: tuple[Any, ...] = ()
        self._checkpoint: Any = None
        self._resume: bool = False
        self.run_config: dict[str, Any] = {}

        self.profile: ComputeProfile | None = None
        self.completed_steps: int = 0
        self.actual_updates: int = 0
        self.actual_validations: int = 0
        self.events: list[ValidationEvent] = []
        self._best_sched_step: int | None = None
        self._best_sched_nll: float = float("inf")
        self._restored: bool = False
        self._recompute_event_costs: bool = False
        self.incomplete_accounting: bool = False
        self.incomplete_reason: str | None = None
        self.trace_s: float = 0.0
        self.selected_step_from_best: int | None = None

    def bind_fit(
        self,
        *,
        model: Any,
        train_batch: Any,
        val_batch: Any,
        steps_budget: int,
        learning_rate: float,
        validate_cb: Any = None,
        val_fn: Any = None,
        val_args: tuple[Any, ...] = (),
        checkpoint: Any = None,
        resume: bool = False,
    ) -> None:
        if self._bound:
            raise RuntimeError("ComputeTracker cannot be reused across fits")
        self._bound = True
        self.steps_budget = int(steps_budget)
        self._validate_cb = validate_cb
        self.validation_enabled = validate_cb is not None
        self.eval_every = int(validate_cb.every) if validate_cb is not None else None
        self._val_fn = val_fn if self.validation_enabled else None
        self._val_args = tuple(val_args) if self.validation_enabled else ()
        self._checkpoint = checkpoint
        self._resume = bool(resume)
        self.run_config = {
            "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
            "learning_rate": float(learning_rate),
            "eval_every": self.eval_every,
            "train_shape": _batch_shape_summary(train_batch),
            "val_shape": _batch_shape_summary(val_batch),
            **self._extra_config,
        }

        if self._resume and self._checkpoint is not None:
            self._preflight_resume_check()

    def _preflight_resume_check(self) -> None:
        latest = (
            self._checkpoint.latest() if hasattr(self._checkpoint, "latest") else None
        )
        if latest is None:
            return
        reader = getattr(self._checkpoint, "callback_states", None)
        if reader is None:
            return
        cb_states = reader(latest) or {}
        saved = next(
            (
                v
                for k, v in cb_states.items()
                if k.startswith("ComputeTracker:") and isinstance(v, Mapping)
            ),
            None,
        )
        if saved is None:
            return
        saved_cfg = saved.get("run_config")
        if saved_cfg is not None and saved_cfg != self.run_config:
            raise ValueError(
                f"Incompatible checkpoint resume at step {latest}: run_config mismatch "
                f"(saved={saved_cfg!r}, current={self.run_config!r})"
            )
        saved_every = saved.get("eval_every")
        if saved_every != self.eval_every:
            raise ValueError(
                f"Incompatible checkpoint resume at step {latest}: eval_every mismatch "
                f"(saved={saved_every!r}, current={self.eval_every!r})"
            )
        saved_ver = saved.get("counting_version")
        if saved_ver is not None and saved_ver != COUNTING_VERSION:
            self._recompute_event_costs = True

    def analyze(self, info: Mapping[str, Any]) -> None:
        """Opt-in analysis hook passed to ``livn.optimization.fit(..., analyze=...)``."""
        import time

        from livn.optimization.compute import count_callable_flops

        t0 = time.perf_counter()
        if not info.get("supported"):
            upd_dict: dict[str, Any] = {
                "status": "unsupported",
                "reason": info.get("reason", "unknown"),
            }
            upd_ok = False
        else:
            upd_bd = count_callable_flops(
                info["update_fn"],
                info["raw"],
                info["opt_state"],
                args=(info["static"], info["batch"], info["key"]),
            )
            upd_dict = upd_bd.to_dict()
            upd_ok = upd_bd.status == "ok"

        val_dict: dict[str, Any] | None = None
        if self.validation_enabled:
            if self._val_fn is None:
                val_dict = {
                    "status": "missing_validation_profile",
                    "reason": "validation_enabled_without_val_fn",
                }
                val_ok = False
            else:
                val_bd = count_callable_flops(self._val_fn, *self._val_args)
                val_dict = val_bd.to_dict()
                val_ok = val_bd.status == "ok"
        else:
            val_ok = True
        self.trace_s = time.perf_counter() - t0

        if upd_ok and val_ok:
            self.profile = ComputeProfile(
                counting_version=COUNTING_VERSION,
                status="ok",
                reason=None,
                update_flops=int(upd_dict["total_flops"]),
                validation_flops_per_call=(
                    int(val_dict["total_flops"]) if val_dict is not None else 0
                ),
                update_breakdown=upd_dict,
                validation_breakdown=val_dict,
            )
        else:
            bad = upd_dict if not upd_ok else (val_dict or {})
            self.profile = ComputeProfile(
                counting_version=COUNTING_VERSION,
                status=str(bad.get("status", "unsupported")),
                reason=(
                    bad.get("reason")
                    or bad.get("dynamic_control_flow")
                    or bad.get("unknown_primitives")
                    or "unsupported_profile"
                ),
                update_flops=None,
                validation_flops_per_call=None,
                update_breakdown=upd_dict,
                validation_breakdown=val_dict,
            )

    def _recompute_restored_event_costs(self) -> None:
        if not self.events:
            return
        prof = self.profile
        if prof is not None and prof.ok:
            u = int(prof.update_flops or 0)
            v = int(prof.validation_flops_per_call or 0)
            self.events = [
                dataclasses.replace(
                    ev,
                    cumulative_flops=int(
                        ev.cumulative_updates * u + ev.cumulative_validations * v
                    ),
                )
                for ev in self.events
            ]
        else:
            self.events = [
                dataclasses.replace(ev, cumulative_flops=None) for ev in self.events
            ]

    def _record_validation(self, step: int, raw_nll: Any, *, kind: EventKind) -> None:
        self.actual_validations += 1
        nll: float | None = None
        if raw_nll is not None:
            f_val = float(raw_nll)
            if math.isfinite(f_val):
                nll = f_val
        if kind == "scheduled" and nll is not None and nll < self._best_sched_nll:
            self._best_sched_nll = nll
            self._best_sched_step = step

        cum_flops: int | None = None
        if self.profile is not None and self.profile.ok:
            u = int(self.profile.update_flops or 0)
            v = int(self.profile.validation_flops_per_call or 0)
            cum_flops = int(self.actual_updates * u + self.actual_validations * v)

        self.events.append(
            ValidationEvent(
                step=int(step),
                kind=kind,
                val_nll=nll,
                best_step_so_far=self._best_sched_step,
                cumulative_updates=self.actual_updates,
                cumulative_validations=self.actual_validations,
                cumulative_flops=cum_flops,
            )
        )

    def on_fit_start(self, state) -> None:
        step = int(state.step)
        restored, self._restored = self._restored, False
        if step > 0 and not restored:
            self.incomplete_accounting = True
            self.incomplete_reason = "missing_tracker_history"
            self.completed_steps = step
            self.actual_updates = step
        elif not restored:
            self.completed_steps = step
        else:
            if step != self.completed_steps:
                self.incomplete_accounting = True
                self.incomplete_reason = (
                    f"restored_step_mismatch:{step}!={self.completed_steps}"
                )
            self.completed_steps = step
            if self._recompute_event_costs:
                self._recompute_restored_event_costs()
                self._recompute_event_costs = False

        if self._validate_cb is not None and self._validate_cb.baseline is not None:
            has_sched_zero = any(
                e.step == 0 and e.kind == "scheduled" for e in self.events
            )
            kind: EventKind = (
                "scheduled" if (step == 0 and not has_sched_zero) else "resume"
            )
            self._record_validation(
                step, self._validate_cb.baseline.get("nll"), kind=kind
            )

    def on_step_end(self, step, state, metrics) -> None:
        del step
        self.completed_steps = int(state.step)
        self.actual_updates += 1
        val = metrics.get("validation") if isinstance(metrics, Mapping) else None
        if isinstance(val, Mapping) and "nll" in val:
            self._record_validation(self.completed_steps, val["nll"], kind="scheduled")

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": COMPUTE_SCHEMA,
            "counting_version": COUNTING_VERSION,
            "run_config": self.run_config,
            "eval_every": self.eval_every,
            "completed_steps": self.completed_steps,
            "actual_updates": self.actual_updates,
            "actual_validations": self.actual_validations,
            "best_sched_step": self._best_sched_step,
            "best_sched_nll": (
                None
                if not math.isfinite(self._best_sched_nll)
                else self._best_sched_nll
            ),
            "incomplete_accounting": self.incomplete_accounting,
            "incomplete_reason": self.incomplete_reason,
            "events": [e.to_dict() for e in self.events],
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        if not isinstance(d, Mapping) or "events" not in d:
            self.incomplete_accounting = True
            self.incomplete_reason = "missing_tracker_history"
            return
        if d.get("eval_every") != self.eval_every:
            self.incomplete_accounting = True
            self.incomplete_reason = "mismatched_eval_every"
        if (
            self.run_config
            and d.get("run_config") is not None
            and d.get("run_config") != self.run_config
        ):
            self.incomplete_accounting = True
            self.incomplete_reason = "mismatched_run_config"
        if d.get("counting_version") != COUNTING_VERSION:
            self._recompute_event_costs = True

        self.completed_steps = int(d.get("completed_steps", 0))
        self.actual_updates = int(d.get("actual_updates", self.completed_steps))
        self.actual_validations = int(d.get("actual_validations", 0))
        self._best_sched_step = (
            None if d.get("best_sched_step") is None else int(d["best_sched_step"])
        )
        raw_best = d.get("best_sched_nll")
        self._best_sched_nll = float("inf") if raw_best is None else float(raw_best)
        if d.get("incomplete_accounting"):
            self.incomplete_accounting = True
            self.incomplete_reason = str(d.get("incomplete_reason") or "incomplete")
        self.events = [ValidationEvent.from_dict(e) for e in d.get("events", ())]
        if self.actual_validations != len(self.events):
            self.incomplete_accounting = True
            self.incomplete_reason = f"validation_count_mismatch:{self.actual_validations}!={len(self.events)}"
        self._restored = True

    def earliest_scheduled_winner(self) -> tuple[int | None, float | None]:
        best_step: int | None = None
        best_nll = float("inf")
        for ev in self.events:
            if ev.kind != "scheduled":
                continue
            if ev.val_nll is not None and ev.val_nll < best_nll:
                best_nll = ev.val_nll
                best_step = ev.step
        if best_step is None:
            return None, None
        return best_step, best_nll

    def finalize_record(
        self,
        *,
        selected_step: int | None,
        fit_s: float,
        n_trainable_params: int | None,
    ) -> ComputeRecord:
        prof = self.profile
        status = (
            "incomplete_accounting"
            if self.incomplete_accounting
            else (prof.status if prof is not None else "not_profiled")
        )
        reason = (
            self.incomplete_reason
            if self.incomplete_accounting
            else (prof.reason if prof is not None else None)
        )

        sched_events = [e for e in self.events if e.kind == "scheduled"]
        resume_events = [e for e in self.events if e.kind == "resume"]

        if status == "ok" and prof is not None and prof.ok:
            u = int(prof.update_flops or 0)
            v = int(prof.validation_flops_per_call or 0)
            total_train = int(self.actual_updates * u)
            total_val = int(self.actual_validations * v)
            actual_sel = int(total_train + total_val)
            resume_val_flops = int(len(resume_events) * v)
            if self.validation_enabled and self.eval_every is not None:
                sched_sel: int | None = scheduled_selection_cost(
                    self.completed_steps,
                    update_flops=u,
                    val_flops=v,
                    eval_every=self.eval_every,
                )
            else:
                sched_sel = total_train

            flops_to_sel: int | None = None
            if selected_step is not None:
                if self.validation_enabled:
                    match = next(
                        (e for e in sched_events if e.step == selected_step), None
                    )
                    if match is not None and match.cumulative_flops is not None:
                        flops_to_sel = int(match.cumulative_flops)
                else:
                    flops_to_sel = int(selected_step * u)
        else:
            u = None
            v = None
            total_train = None
            total_val = None
            actual_sel = None
            resume_val_flops = None
            sched_sel = None
            flops_to_sel = None

        return ComputeRecord(
            schema=COMPUTE_SCHEMA,
            status=status,
            reason=reason,
            counting_version=prof.counting_version
            if prof is not None
            else COUNTING_VERSION,
            n_trainable_params=n_trainable_params,
            steps_budget=int(self.steps_budget),
            completed_steps=int(self.completed_steps),
            selected_step=selected_step,
            validation_enabled=self.validation_enabled,
            eval_every=self.eval_every,
            n_validations=int(self.actual_validations),
            n_scheduled_validations=len(sched_events),
            n_resume_validations=len(resume_events),
            fit_s_raw=float(fit_s),
            trace_s_raw=float(self.trace_s),
            update_flops=u,
            validation_flops_per_call=v,
            total_training_flops=total_train,
            validation_flops=total_val,
            resume_validation_flops=resume_val_flops,
            selection_cost_flops=actual_sel,
            scheduled_selection_cost_flops=sched_sel,
            flops_to_selected_checkpoint=flops_to_sel,
            events=tuple(e.to_dict() for e in self.events),
            update_profile=prof.update_breakdown if prof is not None else None,
            validation_profile=prof.validation_breakdown if prof is not None else None,
        )

    def finalize(
        self,
        *,
        selected_step: int | None,
        fit_s: float,
        n_trainable_params: int | None,
    ) -> dict[str, Any]:
        return self.finalize_record(
            selected_step=selected_step,
            fit_s=fit_s,
            n_trainable_params=n_trainable_params,
        ).to_dict()


def build_compute_record(
    tracker: ComputeTracker | None,
    *,
    fit_s: float,
    n_trainable_params: int | None,
    steps_budget: int | None = None,
    eval_every: int | None = None,
    selected_step: int | None = None,
    status_override: str | None = None,
    reason_override: str | None = None,
) -> dict[str, Any]:
    if tracker is not None and status_override is None:
        if steps_budget is not None and int(steps_budget) != tracker.steps_budget:
            raise ValueError(
                f"Conflicting steps_budget: {steps_budget} != tracker.steps_budget ({tracker.steps_budget})"
            )
        if (
            eval_every is not None
            and tracker.eval_every is not None
            and int(eval_every) != tracker.eval_every
        ):
            raise ValueError(
                f"Conflicting eval_every: {eval_every} != tracker.eval_every ({tracker.eval_every})"
            )
        return tracker.finalize(
            selected_step=(
                tracker.selected_step_from_best
                if selected_step is None
                else selected_step
            ),
            fit_s=fit_s,
            n_trainable_params=n_trainable_params,
        )

    is_not_fitted = status_override == "not_fitted"
    return ComputeRecord(
        status=status_override or "not_profiled",
        reason=reason_override,
        counting_version=None if is_not_fitted else COUNTING_VERSION,
        n_trainable_params=n_trainable_params,
        steps_budget=0 if is_not_fitted else steps_budget,
        completed_steps=0 if is_not_fitted else None,
        selected_step=0 if is_not_fitted else selected_step,
        validation_enabled=not is_not_fitted and eval_every is not None,
        eval_every=eval_every,
        fit_s_raw=float(fit_s),
    ).to_dict()


__all__ = [
    "COMPUTE_SCHEMA",
    "ComputeProfile",
    "ComputeRecord",
    "ComputeTracker",
    "ValidationEvent",
    "affordable_endpoint",
    "build_compute_record",
    "scheduled_selection_cost",
]
