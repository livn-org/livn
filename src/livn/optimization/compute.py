from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

COUNTING_VERSION = "jaxpr_flops/2"
TRANSCENDENTAL_WEIGHT = 1

_ZERO_COST_PRIMITIVES: frozenset[str] = frozenset(
    {
        "and",
        "bitcast_convert_type",
        "broadcast_in_dim",
        "complex",
        "concatenate",
        "conj",
        "convert_element_type",
        "copy",
        "device_put",
        "dynamic_slice",
        "dynamic_update_slice",
        "eq",
        "gather",
        "ge",
        "gt",
        "imag",
        "iota",
        "is_finite",
        "le",
        "lt",
        "ne",
        "not",
        "or",
        "pad",
        "pcast",
        "random_bits",
        "random_fold_in",
        "random_seed",
        "random_split",
        "random_unwrap",
        "random_wrap",
        "real",
        "reshape",
        "rev",
        "scatter",
        "sharding_constraint",
        "shift_left",
        "shift_right_arithmetic",
        "shift_right_logical",
        "slice",
        "split",
        "squeeze",
        "stop_gradient",
        "threefry2x32",
        "transpose",
        "xor",
    }
)

_ELEMENTWISE_REAL_PRIMITIVES: frozenset[str] = frozenset(
    {
        "abs",
        "add",
        "add_any",
        "ceil",
        "clamp",
        "div",
        "floor",
        "max",
        "min",
        "mul",
        "neg",
        "nextafter",
        "rem",
        "round",
        "select_n",
        "sign",
        "square",
        "sub",
    }
)

_TRANSCENDENTAL_PRIMITIVES: frozenset[str] = frozenset(
    {
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "bessel_i0e",
        "bessel_i1e",
        "cbrt",
        "cos",
        "cosh",
        "digamma",
        "erf",
        "erfc",
        "erfinv",
        "exp",
        "exp2",
        "expm1",
        "lgamma",
        "log",
        "log1p",
        "logistic",
        "pow",
        "rsqrt",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
    }
)

_REDUCTION_PRIMITIVES: frozenset[str] = frozenset(
    {
        "reduce_and",
        "reduce_max",
        "reduce_min",
        "reduce_or",
        "reduce_prod",
        "reduce_sum",
        "reduce_xor",
    }
)

_SCAN_LIKE_CUMULATIVE: frozenset[str] = frozenset(
    {"cumsum", "cumprod", "cummax", "cummin"}
)


def _aval_size(aval: Any) -> int:
    shape = getattr(aval, "shape", None)
    if shape is None:
        return 0
    return int(math.prod(int(d) for d in shape))


def _is_complex_aval(aval: Any) -> bool:
    dtype = getattr(aval, "dtype", None)
    return dtype is not None and bool(jnp.issubdtype(dtype, jnp.complexfloating))


def _is_inexact_aval(aval: Any) -> bool:
    dtype = getattr(aval, "dtype", None)
    return dtype is not None and bool(jnp.issubdtype(dtype, jnp.inexact))


@dataclasses.dataclass
class FlopBreakdown:
    matmul_flops: int = 0
    elementwise_flops: int = 0
    reduction_flops: int = 0
    transcendental_flops: int = 0
    complex_flops: int = 0
    unknown_primitives: list[str] = dataclasses.field(default_factory=list)
    dynamic_control_flow: list[str] = dataclasses.field(default_factory=list)

    @property
    def total_flops(self) -> int:
        return (
            self.matmul_flops
            + self.elementwise_flops
            + self.reduction_flops
            + TRANSCENDENTAL_WEIGHT * self.transcendental_flops
        )

    @property
    def status(self) -> str:
        if self.dynamic_control_flow:
            return "unsupported_dynamic"
        if self.unknown_primitives:
            return "incomplete_unknown_primitives"
        return "ok"

    def add_scaled(self, other: FlopBreakdown, scale: int = 1) -> None:
        self.matmul_flops += other.matmul_flops * scale
        self.elementwise_flops += other.elementwise_flops * scale
        self.reduction_flops += other.reduction_flops * scale
        self.transcendental_flops += other.transcendental_flops * scale
        self.complex_flops += other.complex_flops * scale
        for item in other.unknown_primitives:
            if item not in self.unknown_primitives:
                self.unknown_primitives.append(item)
        for item in other.dynamic_control_flow:
            if item not in self.dynamic_control_flow:
                self.dynamic_control_flow.append(item)

    def to_dict(self) -> dict[str, Any]:
        return {
            "counting_version": COUNTING_VERSION,
            "transcendental_weight": TRANSCENDENTAL_WEIGHT,
            "status": self.status,
            "total_flops": int(self.total_flops),
            "matmul_flops": int(self.matmul_flops),
            "elementwise_flops": int(self.elementwise_flops),
            "reduction_flops": int(self.reduction_flops),
            "transcendental_flops": int(self.transcendental_flops),
            "complex_flops": int(self.complex_flops),
            "unknown_primitives": list(self.unknown_primitives),
            "dynamic_control_flow": list(self.dynamic_control_flow),
        }


def _count_dot_general(eqn: Any) -> tuple[int, bool]:
    lhs_aval = eqn.invars[0].aval
    rhs_aval = eqn.invars[1].aval
    out_aval = eqn.outvars[0].aval
    lhs_contract, _ = eqn.params["dimension_numbers"][0]
    contract_size = int(math.prod(int(lhs_aval.shape[d]) for d in lhs_contract))
    out_elems = _aval_size(out_aval)
    is_cplx = (
        _is_complex_aval(lhs_aval)
        or _is_complex_aval(rhs_aval)
        or _is_complex_aval(out_aval)
    )
    # Real FMA = 2 FLOPs; complex multiply-add = 6 (mul) + 2 (add) = 8 real FLOPs
    factor = 8 if is_cplx else 2
    return factor * out_elems * contract_size, is_cplx


def _count_conv(eqn: Any) -> tuple[int, bool]:
    lhs_aval = eqn.invars[0].aval
    rhs_aval = eqn.invars[1].aval
    out_aval = eqn.outvars[0].aval
    dn = eqn.params["dimension_numbers"]
    in_ch = int(lhs_aval.shape[dn.lhs_spec[1]])
    fg = int(eqn.params.get("feature_group_count", 1))
    kernel_spatial = int(math.prod(int(rhs_aval.shape[d]) for d in dn.rhs_spec[2:]))
    out_elems = _aval_size(out_aval)
    is_cplx = _is_complex_aval(out_aval)
    factor = 8 if is_cplx else 2
    return factor * out_elems * kernel_spatial * max(1, in_ch // max(1, fg)), is_cplx


def _walk_jaxpr(jaxpr: Any, *, path: str = "") -> FlopBreakdown:
    acc = FlopBreakdown()
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        eqn_path = f"{path}/{name}" if path else name

        if name == "scan":
            length = int(eqn.params["length"])
            body_jaxpr = eqn.params["jaxpr"].jaxpr
            sub = _walk_jaxpr(body_jaxpr, path=eqn_path)
            acc.add_scaled(sub, scale=length)
            continue

        if name == "while":
            acc.dynamic_control_flow.append(eqn_path)
            continue

        if name == "cond":
            branches = [
                _walk_jaxpr(b.jaxpr, path=f"{eqn_path}[{i}]")
                for i, b in enumerate(eqn.params["branches"])
            ]

            for b in branches:
                for item in b.unknown_primitives:
                    if item not in acc.unknown_primitives:
                        acc.unknown_primitives.append(item)
                for item in b.dynamic_control_flow:
                    if item not in acc.dynamic_control_flow:
                        acc.dynamic_control_flow.append(item)

            all_ok = all(b.status == "ok" for b in branches)
            sigs = {
                (
                    b.matmul_flops,
                    b.elementwise_flops,
                    b.reduction_flops,
                    b.transcendental_flops,
                    b.complex_flops,
                )
                for b in branches
            }
            if all_ok and len(sigs) == 1:
                acc.add_scaled(branches[0], scale=1)
            else:
                if eqn_path not in acc.dynamic_control_flow:
                    acc.dynamic_control_flow.append(eqn_path)
            continue

        sub_jaxpr = None
        for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
            cand = eqn.params.get(key)
            if cand is not None:
                sub_jaxpr = getattr(cand, "jaxpr", cand)
                break
        if sub_jaxpr is not None:
            acc.add_scaled(_walk_jaxpr(sub_jaxpr, path=eqn_path), scale=1)
            continue

        if name in _ZERO_COST_PRIMITIVES:
            continue

        # Skip pure integer / boolean arithmetic (indexing, control counters)
        out_avals = [v.aval for v in eqn.outvars]
        in_avals = [v.aval for v in eqn.invars]
        if not any(_is_inexact_aval(a) for a in (*out_avals, *in_avals)):
            continue

        if name == "dot_general":
            fl, is_cplx = _count_dot_general(eqn)
            acc.matmul_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name == "conv_general_dilated":
            fl, is_cplx = _count_conv(eqn)
            acc.matmul_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name == "one_minus_square":
            out_aval = out_avals[0]
            n = _aval_size(out_aval)
            is_cplx = _is_complex_aval(out_aval)
            # 1 - x*x -> 1 mul + 1 sub (2 real FLOPs; 6 + 2 = 8 complex)
            fl = (8 if is_cplx else 2) * n
            acc.elementwise_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name == "integer_pow":
            out_aval = out_avals[0]
            y = int(eqn.params["y"])
            n_ops = 0 if y in (0, 1) else max(1, abs(y) - 1) if y > 1 else abs(y)
            is_cplx = _is_complex_aval(out_aval)
            fl = _aval_size(out_aval) * n_ops * (6 if is_cplx else 1)
            acc.elementwise_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name in _ELEMENTWISE_REAL_PRIMITIVES:
            out_aval = out_avals[0]
            n = _aval_size(out_aval)
            is_cplx = any(_is_complex_aval(a) for a in (*in_avals, out_aval))
            if name == "select_n":
                # Pure mux has zero arithmetic cost
                continue
            if is_cplx:
                if name in ("add", "add_any", "sub", "neg"):
                    fl = 2 * n
                elif name in ("mul", "square"):
                    fl = 6 * n
                elif name == "div":
                    fl = 11 * n
                elif name == "abs":
                    fl = 3 * n
                else:
                    fl = 2 * n
                acc.elementwise_flops += fl
                acc.complex_flops += fl
            else:
                acc.elementwise_flops += n
            continue

        if name in _TRANSCENDENTAL_PRIMITIVES:
            out_aval = out_avals[0]
            n = _aval_size(out_aval)
            is_cplx = _is_complex_aval(out_aval) or any(
                _is_complex_aval(a) for a in in_avals
            )
            fl = (4 if is_cplx else 1) * n
            acc.transcendental_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name in _REDUCTION_PRIMITIVES:
            in_elems = _aval_size(in_avals[0])
            out_elems = _aval_size(out_avals[0])
            combines = max(0, in_elems - out_elems)
            is_cplx = _is_complex_aval(in_avals[0])
            if is_cplx:
                fl = combines * (6 if name == "reduce_prod" else 2)
                acc.reduction_flops += fl
                acc.complex_flops += fl
            else:
                acc.reduction_flops += combines
            continue

        if name in _SCAN_LIKE_CUMULATIVE:
            in_aval = in_avals[0]
            axis = int(eqn.params.get("axis", 0))
            axis_len = int(in_aval.shape[axis]) if in_aval.shape else 0
            n = _aval_size(in_aval)
            combines = (n // max(1, axis_len)) * max(0, axis_len - 1)
            is_cplx = _is_complex_aval(in_aval)
            fl = combines * (
                6 if is_cplx and name == "cumprod" else 2 if is_cplx else 1
            )
            acc.reduction_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name in ("scatter-add", "scatter-mul", "scatter-min", "scatter-max"):
            upd_aval = in_avals[2]
            n = _aval_size(upd_aval)
            is_cplx = _is_complex_aval(upd_aval)
            fl = n * (6 if is_cplx and name == "scatter-mul" else 2 if is_cplx else 1)
            acc.elementwise_flops += fl
            if is_cplx:
                acc.complex_flops += fl
            continue

        if name == "cholesky":
            shape = out_avals[0].shape
            m = int(shape[-1])
            batch = int(math.prod(int(d) for d in shape[:-2])) if len(shape) > 2 else 1
            fl = batch * (m**3) // 3
            acc.matmul_flops += fl
            continue

        if name == "triangular_solve":
            b_shape = in_avals[1].shape
            a_shape = in_avals[0].shape
            m = int(a_shape[-1])
            n_rhs = int(math.prod(int(d) for d in b_shape)) // max(1, m)
            fl = m * m * n_rhs
            acc.matmul_flops += fl
            continue

        if name not in acc.unknown_primitives:
            acc.unknown_primitives.append(name)

    return acc


def count_jaxpr_flops(closed_jaxpr: Any) -> FlopBreakdown:
    jaxpr = getattr(closed_jaxpr, "jaxpr", closed_jaxpr)
    return _walk_jaxpr(jaxpr)


def _to_abstract(tree: Any) -> Any:
    def _leaf(x: Any) -> Any:
        if eqx.is_array(x):
            return jax.ShapeDtypeStruct(x.shape, x.dtype)
        return x

    return jtu.tree_map(_leaf, tree)


def count_callable_flops(
    fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> FlopBreakdown:
    dyn_args, stat_args = eqx.partition(args, eqx.is_array)
    dyn_kwargs, stat_kwargs = eqx.partition(kwargs, eqx.is_array)
    abs_args = _to_abstract(dyn_args)
    abs_kwargs = _to_abstract(dyn_kwargs)

    def _wrapped(d_args: Any, d_kwargs: Any) -> Any:
        full_args = eqx.combine(d_args, stat_args)
        full_kwargs = eqx.combine(d_kwargs, stat_kwargs)
        return fn(*full_args, **full_kwargs)

    closed = jax.make_jaxpr(_wrapped)(abs_args, abs_kwargs)
    return count_jaxpr_flops(closed)


__all__ = [
    "COUNTING_VERSION",
    "TRANSCENDENTAL_WEIGHT",
    "FlopBreakdown",
    "count_callable_flops",
    "count_jaxpr_flops",
]
