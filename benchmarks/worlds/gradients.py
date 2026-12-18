from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.worlds.models import ForecastBatch, History, fit_model, score_model
from livn.optimization import surrogates

DecoderKind = Literal["linear_spatial", "nonlinear_tanh"]
TaskKind = Literal["pendulum", "mountain_car", "reacher"]

# Fixed, deterministic set of 4 initial states per task chosen so the optimal
# control direction spans opposite signs and distinct dynamical regimes (each
# state is crossed with all 6 ID/OOD stimulus probes = 24 evaluations/task/decoder).
TASK_STATES: dict[TaskKind, tuple[tuple[float, ...], ...]] = {
    # Pendulum-v1: (theta0, theta_dot0) in radians and rad/s
    "pendulum": (
        (1.2, 0.0),  # right tilt from rest (requires negative torque)
        (-1.2, 0.0),  # symmetric left tilt from rest (requires positive torque)
        (2.4, 1.5),  # near-bottom swing-up with positive angular velocity
        (-0.6, -1.5),  # near-upright braking with negative angular velocity
    ),
    # MountainCarContinuous-v0: (pos0, vel0)
    "mountain_car": (
        (-0.5, 0.0),  # resting at the valley floor
        (-0.8, 0.02),  # left slope moving right
        (-0.2, -0.02),  # right slope sliding back left
        (0.1, 0.03),  # climbing toward goal (0.45) with positive momentum
    ),
    # Reacher-2D: (th1, th2, target_x, target_y) spanning all 4 target quadrants
    "reacher": (
        (0.3, 0.5, 1.2, 0.8),  # quadrant I (+x, +y)
        (0.8, -0.4, -0.9, 1.1),  # quadrant II (-x, +y)
        (-0.6, 0.7, -1.1, -0.8),  # quadrant III (-x, -y)
        (-0.2, -0.5, 1.0, -1.0),  # quadrant IV (+x, -y)
    ),
}

TASK_ACTION_DIM: dict[TaskKind, int] = {
    "pendulum": 1,
    "mountain_car": 1,
    "reacher": 2,
}


def _angle_normalize(x: jax.Array) -> jax.Array:
    return ((x + jnp.pi) % (2.0 * jnp.pi)) - jnp.pi


def pendulum_rollout(
    torques: jax.Array,
    *,
    theta0: float = 1.2,
    theta_dot0: float = 0.0,
    dt: float = 0.05,
    g: float = 10.0,
    m: float = 1.0,
    length: float = 1.0,
    max_torque: float = 2.0,
    max_speed: float = 8.0,
) -> jax.Array:
    """Differentiable ``Pendulum-v1`` cumulative reward over ``(H,)`` torques."""
    theta = jnp.asarray(theta0, dtype=jnp.float32)
    theta_dot = jnp.asarray(theta_dot0, dtype=jnp.float32)
    total_reward = jnp.asarray(0.0, dtype=jnp.float32)

    def body(carry, raw_u):
        th, thdot, acc = carry
        u = jnp.clip(raw_u, -max_torque, max_torque)
        reward = -(_angle_normalize(th) ** 2 + 0.1 * thdot**2 + 0.001 * u**2)
        new_thdot = thdot + (
            (3.0 * g / (2.0 * length) * jnp.sin(th) + 3.0 / (m * length**2) * u) * dt
        )
        new_thdot = jnp.clip(new_thdot, -max_speed, max_speed)
        new_th = th + new_thdot * dt
        return (new_th, new_thdot, acc + reward), None

    (_, _, total_reward), _ = jax.lax.scan(
        body, (theta, theta_dot, total_reward), torques
    )
    return total_reward


def mountain_car_rollout(
    forces: jax.Array,
    *,
    pos0: float = -0.5,
    vel0: float = 0.0,
    power: float = 0.0015,
    gravity: float = 0.0025,
    goal_pos: float = 0.45,
    max_speed: float = 0.07,
) -> jax.Array:
    """Differentiable ``MountainCarContinuous-v0`` cumulative reward over ``(H,)`` forces."""
    pos = jnp.asarray(pos0, dtype=jnp.float32)
    vel = jnp.asarray(vel0, dtype=jnp.float32)
    total_reward = jnp.asarray(0.0, dtype=jnp.float32)

    def body(carry, raw_f):
        p, v, acc = carry
        f = jnp.clip(raw_f, -1.0, 1.0)
        new_v = jnp.clip(
            v + f * power - gravity * jnp.cos(3.0 * p), -max_speed, max_speed
        )
        new_p = jnp.clip(p + new_v, -1.2, 0.6)
        # Smooth goal-proximity + kinetic energy + action cost
        reward = -((goal_pos - new_p) ** 2) + 2.0 * (new_v**2) - 0.1 * (f**2)
        return (new_p, new_v, acc + reward), None

    (_, _, total_reward), _ = jax.lax.scan(body, (pos, vel, total_reward), forces)
    return total_reward


def reacher_rollout(
    torques_2d: jax.Array,
    *,
    th1_0: float = 0.3,
    th2_0: float = 0.5,
    target_x: float = 1.2,
    target_y: float = 0.8,
    dt: float = 0.05,
    l1: float = 1.0,
    l2: float = 1.0,
    max_torque: float = 2.0,
    max_speed: float = 4.0,
) -> jax.Array:
    """Differentiable 2-DOF planar ``Reacher-2D`` reward over ``(H, 2)`` torques."""
    th = jnp.asarray([th1_0, th2_0], dtype=jnp.float32)
    dth = jnp.zeros(2, dtype=jnp.float32)
    target = jnp.asarray([target_x, target_y], dtype=jnp.float32)
    total_reward = jnp.asarray(0.0, dtype=jnp.float32)

    def body(carry, raw_u):
        ang, vel, acc = carry
        u = jnp.clip(raw_u, -max_torque, max_torque)
        new_vel = jnp.clip(vel + u * dt, -max_speed, max_speed)
        new_ang = ang + new_vel * dt
        tip_x = l1 * jnp.cos(new_ang[0]) + l2 * jnp.cos(new_ang[0] + new_ang[1])
        tip_y = l1 * jnp.sin(new_ang[0]) + l2 * jnp.sin(new_ang[0] + new_ang[1])
        dist2 = (tip_x - target[0]) ** 2 + (tip_y - target[1]) ** 2
        reward = -dist2 - 0.01 * jnp.sum(u**2)
        return (new_ang, new_vel, acc + reward), None

    (_, _, total_reward), _ = jax.lax.scan(body, (th, dth, total_reward), torques_2d)
    return total_reward


def task_rollout(
    actions: jax.Array,
    *,
    task: TaskKind,
    state: tuple[float, ...],
) -> jax.Array:
    """Dispatch differentiable rollout for ``pendulum``, ``mountain_car``, or ``reacher``."""
    if task == "pendulum":
        return pendulum_rollout(actions, theta0=state[0], theta_dot0=state[1])
    if task == "mountain_car":
        return mountain_car_rollout(actions, pos0=state[0], vel0=state[1])
    if task == "reacher":
        return reacher_rollout(
            actions,
            th1_0=state[0],
            th2_0=state[1],
            target_x=state[2],
            target_y=state[3],
        )
    raise ValueError(f"Unknown task {task!r}")


def decode_torque(
    zone_activity: jax.Array,
    *,
    decoder: DecoderKind = "linear_spatial",
    grid_x: int = 4,
    action_dim: int = 1,
    max_torque: float = 2.0,
) -> jax.Array:
    """Decode ``(H, grid_x * grid_y)`` zone activity into 1-D or 2-D continuous action.

    Uses spatial push-pull readouts across the ``4 x 4`` spatial grid:
    - Axis 0 (``x``): right half minus left half.
    - Axis 1 (``y``, when ``action_dim == 2``): top half minus bottom half.
    """
    n_channels = zone_activity.shape[-1]
    grid_y = max(1, n_channels // grid_x)
    # SpatialPartition.from_grid orders zones row-major (iy * grid_x + ix)
    reshaped = zone_activity.reshape(zone_activity.shape[0], grid_y, grid_x)
    half_x = max(1, grid_x // 2)
    diff_x = jnp.mean(reshaped[:, :, half_x:], axis=(1, 2)) - jnp.mean(
        reshaped[:, :, :half_x], axis=(1, 2)
    )
    if action_dim == 2:
        half_y = max(1, grid_y // 2)
        diff_y = jnp.mean(reshaped[:, half_y:, :], axis=(1, 2)) - jnp.mean(
            reshaped[:, :half_y, :], axis=(1, 2)
        )
        diff = jnp.stack([diff_x, diff_y], axis=-1)
    else:
        diff = diff_x

    if decoder == "linear_spatial":
        return 2.0 * diff
    if decoder == "nonlinear_tanh":
        return max_torque * jnp.tanh(3.0 * diff)
    raise ValueError(f"Unknown decoder {decoder!r}")


def spatial_project_jax(
    u: jax.Array,
    site_xy: jax.Array,
    bounds: tuple[float, float, float, float],
    *,
    scale: float = 1.0,
) -> jax.Array:
    """Differentiably project ``(H, n_sites)`` drive onto ``(H, 3)`` ``(x, y, amp)``."""
    x_lo, x_hi, y_lo, y_hi = bounds
    u_pos = jnp.where(u >= 0.0, u, 0.0)
    total = jnp.sum(u_pos, axis=-1)
    safe_total = jnp.maximum(total, 1e-6)
    weights = u_pos / safe_total[:, None]
    xy = weights @ site_xy
    x_norm = (xy[:, 0] - x_lo) / max(x_hi - x_lo, 1e-6) * 2.0 - 1.0
    y_norm = (xy[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6) * 2.0 - 1.0
    gate = total / (total + 1e-4)
    return jnp.stack(
        [x_norm * gate, y_norm * gate, total / max(scale, 1e-6)],
        axis=-1,
    )


def gradient_alignment_metrics(
    g_surr: np.ndarray,
    g_true: np.ndarray,
    *,
    j_base: float,
    j_surr_step: float,
    j_oracle_step: float,
) -> dict[str, float | None]:
    gs = np.asarray(g_surr, dtype=np.float64).ravel()
    gt = np.asarray(g_true, dtype=np.float64).ravel()
    ns = float(np.linalg.norm(gs))
    nt = float(np.linalg.norm(gt))
    if ns <= 1e-12 or nt <= 1e-12:
        cosine = 0.0
        sign_agree = 0.5
    else:
        cosine = float(np.dot(gs, gt) / (ns * nt))
        active = np.abs(gt) > 1e-12
        sign_agree = (
            float(np.mean(np.sign(gs[active]) == np.sign(gt[active])))
            if np.any(active)
            else 0.5
        )
    oracle_gain = float(j_oracle_step - j_base)
    surr_gain = float(j_surr_step - j_base)
    transfer: float | None = (
        round(float(np.clip(surr_gain / oracle_gain, -2.0, 2.0)), 4)
        if oracle_gain > 1e-9
        else None
    )
    return {
        "grad_cosine": round(cosine, 4),
        "sign_agreement": round(sign_agree, 4),
        "one_step_transfer": transfer,
        "grad_norm_surr": round(ns, 6),
        "grad_norm_true": round(nt, 6),
    }


def run_gradient_alignment_benchmark(
    *,
    models: Sequence[str] = (
        "null",
        "stimulus_glm",
        "coupled_glm",
        "s5",
        "pets_ensemble",
        "latent_ode",
        "stndt",
    ),
    tasks: Sequence[TaskKind] = ("pendulum", "mountain_car", "reacher"),
    decoders: Sequence[DecoderKind] = ("linear_spatial", "nonlinear_tanh"),
    total_cells: int = 80,
    logged_duration: int = 30000,
    bin_size: int = 10,
    context: int = 10,
    horizon: int = 5,
    steps: int = 150,
    learning_rate: float = 1e-2,
    step_size: float = 0.15,
    seed: int = 42,
    output_path: str | Path | None = None,
    jacobian_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the control benchmark, or save local derivatives for offline comparisons."""
    if jacobian_dir is not None and output_path is not None:
        raise ValueError("Choose either jacobian_dir or the control report output_path")
    os.environ.setdefault("LIVN_BACKEND", "diffrax")
    import livn
    from livn.backend import backend
    from livn.env import Env
    from livn.io import MEA, ComposedIO, SpatialPartition
    from livn.system import Monolayer

    if backend() != "diffrax":
        raise RuntimeError(
            f"run_gradient_alignment_benchmark requires LIVN_BACKEND=diffrax, got {backend()!r}"
        )

    t_start = time.perf_counter()
    system: Any = Monolayer(total_cells=total_cells, seed=seed)
    xyz = np.asarray(system.neuron_coordinates, dtype=np.float64)[:, 1:]
    gids = np.asarray(system.neuron_coordinates, dtype=np.int64)[:, 0]
    x_lo, x_hi = float(xyz[:, 0].min()), float(xyz[:, 0].max())
    y_lo, y_hi = float(xyz[:, 1].min()), float(xyz[:, 1].max())
    bounds = (x_lo, x_hi, y_lo, y_hi)

    x1, x2 = x_lo + 0.3 * (x_hi - x_lo), x_lo + 0.7 * (x_hi - x_lo)
    y1, y2 = y_lo + 0.3 * (y_hi - y_lo), y_lo + 0.7 * (y_hi - y_lo)
    site_coords = np.array(
        [
            [0, x1, y1, 5.0],
            [1, x2, y1, 5.0],
            [2, x1, y2, 5.0],
            [3, x2, y2, 5.0],  # held-out spatial OOD site
        ],
        dtype=np.float64,
    )
    site_xy = jnp.asarray(site_coords[:, 1:3], dtype=jnp.float32)

    grid_x, grid_y = 4, 4
    partition = SpatialPartition.from_grid(gids, xyz, (grid_x, grid_y))
    n_zones = grid_x * grid_y

    zone_mat_np = np.zeros((n_zones, len(gids)), dtype=np.float32)
    gid_to_pos = {int(g): i for i, g in enumerate(gids)}
    for z_idx, z_gids in partition.gids_by_group.items():
        if len(z_gids) == 0:
            continue
        for g in z_gids:
            pos = gid_to_pos.get(int(g))
            if pos is not None:
                zone_mat_np[int(z_idx), pos] = 1.0 / len(z_gids)
    zone_mat = jnp.asarray(zone_mat_np, dtype=jnp.float32)

    stim_mea = MEA(site_coords, input_radius=550.0)
    io = ComposedIO(inputs=stim_mea, outputs=system.default_io())
    env = Env(system, io=io).init()
    env.apply_model_defaults()
    env = env.record_spikes().record_voltage()
    sim_dt = 0.1
    steps_per_bin = round(bin_size / sim_dt)
    _ = env.cell_stimulus(jnp.zeros((1, 4), dtype=jnp.float32), dt=sim_dt)

    layout_run = env.run(1.0, dt=sim_dt)
    v_sections = getattr(layout_run, "voltage_sections", None)
    v_ids = np.asarray(getattr(layout_run, "voltage_ids", gids), dtype=np.int64)
    if v_sections is not None:
        soma_rows = np.where(np.asarray(v_sections) == "soma")[0]
    else:
        soma_rows = np.arange(len(gids), dtype=np.int64)
    soma_gids = v_ids[soma_rows]
    soma_rows_j = jnp.asarray(soma_rows, dtype=jnp.int32)
    zone_mat_aligned = np.zeros((n_zones, len(soma_gids)), dtype=np.float32)
    gid_to_soma_col = {int(g): i for i, g in enumerate(soma_gids)}
    for z_idx, z_gids in partition.gids_by_group.items():
        if len(z_gids) == 0:
            continue
        for g in z_gids:
            col = gid_to_soma_col.get(int(g))
            if col is not None:
                zone_mat_aligned[int(z_idx), col] = 1.0 / len(z_gids)
    zone_mat = jnp.asarray(zone_mat_aligned, dtype=jnp.float32)

    def _run_zone_activity(
        u_bins: jax.Array, *, y0: Any = None
    ) -> tuple[jax.Array, Any]:
        u_sim = jnp.repeat(u_bins, steps_per_bin, axis=0)
        stim = env.cell_stimulus(u_sim, dt=sim_dt)
        run = env.run(int(u_bins.shape[0]) * bin_size, stim, dt=sim_dt, y0=y0)
        v_soma = run.voltage[soma_rows_j, :-1]
        n_bins = int(u_bins.shape[0])
        v_binned = v_soma[:, : n_bins * steps_per_bin].reshape(
            len(soma_rows), n_bins, steps_per_bin
        )
        rate_proxy = 25.0 * jax.nn.sigmoid((v_binned + 25.0) / 4.0)
        cell_bins = jnp.mean(rate_proxy, axis=-1)
        return (zone_mat @ cell_bins).T, run.state

    # 1. Generate logged probing session (sites 0, 1, 2 only; site 3 unseen)
    rng = np.random.default_rng(seed)
    n_logged_bins = logged_duration // bin_size
    u_logged_np = np.zeros((n_logged_bins, 4), dtype=np.float32)
    b = 5
    while b + 3 < n_logged_bins:
        site = int(rng.choice((0, 1, 2)))
        amp = float(rng.choice((0.6, 1.0, 1.4)))
        width_bins = int(rng.choice((1, 2)))
        u_logged_np[b : b + width_bins, site] = amp
        b += 6

    i_train = int(0.65 * n_logged_bins)
    i_dev = int(0.80 * n_logged_bins)
    rate_prefix, y_probe = _run_zone_activity(jnp.asarray(u_logged_np[:i_dev]))
    rate_suffix, _ = _run_zone_activity(jnp.asarray(u_logged_np[i_dev:]), y0=y_probe)
    rate_logged = np.concatenate(
        [
            np.asarray(rate_prefix, dtype=np.float32),
            np.asarray(rate_suffix, dtype=np.float32),
        ],
        axis=0,
    )
    obs_logged = rng.poisson(np.maximum(rate_logged, 0.0)).astype(np.float32)
    act_logged = np.asarray(
        spatial_project_jax(jnp.asarray(u_logged_np), site_xy, bounds, scale=1.0),
        dtype=np.float32,
    )

    def _sim_zone_activity(u_bins: jax.Array) -> jax.Array:
        rates, _ = _run_zone_activity(u_bins, y0=y_probe)
        return rates

    sim_jit = eqx.filter_jit(_sim_zone_activity)

    train_obs, train_act = obs_logged[:i_train], act_logged[:i_train]
    dev_obs, dev_act = obs_logged[i_train:i_dev], act_logged[i_train:i_dev]
    test_obs, test_act = obs_logged[i_dev:], act_logged[i_dev:]

    train_batch = ForecastBatch.from_arrays(
        train_obs, train_act, context=context, horizon=horizon, stride=1
    )
    dev_batch = ForecastBatch.from_arrays(
        dev_obs, dev_act, context=context, horizon=horizon, stride=1
    )
    test_batch = ForecastBatch.from_arrays(
        test_obs, test_act, context=context, horizon=horizon, stride=1
    )

    # 2. Define ID (sites 0, 1, 2 only; site 3 strictly 0) and Spatial OOD (site 3) probes
    probe_specs: list[tuple[str, str, np.ndarray]] = []
    for site in (0, 1, 2):
        u_p = np.zeros((horizon, 4), dtype=np.float32)
        u_p[:, :3] = 0.05
        u_p[1:3, site] = 1.0
        probe_specs.append((f"id_site_{site}", "id", u_p))
    for amp_idx, amp in enumerate((0.8, 1.2, 1.6)):
        u_p = np.full((horizon, 4), 0.05, dtype=np.float32)
        u_p[1:3, 3] = amp
        probe_specs.append((f"ood_site3_a{amp_idx}", "ood_site", u_p))

    probe_history = History(
        jnp.asarray(obs_logged[i_dev - context : i_dev], dtype=jnp.float32),
        jnp.asarray(act_logged[i_dev - context : i_dev], dtype=jnp.float32),
    )

    # 3. Precompute exact ground-truth gradients via reverse-mode VJP
    @eqx.filter_jit
    def _sim_vjp_batch(u_j: jax.Array, dys: jax.Array) -> jax.Array:
        _, pullback = jax.vjp(_sim_zone_activity, u_j)
        return jax.vmap(lambda dy: pullback(dy)[0])(dys)

    # In derivative-only mode, save_derivatives evaluates the responses instead.
    control_probes = probe_specs if jacobian_dir is None else []
    sim_y_cache: dict[str, jax.Array] = {
        pname: sim_jit(jnp.asarray(u_np)) for pname, _cond, u_np in control_probes
    }
    task_eval_fns: dict[tuple[str, str, int], Any] = {}
    task_vg_fns: dict[tuple[str, str, int], Any] = {}
    task_keys_ordered: list[tuple[str, str, int]] = []
    for task in tasks:
        act_dim = TASK_ACTION_DIM[task]
        for dec in decoders:
            for s_idx, st in enumerate(TASK_STATES[task]):

                def _task_from_y(y_in, _t=task, _d=dec, _ad=act_dim, _st=st):
                    act_out = decode_torque(
                        y_in, decoder=_d, grid_x=grid_x, action_dim=_ad
                    )
                    return task_rollout(act_out, task=_t, state=_st)

                tk = (task, dec, s_idx)
                task_eval_fns[tk] = jax.jit(_task_from_y)
                task_vg_fns[tk] = jax.jit(jax.value_and_grad(_task_from_y))
                task_keys_ordered.append(tk)

    gt_cache: dict[
        tuple[str, str, int, str], tuple[float, np.ndarray, float, float]
    ] = {}

    def save_derivatives(directory: Path, name, predict, pullback):
        # Rows index time x zone, columns time x stimulation site. Using a basis
        # lets all subsequent comparisons reuse exactly the same derivatives.
        directory.mkdir(parents=True, exist_ok=True)
        basis = jnp.eye(horizon * n_zones, dtype=jnp.float32).reshape(
            -1, horizon, n_zones
        )
        arrays = {}
        for pname, _, u_np in probe_specs:
            u = jnp.asarray(u_np)
            y = predict(u)
            arrays[pname + "_response"] = np.asarray(y)
            arrays[pname + "_jacobian"] = np.asarray(pullback(u, basis)).reshape(
                y.size, u.size
            )
            arrays[pname + "_sensitivity"] = np.stack(
                [np.asarray(task_vg_fns[tk](y)[1]).ravel() for tk in task_keys_ordered]
            )
        np.savez_compressed(directory / f"{name}.npz", allow_pickle=False, **arrays)

    if jacobian_dir is not None:
        save_derivatives(Path(jacobian_dir), "simulator", sim_jit, _sim_vjp_batch)
    for pname, _cond, u_np in control_probes:
        u_j = jnp.asarray(u_np)
        y_base = sim_y_cache[pname]
        j_bases: list[float] = []
        dys_list: list[jax.Array] = []
        for tk in task_keys_ordered:
            jb, dy = task_vg_fns[tk](y_base)
            j_bases.append(float(jb))
            dys_list.append(dy)
        g_trues = np.asarray(
            _sim_vjp_batch(u_j, jnp.stack(dys_list, axis=0)), dtype=np.float64
        )
        for idx_k, tk in enumerate(task_keys_ordered):
            g_true = g_trues[idx_k]
            j_base = j_bases[idx_k]
            gnorm = float(np.linalg.norm(g_true))
            eff_step = float(step_size)
            j_oracle = j_base
            if gnorm > 1e-12:
                unit_gt = jnp.asarray(g_true / gnorm, dtype=jnp.float32)
                for scale in (1.0, 0.5, 0.25, 0.1):
                    cand_step = float(step_size) * scale
                    u_oracle = jnp.clip(u_j + cand_step * unit_gt, 0.0, 3.0)
                    j_cand = float(task_eval_fns[tk](sim_jit(u_oracle)))
                    if j_cand - j_base > 1e-9:
                        eff_step = cand_step
                        j_oracle = j_cand
                        break
                    if scale == 1.0:
                        j_oracle = j_cand
            gt_cache[(*tk, pname)] = (j_base, g_true, j_oracle, eff_step)

    # 4. Fit all surrogates and score Forward NLL + 3-task multi-state Gradient Alignment
    from benchmarks.worlds.eval import _model_seed

    master_key = jax.random.key(seed)
    model_results: dict[str, Any] = {}
    for mname in models:
        init_key, fit_key = jax.random.split(
            jax.random.fold_in(master_key, _model_seed(mname)), 2
        )
        model = surrogates.make(
            mname,
            n_zones,
            3,
            context=context,
            train_obs=train_obs,
            key=init_key,
        )
        t0 = time.perf_counter()
        if mname != "null":
            fit_res = fit_model(
                model,
                train_batch,
                val_batch=dev_batch,
                eval_every=max(10, steps // 4),
                steps=steps,
                learning_rate=learning_rate,
                key=fit_key,
            )
            model = fit_res.model
        t_fit = time.perf_counter() - t0

        test_scores = jax.vmap(lambda h, a, y, m=model: score_model(m, h, a, y))(
            test_batch.history, test_batch.actions, test_batch.observations
        )
        test_nll = float(-jnp.mean(test_scores) / (horizon * n_zones))

        # Compute surrogate prediction & Jacobian dy_surr/du once per probe (reverse-mode for LatentODE diffrax compat)
        def _surr_y(u_in, _m=model):
            a_in = spatial_project_jax(u_in, site_xy, bounds, scale=1.0)
            return _m.predict(probe_history, a_in).mean

        @eqx.filter_jit
        def _surr_vjp_batch(u_j: jax.Array, dys: jax.Array, _fn=_surr_y) -> jax.Array:
            _, pullback = jax.vjp(_fn, u_j)
            return jax.vmap(lambda dy: pullback(dy)[0])(dys)

        surr_y_jit = eqx.filter_jit(_surr_y)
        if jacobian_dir is not None:
            save_derivatives(Path(jacobian_dir), mname, surr_y_jit, _surr_vjp_batch)
            model_results[mname] = {
                "fit_s": round(t_fit, 2),
                "forward_nll": round(test_nll, 5),
            }
            continue
        surr_g_cache: dict[tuple[str, str, int, str], np.ndarray] = {}
        for pname, _cond, u_np in probe_specs:
            u_j = jnp.asarray(u_np)
            ys_base = surr_y_jit(u_j)
            dys_s = jnp.stack(
                [task_vg_fns[tk](ys_base)[1] for tk in task_keys_ordered], axis=0
            )
            g_surrs = np.asarray(_surr_vjp_batch(u_j, dys_s), dtype=np.float64)
            for idx_k, tk in enumerate(task_keys_ordered):
                surr_g_cache[(*tk, pname)] = g_surrs[idx_k]

        per_task: dict[str, Any] = {}
        for task in tasks:
            per_decoder: dict[str, Any] = {}
            for dec in decoders:
                cond_buckets: dict[str, list[dict[str, float | None]]] = {
                    "id": [],
                    "ood_site": [],
                }
                for s_idx in range(len(TASK_STATES[task])):
                    tk = (task, dec, s_idx)
                    for pname, cond, u_np in probe_specs:
                        g_surr = surr_g_cache[(*tk, pname)]
                        j_base, g_true, j_oracle, eff_step = gt_cache[(*tk, pname)]
                        ns = float(np.linalg.norm(g_surr))
                        if ns > 1e-12:
                            u_step = jnp.clip(
                                jnp.asarray(u_np)
                                + eff_step
                                * jnp.asarray(g_surr / ns, dtype=jnp.float32),
                                0.0,
                                3.0,
                            )
                            j_surr_step = float(task_eval_fns[tk](sim_jit(u_step)))
                        else:
                            j_surr_step = j_base
                        cond_buckets[cond].append(
                            gradient_alignment_metrics(
                                g_surr,
                                g_true,
                                j_base=j_base,
                                j_surr_step=j_surr_step,
                                j_oracle_step=j_oracle,
                            )
                        )

                def _agg(rows: list[dict[str, float | None]]) -> dict[str, Any]:
                    valid_t = [
                        float(r["one_step_transfer"])
                        for r in rows
                        if r["one_step_transfer"] is not None
                    ]
                    return {
                        "grad_cosine": round(
                            float(
                                np.mean([float(r["grad_cosine"] or 0.0) for r in rows])
                            ),
                            4,
                        ),
                        "sign_agreement": round(
                            float(
                                np.mean(
                                    [float(r["sign_agreement"] or 0.0) for r in rows]
                                )
                            ),
                            4,
                        ),
                        "one_step_transfer": (
                            round(float(np.mean(valid_t)), 4) if valid_t else None
                        ),
                        "n_valid_transfer": len(valid_t),
                        "n_probes": len(rows),
                    }

                all_rows = cond_buckets["id"] + cond_buckets["ood_site"]
                per_decoder[dec] = {
                    "overall": _agg(all_rows),
                    "id": _agg(cond_buckets["id"]),
                    "ood_site": _agg(cond_buckets["ood_site"]),
                }
            per_task[task] = per_decoder

        model_results[mname] = {
            "fit_s": round(t_fit, 2),
            "forward_nll": round(test_nll, 5),
            "tasks": per_task,
        }

    report = {
        "livn_version": livn.__version__,
        "backend": "diffrax",
        "tasks": list(tasks),
        "n_states_per_task": {t: len(TASK_STATES[t]) for t in tasks},
        "n_probes": len(probe_specs),
        "total_cells": total_cells,
        "logged_duration": logged_duration,
        "bin_size": bin_size,
        "horizon": horizon,
        "decoders": list(decoders),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "models": model_results,
    }
    if jacobian_dir is not None:
        report.update(
            seed=seed,
            steps=steps,
            context=context,
            learning_rate=learning_rate,
            stimuli={
                name: {"split": cond, "input": u.tolist()}
                for name, cond, u in probe_specs
            },
            task_keys=task_keys_ordered,
        )
        output_path = Path(jacobian_dir) / "manifest.json"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    return report


__all__ = [
    "TASK_ACTION_DIM",
    "TASK_STATES",
    "decode_torque",
    "gradient_alignment_metrics",
    "mountain_car_rollout",
    "pendulum_rollout",
    "reacher_rollout",
    "run_gradient_alignment_benchmark",
    "spatial_project_jax",
    "task_rollout",
]
