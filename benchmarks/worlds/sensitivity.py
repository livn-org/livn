from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def random_directions(size: int, count: int, seed: int) -> np.ndarray:
    """Sample unit vectors uniformly on the sphere in activity space."""
    if min(size, count) < 1:
        raise ValueError("The dimension and number of probes must be positive")
    directions = np.random.default_rng(seed).standard_normal((count, size))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def compare_gradients(
    simulator: np.ndarray,
    surrogate: np.ndarray,
    sensitivity: np.ndarray,
    predicted_sensitivity: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compare rows of v @ J. Each Jacobian is outputs by stimulus coordinates."""
    if simulator.shape != surrogate.shape or simulator.ndim != 2:
        raise ValueError("Expected matching output-by-input Jacobians")
    if sensitivity.ndim != 2 or sensitivity.shape[1] != simulator.shape[0]:
        raise ValueError("Expected one weight per output")
    if predicted_sensitivity is None:
        predicted_sensitivity = sensitivity
    if sensitivity.shape != predicted_sensitivity.shape:
        raise ValueError("Expected paired output directions")
    target = np.asarray(sensitivity, dtype=np.float64) @ simulator
    prediction = np.asarray(predicted_sensitivity, dtype=np.float64) @ surrogate
    if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
        raise ValueError("Non-finite stimulus gradient")
    nt = np.linalg.norm(target, axis=1)
    npred = np.linalg.norm(prediction, axis=1)
    valid = (nt > 1e-12) & (npred > 1e-12)
    cosine = np.full(len(target), np.nan)
    cosine[valid] = np.sum(target[valid] * prediction[valid], axis=1) / (
        nt[valid] * npred[valid]
    )
    active = np.abs(target) > 1e-12
    same = np.sign(target) == np.sign(prediction)
    agreement = np.full_like(cosine, np.nan)
    np.divide(
        (active & same).sum(axis=1),
        active.sum(axis=1),
        out=agreement,
        where=valid & active.any(axis=1),
    )
    return {
        "grad_cosine": cosine,
        "sign_agreement": agreement,
        "norm_simulator": nt,
        "norm_surrogate": npred,
    }


def _summary(metrics, index):
    cosine = metrics["grad_cosine"][index]
    valid = np.isfinite(cosine)
    signs = metrics["sign_agreement"][index]
    return {
        "n": len(cosine),
        "valid": int(valid.sum()),
        "grad_cosine": float(cosine[valid].mean()) if valid.any() else None,
        "sign_agreement": float(np.nanmean(signs))
        if np.isfinite(signs).any()
        else None,
        "zero_simulator": int((metrics["norm_simulator"][index] <= 1e-12).sum()),
        "zero_surrogate": int((metrics["norm_surrogate"][index] <= 1e-12).sum()),
    }


def score_jacobians(
    directory: Path, *, count: int = 1024, seed: int = 2027
) -> list[dict]:
    """Score a matched probe bank and every task, decoder and initial state."""
    manifest = json.loads((directory / "manifest.json").read_text())
    stimuli = manifest["stimuli"]
    tasks = manifest["task_keys"]
    with np.load(directory / "simulator.npz") as data:
        reference = dict(data)
    size = reference[next(iter(stimuli)) + "_response"].size
    probes = random_directions(size, count, seed)
    rows = []
    for name, fit in manifest["models"].items():
        with np.load(directory / f"{name}.npz") as data:
            for stimulus, info in stimuli.items():
                jac = reference[stimulus + "_jacobian"]
                pred = data[stimulus + "_jacobian"]
                v = reference[stimulus + "_sensitivity"]
                v_pred = data[stimulus + "_sensitivity"]
                if len(tasks) != len(v) or jac.shape != (size, np.size(info["input"])):
                    raise ValueError(f"Manifest does not match {stimulus}")
                common = {
                    "model": name,
                    "forward_nll": fit["forward_nll"],
                    "stimulus": stimulus,
                    "split": info["split"],
                }
                random_scores = compare_gradients(jac, pred, probes)
                rows.append(
                    {
                        **common,
                        "comparison": "random",
                        "task": "",
                        "decoder": "",
                        "state": "",
                        "probe_seed": seed,
                        **_summary(random_scores, slice(None)),
                    }
                )
                for label, weights in (("shared", None), ("end_to_end", v_pred)):
                    result = compare_gradients(jac, pred, v, weights)
                    for i, (task, decoder, state) in enumerate(tasks):
                        rows.append(
                            {
                                **common,
                                "comparison": label,
                                "task": task,
                                "decoder": decoder,
                                "state": state,
                                "probe_seed": "",
                                **_summary(result, slice(i, i + 1)),
                            }
                        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    rows = score_jacobians(args.directory, count=args.count, seed=args.seed)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
