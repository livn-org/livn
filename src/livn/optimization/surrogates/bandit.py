"""Disjoint LinUCB with explicit delayed-feedback accounting.

Based on Li et al. (2010) https://arxiv.org/abs/1003.0146
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Decision:
    token: int
    action_index: int


@dataclass
class LinUCB:
    n_actions: int
    n_features: int
    alpha: float = 1.0
    ridge: float = 1.0
    matrices: np.ndarray = field(init=False, repr=False)
    vectors: np.ndarray = field(init=False, repr=False)
    pending: dict = field(default_factory=dict, init=False, repr=False)
    decisions: int = field(default=0, init=False)
    updates: int = field(default=0, init=False)

    def __post_init__(self):
        if (
            self.n_actions < 1
            or self.n_features < 1
            or self.ridge <= 0
            or self.alpha < 0
        ):
            raise ValueError("Invalid LinUCB dimensions or hyperparameters")
        self.matrices = np.broadcast_to(
            self.ridge * np.eye(self.n_features),
            (self.n_actions, self.n_features, self.n_features),
        ).copy()
        self.vectors = np.zeros((self.n_actions, self.n_features))

    def select(self, features, eligible=None):
        features = np.asarray(features, dtype=float)
        if features.shape != (self.n_actions, self.n_features):
            raise ValueError("Expected one feature row per action")
        if not np.isfinite(features).all():
            raise ValueError("Features must be finite")
        if eligible is None:
            eligible = np.ones(self.n_actions, dtype=bool)
        eligible = np.asarray(eligible, dtype=bool)
        if eligible.shape != (self.n_actions,) or not eligible.any():
            raise ValueError("At least one action must be eligible")
        solved = np.linalg.solve(self.matrices, features[..., None])[..., 0]
        theta = np.linalg.solve(self.matrices, self.vectors[..., None])[..., 0]
        scores = np.sum(features * theta, axis=-1) + self.alpha * np.sqrt(
            np.maximum(np.sum(features * solved, axis=-1), 0.0)
        )
        index = int(np.argmax(np.where(eligible, scores, -np.inf)))
        token = self.decisions
        self.pending[token] = (index, features[index].copy())
        self.decisions += 1
        return Decision(token, index)

    def update(self, token, reward):
        if token not in self.pending:
            raise ValueError("Unknown or already consumed decision token")
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")
        index, features = self.pending.pop(token)
        self.matrices[index] += np.outer(features, features)
        self.vectors[index] += float(reward) * features
        self.updates += 1

    @classmethod
    def make(
        cls,
        n_channels: int,
        n_actions: int = 1,
        *,
        context: int = 10,
        train_obs=None,
        observation_kind: str = "count",
        key=None,
        **kwargs,
    ):
        del context, train_obs, observation_kind, key
        n_features = int(kwargs.pop("n_features", n_channels))
        return cls(n_actions=int(n_actions), n_features=n_features, **kwargs)
