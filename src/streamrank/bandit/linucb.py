"""ε-greedy LinUCB over policy presets (plan §6.2, amendment A4).

LinUCB per arm: θ̂_a = A_a⁻¹ b_a; UCB score = θ̂_aᵀx + α·sqrt(xᵀ A_a⁻¹ x).
Updates use forgetting factor γ (non-stationarity, O(1) memory):
A_a ← γ·A_a + x xᵀ + (1-γ)·I,  b_a ← γ·b_a + r·x.

The ε-greedy wrapper is NOT decoration — pure LinUCB's argmax is deterministic, which
makes logged propensities degenerate and IPS/DR undefined. With ε:
p(a|x) = ε/K + (1-ε)·1[a = argmax], logged with every decision. This single field is
what makes the entire Phase 4 OPE valid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class EpsGreedyLinUCB:
    def __init__(self, arms: list[str], d: int, alpha: float = 1.0,
                 gamma: float = 0.999, epsilon: float = 0.1, seed: int = 42):
        self.arms = arms
        self.k = len(arms)
        self.d = d
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.A = np.stack([np.eye(d) for _ in arms])          # (K, d, d)
        self.b = np.zeros((self.k, d))

    def greedy_arm(self, x: np.ndarray) -> int:
        scores = np.empty(self.k)
        for a in range(self.k):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            scores[a] = theta @ x + self.alpha * np.sqrt(max(x @ A_inv @ x, 0.0))
        return int(np.argmax(scores))

    def select(self, x: np.ndarray) -> tuple[int, float]:
        """Returns (arm, propensity of that arm under the current policy)."""
        best = self.greedy_arm(x)
        if self.rng.random() < self.epsilon:
            arm = int(self.rng.integers(self.k))
        else:
            arm = best
        prop = self.propensity(arm, best)
        return arm, prop

    def propensity(self, arm: int, greedy: int) -> float:
        return self.epsilon / self.k + (1.0 - self.epsilon) * float(arm == greedy)

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        g = self.gamma
        self.A[arm] = g * self.A[arm] + np.outer(x, x) + (1 - g) * np.eye(self.d)
        self.b[arm] = g * self.b[arm] + reward * x

    # ---- persistence (serving loads a frozen policy) ----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, A=self.A, b=self.b)
        meta = {"arms": self.arms, "alpha": self.alpha, "gamma": self.gamma,
                "epsilon": self.epsilon, "d": self.d}
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> EpsGreedyLinUCB:
        meta = json.loads(path.with_suffix(".json").read_text())
        obj = cls(meta["arms"], meta["d"], meta["alpha"], meta["gamma"], meta["epsilon"])
        data = np.load(str(path) if str(path).endswith(".npz") else f"{path}.npz")
        obj.A, obj.b = data["A"], data["b"]
        return obj
