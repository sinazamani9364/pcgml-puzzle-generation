"""Difficulty model: P(a human team finds the group) from group features, plus T1-T4 tiers.

Logistic regression on standardized features (proposal: switch to boosted trees only if they
beat it by > 0.02 validation AUC; scripts/train_difficulty.py checks). Saved as plain JSON
(medians for imputation, means/stds, coefficients, tier cut points) so scoring needs only numpy.

Tiers are quartiles of predicted find probability over OCW train groups:
T1 = most likely found (easiest) ... T4 = least likely (hardest).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DifficultyModel:
    features: list[str]
    median: list[float]
    mean: list[float]
    std: list[float]
    coef: list[float]
    intercept: float
    C: float = 1.0
    cuts: list[float] = field(default_factory=list)  # 3 descending probabilities: T1 | T2 | T3 | T4

    def matrix(self, rows: list[dict]) -> np.ndarray:
        X = np.array([[r.get(f, np.nan) for f in self.features] for r in rows], dtype=float)
        X = np.where(np.isnan(X), np.array(self.median), X)
        return (X - np.array(self.mean)) / np.array(self.std)

    def predict(self, rows: list[dict]) -> np.ndarray:
        z = self.matrix(rows) @ np.array(self.coef) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def tier(self, p: float) -> int:
        """1 (easiest) .. 4 (hardest)."""
        return 1 + sum(bool(p < c) for c in self.cuts)

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "DifficultyModel":
        return cls(**json.loads(Path(path).read_text()))


def fit(rows: list[dict], y: list[int], features: list[str], C: float = 1.0) -> DifficultyModel:
    from sklearn.linear_model import LogisticRegression

    X = np.array([[r.get(f, np.nan) for f in features] for r in rows], dtype=float)
    median = np.nanmedian(X, axis=0)
    median = np.where(np.isnan(median), 0.0, median)
    X = np.where(np.isnan(X), median, X)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    clf = LogisticRegression(C=C, max_iter=5000).fit((X - mean) / std, y)
    return DifficultyModel(
        features=list(features),
        median=median.tolist(),
        mean=mean.tolist(),
        std=std.tolist(),
        coef=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
        C=C,
    )


def set_tier_cuts(model: DifficultyModel, rows: list[dict]) -> None:
    """Cut points at the 75th/50th/25th percentiles of predicted p (T1 = top quarter)."""
    p = model.predict(rows)
    model.cuts = [float(np.quantile(p, q)) for q in (0.75, 0.5, 0.25)]
