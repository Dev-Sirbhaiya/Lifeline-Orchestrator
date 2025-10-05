"""
Fusion arbiters for combining agent probabilities.

Includes:
  - FusionArbiter: simple weighted average by agent performance.
  - StackingFusionArbiter: learned meta-classifier on agent probabilities
    with adaptive CV folds to avoid crashes on small/imbalanced splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegressionCV
from sklearn.calibration import CalibratedClassifierCV


# ---------------------------
# Helpers
# ---------------------------
def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise normalized entropy for probability matrix p (n, C)."""
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])


def _disagreement(*probas: np.ndarray) -> np.ndarray:
    """
    Agent-disagreement score per row:
      1 - (fraction of agents agreeing on argmax).
    """
    if len(probas) == 0:
        return np.zeros((0,), dtype=np.float32)
    preds = [np.argmax(p, axis=1) for p in probas]
    preds = np.stack(preds, axis=0)   # (A, n)
    agree = []
    for i in range(preds.shape[1]):
        vals, counts = np.unique(preds[:, i], return_counts=True)
        agree.append(counts.max() / preds.shape[0])
    return 1.0 - np.array(agree, dtype=np.float32)


def _stack_features(agent_probas: Dict[str, np.ndarray],
                    agent_weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """
    Build meta features from agent probability outputs.

    Columns:
    - concatenated probabilities for each agent (A * C)
    - each agent's max probability (A)
    - each agent's entropy (A)
    - global disagreement score (1)

    If agent_weights is provided (name -> scalar), the raw probas are
    multiplied by their weight to bias the meta-learner towards stronger agents.
    """
    names = sorted(agent_probas.keys())
    P: List[np.ndarray] = [agent_probas[k] for k in names]  # list of (n, C)
    n, C = P[0].shape
    for p in P:
        if p.shape != (n, C):
            raise ValueError(f"All agent probas must be (n,{C}). Got {p.shape}")

    # Optional weighting of raw probs to reflect strength
    if agent_weights:
        raw_list = []
        for k, p in zip(names, P):
            w = float(agent_weights.get(k, 1.0))
            raw_list.append(p * w)
        raw = np.concatenate(raw_list, axis=1)  # (n, A*C)
    else:
        raw = np.concatenate(P, axis=1)         # (n, A*C)

    maxp = np.concatenate([p.max(axis=1, keepdims=True) for p in P], axis=1)   # (n, A)
    ent  = np.concatenate([_entropy(p)[:, None] for p in P], axis=1)           # (n, A)
    dis  = _disagreement(*P)[:, None]                                          # (n, 1)
    Xs = np.concatenate([raw, maxp, ent, dis], axis=1)
    return Xs.astype(np.float32)


# ---------------------------
# Weighted fusion (baseline)
# ---------------------------
class FusionArbiter:
    """
    Weighted fusion:
      - fit_weights(perf_dict)
      - fuse_proba(proba_dict) -> (fused, uncertainty, disagreement)

    Weights are proportional to each agent's balanced_accuracy (fallback=1.0).
    """
    def __init__(self):
        self.weights: Optional[np.ndarray] = None
        self.names: Optional[List[str]] = None

    def fit_weights(self, perf: Dict[str, Dict[str, float]]):
        ws, names = [], []
        for k, v in perf.items():
            names.append(k)
            ws.append(float(v.get("balanced_accuracy", 1.0)))
        ws = np.array(ws, dtype=np.float32)
        ws = ws / (ws.sum() + 1e-12)
        self.names = names
        self.weights = ws

    def fuse_proba(self, proba: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.weights is not None and self.names is not None, "Call fit_weights first."
        mats = [proba[n] for n in self.names]  # [(n, C), ...]
        stacked = np.stack(mats, axis=0)       # (A, n, C)
        w = self.weights[:, None, None]        # (A, 1, 1)
        fused = (stacked * w).sum(axis=0)      # (n, C)
        fused = fused / fused.sum(axis=1, keepdims=True)

        unc = _entropy(fused)
        dis = _disagreement(*mats)
        return fused, unc, dis


# ---------------------------
# Learned stacking fusion
# ---------------------------
@dataclass
class StackingFusionArbiter:
    """
    A stacking/meta-learner for multi-class fusion.

    - Trains a multinomial LogisticRegressionCV on agent probabilities.
    - Calibrates it to produce well-formed probabilities.
    - Adapts CV folds to min class count to avoid "inhomogeneous shape" errors.

    Usage:
        stacker = StackingFusionArbiter()
        stacker.fit(P_val, y_val, perf=agent_metrics)   # perf optional
        proba  = stacker.predict_proba(P_test)
        unc    = StackingFusionArbiter.entropy(proba)
        dis    = StackingFusionArbiter.disagreement(P_test)
    """
    n_splits: int = 5
    random_state: int = 42
    C_grid: Optional[np.ndarray] = None
    use_handcrafted_feats: bool = True  # retained for API symmetry

    def __post_init__(self):
        if self.C_grid is None:
            self.C_grid = np.logspace(-3, 2, 10)
        self._clf: Optional[LogisticRegressionCV] = None
        self._cal: Optional[CalibratedClassifierCV] = None
        self._agent_weights: Optional[Dict[str, float]] = None

    def fit(self,
            agent_val_probas: Dict[str, np.ndarray],
            y_val: np.ndarray,
            perf: Optional[Dict[str, Dict[str, float]]] = None):
        """
        Fit on validation probabilities and labels.
        agent_val_probas: dict name -> (n, C)
        y_val: (n,) integer labels 0..2
        perf (optional): agent metrics to weight raw probas (e.g., by balanced_accuracy)
        """
        # Optional agent weighting
        if perf:
            self._agent_weights = {k: float(v.get("balanced_accuracy", 1.0)) for k, v in perf.items()}
        else:
            self._agent_weights = None

        Xs = _stack_features(agent_val_probas, agent_weights=self._agent_weights)

        # Ensure folds ≤ smallest class count (and at least 2)
        binc = np.bincount(y_val)
        min_class = int(binc.min()) if binc.size > 0 else 2
        n_splits = max(2, min(self.n_splits, min_class))

        base = LogisticRegressionCV(
            Cs=self.C_grid,
            cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state),
            multi_class="multinomial",
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            refit=True,
            n_jobs=None,
        )
        base.fit(Xs, y_val)

        self._clf = base
        self._cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
        self._cal.fit(Xs, y_val)
        return self

    def predict_proba(self, agent_probas: Dict[str, np.ndarray]) -> np.ndarray:
        if self._cal is None:
            raise RuntimeError("StackingFusionArbiter not fitted. Call .fit() first.")
        Xs = _stack_features(agent_probas, agent_weights=self._agent_weights)
        return self._cal.predict_proba(Xs)

    def predict(self, agent_probas: Dict[str, np.ndarray]) -> np.ndarray:
        return np.argmax(self.predict_proba(agent_probas), axis=1)

    # Static helpers for UI calls
    @staticmethod
    def entropy(p: np.ndarray) -> np.ndarray:
        return _entropy(p)

    @staticmethod
    def disagreement(agent_probas: Dict[str, np.ndarray]) -> np.ndarray:
        mats = [agent_probas[k] for k in sorted(agent_probas.keys())]
        return _disagreement(*mats)
