"""Classical machine learning implemented from scratch with NumPy.

This module is part 4/8 of a small educational ML framework.  It contains
tree ensembles, linear models, kernel SVMs, nearest neighbours, naive Bayes,
PCA, k-means and Gaussian mixtures.  No scikit-learn (or any other ML library)
is used: every algorithm below is implemented directly on NumPy arrays.

Conventions
-----------
* ``X`` is a 2-D float array of shape ``(n_samples, n_features)``.
* ``y`` is a 1-D array.  Classifiers accept arbitrary hashable labels and
  expose them, sorted where possible, as ``classes_``.
* Estimators follow the familiar ``fit`` / ``predict`` shape and raise
  ``RuntimeError`` if used before fitting.
* All randomness flows through ``numpy.random.default_rng(random_state)`` so
  results are reproducible for a fixed seed.

The benchmark at the bottom of the module uses *synthetic* data only
(moons / circles / blobs / XOR / a noisy linear regression problem).  Its
numbers describe behaviour on those generated problems; they are not a claim
about performance on any real-world dataset.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "DecisionTreeClassifier", "DecisionTreeRegressor",
    "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "LogisticRegression", "LinearRegression", "Ridge",
    "SVMClassifier", "SVC", "LinearSVM",
    "KNeighborsClassifier", "KNeighborsRegressor",
    "GaussianNB", "MultinomialNB", "BernoulliNB",
    "PCA", "KMeans", "GaussianMixture", "StandardScaler",
    "make_moons", "make_circles", "make_blobs", "make_xor",
    "make_regression", "train_test_split",
    "accuracy_score", "r2_score", "mean_squared_error",
    "adjusted_rand_score", "confusion_matrix",
    "run_classical_benchmark",
]

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Validation / metric helpers
# --------------------------------------------------------------------------- #
def _as_2d_float(X: Any, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def _as_1d(y: Any, n: Optional[int] = None, name: str = "y") -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        arr = arr.ravel()
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} has length {arr.shape[0]}, expected {n}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _check_fitted(obj: Any, attrs: Sequence[str]) -> None:
    if not any(hasattr(obj, a) for a in attrs):
        raise RuntimeError(f"{type(obj).__name__} is not fitted yet; call fit() first")


def _encode_labels(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes, encoded = np.unique(y, return_inverse=True)
    return classes, encoded.astype(int)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -500.0, 500.0))
    return e / np.sum(e, axis=1, keepdims=True)


def _one_hot(encoded: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((encoded.shape[0], n_classes), dtype=float)
    out[np.arange(encoded.shape[0]), encoded] = 1.0
    return out


def accuracy_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred have different lengths")
    return float(np.mean(yt == yp))


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = _as_1d(y_true).astype(float)
    yp = _as_1d(y_pred).astype(float)
    return float(np.mean((yt - yp) ** 2))


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = _as_1d(y_true).astype(float)
    yp = _as_1d(y_pred).astype(float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= _EPS:
        return 1.0 if ss_res <= _EPS else 0.0
    return 1.0 - ss_res / ss_tot


def confusion_matrix(y_true: Sequence[Any], y_pred: Sequence[Any],
                     labels: Optional[Sequence[Any]] = None) -> np.ndarray:
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([yt, yp]))
    labels = list(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(yt, yp):
        if a in index and b in index:
            cm[index[a], index[b]] += 1
    return cm


def adjusted_rand_score(labels_true: Sequence[Any],
                        labels_pred: Sequence[Any]) -> float:
    """Adjusted Rand index (1 = identical partitions, ~0 = chance)."""
    lt, lp = _as_1d(labels_true), _as_1d(labels_pred)
    n = lt.shape[0]
    if n < 2:
        return 1.0
    contingency = confusion_matrix(lt, lp).astype(float)

    def comb2(v: np.ndarray) -> float:
        return float(np.sum(v * (v - 1.0) / 2.0))

    sum_comb = comb2(contingency.ravel())
    row_comb = comb2(np.sum(contingency, axis=1))
    col_comb = comb2(np.sum(contingency, axis=0))
    total = n * (n - 1.0) / 2.0
    expected = row_comb * col_comb / total if total else 0.0
    maximum = 0.5 * (row_comb + col_comb)
    if abs(maximum - expected) <= _EPS:
        return 1.0
    return float((sum_comb - expected) / (maximum - expected))


class StandardScaler:
    """Centre/scale features to zero mean and unit variance."""

    def fit(self, X: Any) -> "StandardScaler":
        X = _as_2d_float(X)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ <= _EPS] = 1.0
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["mean_"])
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("feature count mismatch")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: Any) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["mean_"])
        return _as_2d_float(X) * self.scale_ + self.mean_


# --------------------------------------------------------------------------- #
# Synthetic data generators (honestly labelled: these are generated data)
# --------------------------------------------------------------------------- #
def make_moons(n_samples: int = 400, noise: float = 0.2,
               random_state: Optional[int] = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0.0, np.pi, n_out)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    t_in = np.linspace(0.0, np.pi, n_in)
    inner = np.column_stack([1.0 - np.cos(t_in), 0.5 - np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(0.0, noise, size=X.shape)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_circles(n_samples: int = 400, noise: float = 0.08, factor: float = 0.45,
                 random_state: Optional[int] = 0) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < factor < 1.0:
        raise ValueError("factor must lie in (0, 1)")
    rng = np.random.default_rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0.0, 2.0 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0.0, 2.0 * np.pi, n_in, endpoint=False)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = factor * np.column_stack([np.cos(t_in), np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(0.0, noise, size=X.shape)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_blobs(n_samples: int = 450, centers: int = 3, n_features: int = 2,
               cluster_std: float = 1.0, center_box: tuple[float, float] = (-6.0, 6.0),
               random_state: Optional[int] = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    centre_pts = rng.uniform(center_box[0], center_box[1],
                              size=(centers, n_features))
    counts = np.full(centers, n_samples // centers, dtype=int)
    counts[: n_samples % centers] += 1
    blocks, labels = [], []
    for k, count in enumerate(counts):
        blocks.append(centre_pts[k] + rng.normal(0.0, cluster_std,
                                                  size=(count, n_features)))
        labels.append(np.full(count, k, dtype=int))
    X = np.vstack(blocks)
    y = np.concatenate(labels)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_xor(n_samples: int = 400, noise: float = 0.12,
             random_state: Optional[int] = 0) -> tuple[np.ndarray, np.ndarray]:
    """Four Gaussian corners; label is the XOR of the coordinate signs."""
    rng = np.random.default_rng(random_state)
    corners = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    corner_y = np.array([0, 1, 1, 0])
    idx = rng.integers(0, 4, size=n_samples)
    X = corners[idx] + rng.normal(0.0, noise, size=(n_samples, 2))
    return X, corner_y[idx]


def make_regression(n_samples: int = 400, n_features: int = 5, noise: float = 0.5,
                    random_state: Optional[int] = 0,
                    nonlinear: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    coef = rng.normal(0.0, 2.0, size=n_features)
    y = X @ coef + 1.7
    if nonlinear:
        y = y + 2.0 * np.sin(1.5 * X[:, 0]) + 0.8 * X[:, 1] ** 2
    y = y + rng.normal(0.0, noise, size=n_samples)
    return X, y


def train_test_split(X: Any, y: Any, test_size: float = 0.25,
                     random_state: Optional[int] = 0,
                     stratify: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = _as_2d_float(X)
    y = _as_1d(y, X.shape[0])
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must lie in (0, 1)")
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    if stratify:
        test_idx: list[int] = []
        for cls in np.unique(y):
            idx = np.flatnonzero(y == cls)
            rng.shuffle(idx)
            k = max(1, int(round(test_size * idx.shape[0])))
            test_idx.extend(idx[:k].tolist())
        test_mask = np.zeros(n, dtype=bool)
        test_mask[np.array(test_idx, dtype=int)] = True
    else:
        order = rng.permutation(n)
        n_test = max(1, int(round(test_size * n)))
        test_mask = np.zeros(n, dtype=bool)
        test_mask[order[:n_test]] = True
    return X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]


# --------------------------------------------------------------------------- #
# Decision trees
# --------------------------------------------------------------------------- #
@dataclass
class _Node:
    is_leaf: bool = True
    prediction: Any = None            # class index (classifier) or float
    proba: Optional[np.ndarray] = None
    feature: int = -1
    threshold: float = 0.0
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None
    n_samples: int = 0
    impurity: float = 0.0
    depth: int = 0


def _impurity_from_counts(counts: np.ndarray, criterion: str) -> np.ndarray:
    """Impurity for rows of class counts (vectorised)."""
    totals = np.sum(counts, axis=1, keepdims=True)
    totals = np.maximum(totals, 1.0)
    p = counts / totals
    if criterion == "gini":
        return 1.0 - np.sum(p * p, axis=1)
    if criterion == "entropy":
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log2(np.maximum(p, _EPS)), 0.0)
        return -np.sum(terms, axis=1)
    raise ValueError(f"unknown criterion {criterion!r}")


class _BaseTree:
    def __init__(self, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Any = None, ccp_alpha: float = 0.0,
                 random_state: Optional[int] = None,
                 max_thresholds: int = 64) -> None:
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if ccp_alpha < 0:
            raise ValueError("ccp_alpha must be >= 0")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state
        self.max_thresholds = max_thresholds

    # -- feature subsampling -------------------------------------------------
    def _feature_subset(self, n_features: int, rng: np.random.Generator) -> np.ndarray:
        mf = self.max_features
        if mf is None:
            return np.arange(n_features)
        if isinstance(mf, str):
            if mf == "sqrt":
                k = max(1, int(math.sqrt(n_features)))
            elif mf == "log2":
                k = max(1, int(math.log2(max(n_features, 2))))
            else:
                raise ValueError(f"unknown max_features {mf!r}")
        elif isinstance(mf, float):
            if not 0.0 < mf <= 1.0:
                raise ValueError("float max_features must lie in (0, 1]")
            k = max(1, int(round(mf * n_features)))
        else:
            k = int(mf)
            if k < 1:
                raise ValueError("max_features must be >= 1")
        k = min(k, n_features)
        if k == n_features:
            return np.arange(n_features)
        return np.sort(rng.choice(n_features, size=k, replace=False))

    def _candidate_cuts(self, n: int) -> np.ndarray:
        """Cut positions (left-leaf sizes) respecting min_samples_leaf.

        All positions are considered for small nodes; for large nodes an
        evenly spaced subset of at most ``max_thresholds`` positions keeps
        split search bounded (thresholds are still exact midpoints of the
        neighbouring sorted values at those positions).
        """
        lo = self.min_samples_leaf
        hi = n - self.min_samples_leaf
        if hi < lo:
            return np.empty(0, dtype=int)
        if n <= 512:
            return np.arange(lo, hi + 1)
        cuts = np.unique(np.linspace(lo, hi, self.max_thresholds).astype(int))
        return cuts

    # -- traversal -----------------------------------------------------------
    def _apply_one(self, node: _Node, x: np.ndarray) -> _Node:
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right  # type: ignore[assignment]
        return node

    def _leaves(self, node: _Node) -> list[_Node]:
        if node.is_leaf:
            return [node]
        return self._leaves(node.left) + self._leaves(node.right)  # type: ignore[arg-type]

    def get_n_leaves(self) -> int:
        _check_fitted(self, ["root_"])
        return len(self._leaves(self.root_))

    def get_depth(self) -> int:
        _check_fitted(self, ["root_"])
        return max(leaf.depth for leaf in self._leaves(self.root_))

    # -- cost-complexity (weakest-link) pruning ------------------------------
    def _prune(self, node: _Node, total_n: int) -> None:
        """Collapse subtrees whose effective alpha is <= ccp_alpha.

        R(T) is the sample-weighted impurity of the leaves; a subtree is
        collapsed when (R(leaf) - R(subtree)) / (n_leaves - 1) <= alpha,
        i.e. keeping it buys too little impurity reduction per extra leaf.
        """
        if node.is_leaf:
            return
        self._prune(node.left, total_n)   # type: ignore[arg-type]
        self._prune(node.right, total_n)  # type: ignore[arg-type]
        if node.left.is_leaf and node.right.is_leaf:  # type: ignore[union-attr]
            leaves = [node.left, node.right]
        else:
            leaves = self._leaves(node)
        if len(leaves) < 2:
            return
        r_sub = sum(leaf.impurity * leaf.n_samples for leaf in leaves) / total_n
        r_leaf = node.impurity * node.n_samples / total_n
        effective_alpha = (r_leaf - r_sub) / (len(leaves) - 1)
        if effective_alpha <= self.ccp_alpha:
            node.is_leaf = True
            node.left = node.right = None
            node.feature = -1

    def _finalise_importances(self, raw: np.ndarray) -> None:
        total = float(np.sum(raw))
        self.feature_importances_ = raw / total if total > _EPS else np.zeros_like(raw)


class DecisionTreeClassifier(_BaseTree):
    """CART classifier with gini/entropy splits and optional CCP pruning."""

    def __init__(self, criterion: str = "gini", max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Any = None, ccp_alpha: float = 0.0,
                 random_state: Optional[int] = None) -> None:
        super().__init__(max_depth, min_samples_split, min_samples_leaf,
                         max_features, ccp_alpha, random_state)
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion

    def fit(self, X: Any, y: Any) -> "DecisionTreeClassifier":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(X.shape[1], dtype=float)
        self.root_ = self._build(X, encoded, np.arange(X.shape[0]), 0, rng,
                                 importances, X.shape[0])
        if self.ccp_alpha > 0:
            self._prune(self.root_, X.shape[0])
        self._finalise_importances(importances)
        return self

    def _build(self, X, y_enc, idx, depth, rng, importances, total_n) -> _Node:
        counts = np.bincount(y_enc[idx], minlength=self.n_classes_).astype(float)
        proba = counts / max(counts.sum(), 1.0)
        node = _Node(prediction=int(np.argmax(counts)), proba=proba,
                     n_samples=int(idx.shape[0]), depth=depth,
                     impurity=float(_impurity_from_counts(counts[None, :],
                                                          self.criterion)[0]))
        pure = np.count_nonzero(counts) <= 1
        if (pure or idx.shape[0] < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = self._best_split(X, y_enc, idx, counts, rng)
        if split is None:
            return node
        feature, threshold, gain, left_idx, right_idx = split
        if gain <= _EPS:
            return node
        importances[feature] += gain * idx.shape[0] / total_n
        node.is_leaf = False
        node.feature, node.threshold = feature, threshold
        node.left = self._build(X, y_enc, left_idx, depth + 1, rng,
                                importances, total_n)
        node.right = self._build(X, y_enc, right_idx, depth + 1, rng,
                                 importances, total_n)
        return node

    def _best_split(self, X, y_enc, idx, parent_counts, rng):
        """Best (feature, threshold) by impurity gain, vectorised over
        features and candidate cut positions."""
        n = idx.shape[0]
        cuts = self._candidate_cuts(n)
        if cuts.size == 0:
            return None
        features = self._feature_subset(X.shape[1], rng)
        values = X[idx[:, None], features[None, :]]          # (n, d_sub)
        order = np.argsort(values, axis=0, kind="mergesort")
        sorted_vals = np.take_along_axis(values, order, axis=0)
        sorted_y = y_enc[idx][order]                         # (n, d_sub)
        valid = sorted_vals[cuts - 1] < sorted_vals[cuts]    # (P, d_sub)
        if not np.any(valid):
            return None
        if self.n_classes_ == 2:
            cum_pos = np.cumsum(sorted_y, axis=0)[cuts - 1].astype(float)
            left_counts = np.stack([cuts[:, None] - cum_pos, cum_pos], axis=2)
        else:
            one_hot = (sorted_y[:, :, None]
                       == np.arange(self.n_classes_)[None, None, :])
            left_counts = np.cumsum(one_hot, axis=0)[cuts - 1].astype(float)
        right_counts = parent_counts[None, None, :] - left_counts
        p_left = left_counts / cuts[:, None, None]
        p_right = right_counts / (n - cuts)[:, None, None]
        if self.criterion == "gini":
            left_imp = 1.0 - np.sum(p_left ** 2, axis=2)
            right_imp = 1.0 - np.sum(p_right ** 2, axis=2)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                left_imp = -np.sum(np.where(
                    p_left > 0, p_left * np.log2(np.maximum(p_left, _EPS)), 0.0),
                    axis=2)
                right_imp = -np.sum(np.where(
                    p_right > 0, p_right * np.log2(np.maximum(p_right, _EPS)), 0.0),
                    axis=2)
        parent_imp = float(_impurity_from_counts(parent_counts[None, :],
                                                 self.criterion)[0])
        gains = parent_imp - (cuts[:, None] * left_imp
                              + (n - cuts)[:, None] * right_imp) / n
        gains = np.where(valid, gains, -np.inf)
        flat = int(np.argmax(gains))
        cut_pos, feat_pos = np.unravel_index(flat, gains.shape)
        if not np.isfinite(gains[cut_pos, feat_pos]):
            return None
        cut = int(cuts[cut_pos])
        feature = int(features[feat_pos])
        threshold = 0.5 * (sorted_vals[cut - 1, feat_pos]
                           + sorted_vals[cut, feat_pos])
        chosen_order = order[:, feat_pos]
        return (feature, float(threshold), float(gains[cut_pos, feat_pos]),
                idx[chosen_order[:cut]], idx[chosen_order[cut:]])

    def predict_proba(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["root_"])
        X = _as_2d_float(X)
        out = np.zeros((X.shape[0], self.n_classes_), dtype=float)

        def fill(node: _Node, rows: np.ndarray) -> None:
            if rows.size == 0:
                return
            if node.is_leaf:
                out[rows] = node.proba
                return
            go_left = X[rows, node.feature] <= node.threshold
            fill(node.left, rows[go_left])    # type: ignore[arg-type]
            fill(node.right, rows[~go_left])  # type: ignore[arg-type]

        fill(self.root_, np.arange(X.shape[0]))
        return out

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


class DecisionTreeRegressor(_BaseTree):
    """CART regressor minimising weighted variance (squared error)."""

    def __init__(self, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Any = None, ccp_alpha: float = 0.0,
                 random_state: Optional[int] = None) -> None:
        super().__init__(max_depth, min_samples_split, min_samples_leaf,
                         max_features, ccp_alpha, random_state)

    def fit(self, X: Any, y: Any) -> "DecisionTreeRegressor":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0]).astype(float)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(X.shape[1], dtype=float)
        self.root_ = self._build(X, y, np.arange(X.shape[0]), 0, rng,
                                 importances, X.shape[0])
        if self.ccp_alpha > 0:
            self._prune(self.root_, X.shape[0])
        self._finalise_importances(importances)
        return self

    def _build(self, X, y, idx, depth, rng, importances, total_n) -> _Node:
        target = y[idx]
        mean = float(target.sum()) / target.shape[0]
        var = float(np.dot(target, target)) / target.shape[0] - mean * mean
        node = _Node(prediction=mean,
                     n_samples=int(idx.shape[0]), depth=depth,
                     impurity=max(var, 0.0))
        if (idx.shape[0] < self.min_samples_split or node.impurity <= _EPS
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = self._best_split(X, y, idx, node.impurity, rng)
        if split is None:
            return node
        feature, threshold, gain, left_idx, right_idx = split
        if gain <= _EPS:
            return node
        importances[feature] += gain * idx.shape[0] / total_n
        node.is_leaf = False
        node.feature, node.threshold = feature, threshold
        node.left = self._build(X, y, left_idx, depth + 1, rng, importances, total_n)
        node.right = self._build(X, y, right_idx, depth + 1, rng, importances, total_n)
        return node

    def _best_split(self, X, y, idx, parent_var, rng):
        """Best (feature, threshold) by variance reduction, vectorised."""
        n = idx.shape[0]
        cuts = self._candidate_cuts(n)
        if cuts.size == 0:
            return None
        features = self._feature_subset(X.shape[1], rng)
        values = X[idx[:, None], features[None, :]]
        order = np.argsort(values, axis=0, kind="mergesort")
        sorted_vals = np.take_along_axis(values, order, axis=0)
        sorted_y = y[idx][order].astype(float)               # (n, d_sub)
        valid = sorted_vals[cuts - 1] < sorted_vals[cuts]
        if not np.any(valid):
            return None
        target = y[idx]
        total_sum = float(target.sum())
        total_sq = float(np.dot(target, target))
        cum_sum = np.cumsum(sorted_y, axis=0)[cuts - 1]
        cum_sq = np.cumsum(sorted_y ** 2, axis=0)[cuts - 1]
        left_n = cuts[:, None].astype(float)
        right_n = (n - cuts)[:, None].astype(float)
        left_var = np.maximum(cum_sq / left_n - (cum_sum / left_n) ** 2, 0.0)
        r_sum, r_sq = total_sum - cum_sum, total_sq - cum_sq
        right_var = np.maximum(r_sq / right_n - (r_sum / right_n) ** 2, 0.0)
        gains = parent_var - (left_n * left_var + right_n * right_var) / n
        gains = np.where(valid, gains, -np.inf)
        flat = int(np.argmax(gains))
        cut_pos, feat_pos = np.unravel_index(flat, gains.shape)
        if not np.isfinite(gains[cut_pos, feat_pos]):
            return None
        cut = int(cuts[cut_pos])
        feature = int(features[feat_pos])
        threshold = 0.5 * (sorted_vals[cut - 1, feat_pos]
                           + sorted_vals[cut, feat_pos])
        chosen_order = order[:, feat_pos]
        return (feature, float(threshold), float(gains[cut_pos, feat_pos]),
                idx[chosen_order[:cut]], idx[chosen_order[cut:]])

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["root_"])
        X = _as_2d_float(X)
        out = np.zeros(X.shape[0], dtype=float)

        def fill(node: _Node, rows: np.ndarray) -> None:
            if rows.size == 0:
                return
            if node.is_leaf:
                out[rows] = node.prediction
                return
            go_left = X[rows, node.feature] <= node.threshold
            fill(node.left, rows[go_left])    # type: ignore[arg-type]
            fill(node.right, rows[~go_left])  # type: ignore[arg-type]

        fill(self.root_, np.arange(X.shape[0]))
        return out

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Random forests
# --------------------------------------------------------------------------- #
class RandomForestClassifier:
    """Bagged decision trees with per-split feature subsampling."""

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Any = "sqrt", criterion: str = "gini",
                 bootstrap: bool = True, ccp_alpha: float = 0.0,
                 random_state: Optional[int] = None) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.bootstrap = bootstrap
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "RandomForestClassifier":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, _ = _encode_labels(y)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.estimators_: list[DecisionTreeClassifier] = []
        oob_proba = np.zeros((n, len(self.classes_)), dtype=float)
        oob_counts = np.zeros(n, dtype=float)
        class_index = {c: i for i, c in enumerate(self.classes_)}
        for _ in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
            else:
                idx = np.arange(n)
            tree = DecisionTreeClassifier(
                criterion=self.criterion, max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, ccp_alpha=self.ccp_alpha,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if self.bootstrap:
                in_bag = np.zeros(n, dtype=bool)
                in_bag[np.unique(idx)] = True
                oob = ~in_bag
                if np.any(oob):
                    proba = np.zeros((int(np.sum(oob)), len(self.classes_)))
                    for j, cls in enumerate(tree.classes_):
                        proba[:, class_index[cls]] = tree.predict_proba(X[oob])[:, j]
                    oob_proba[oob] += proba
                    oob_counts[oob] += 1.0
        importances = np.mean([t.feature_importances_ for t in self.estimators_],
                              axis=0)
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > _EPS else importances
        covered = oob_counts > 0
        if np.any(covered):
            oob_pred = self.classes_[np.argmax(oob_proba[covered], axis=1)]
            self.oob_score_ = accuracy_score(y[covered], oob_pred)
        else:
            self.oob_score_ = float("nan")
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["estimators_"])
        X = _as_2d_float(X)
        class_index = {c: i for i, c in enumerate(self.classes_)}
        total = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for tree in self.estimators_:
            proba = tree.predict_proba(X)
            for j, cls in enumerate(tree.classes_):
                total[:, class_index[cls]] += proba[:, j]
        return total / len(self.estimators_)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


class RandomForestRegressor:
    """Bagged regression trees; prediction is the mean over trees."""

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Any = 1.0, bootstrap: bool = True,
                 ccp_alpha: float = 0.0,
                 random_state: Optional[int] = None) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "RandomForestRegressor":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0]).astype(float)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.estimators_: list[DecisionTreeRegressor] = []
        oob_sum = np.zeros(n, dtype=float)
        oob_counts = np.zeros(n, dtype=float)
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n) if self.bootstrap else np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, ccp_alpha=self.ccp_alpha,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if self.bootstrap:
                in_bag = np.zeros(n, dtype=bool)
                in_bag[np.unique(idx)] = True
                oob = ~in_bag
                if np.any(oob):
                    oob_sum[oob] += tree.predict(X[oob])
                    oob_counts[oob] += 1.0
        importances = np.mean([t.feature_importances_ for t in self.estimators_],
                              axis=0)
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > _EPS else importances
        covered = oob_counts > 0
        self.oob_score_ = (r2_score(y[covered], oob_sum[covered] / oob_counts[covered])
                           if np.any(covered) else float("nan"))
        return self

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["estimators_"])
        X = _as_2d_float(X)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Gradient boosting
# --------------------------------------------------------------------------- #
class GradientBoostingRegressor:
    """Stagewise additive regression trees on squared-error residuals."""

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_leaf: int = 5,
                 subsample: float = 1.0, max_features: Any = None,
                 random_state: Optional[int] = None) -> None:
        if n_estimators < 1 or learning_rate <= 0:
            raise ValueError("n_estimators >= 1 and learning_rate > 0 required")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must lie in (0, 1]")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "GradientBoostingRegressor":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0]).astype(float)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        self.init_ = float(np.mean(y))
        pred = np.full(X.shape[0], self.init_, dtype=float)
        self.estimators_: list[DecisionTreeRegressor] = []
        self.train_score_: list[float] = []
        n = X.shape[0]
        for _ in range(self.n_estimators):
            residual = y - pred
            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(10, int(self.subsample * n)),
                                 replace=False)
            else:
                idx = np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            tree.fit(X[idx], residual[idx])
            pred = pred + self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_score_.append(mean_squared_error(y, pred))
        importances = np.mean([t.feature_importances_ for t in self.estimators_],
                              axis=0)
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > _EPS else importances
        return self

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["estimators_"])
        X = _as_2d_float(X)
        pred = np.full(X.shape[0], self.init_, dtype=float)
        for tree in self.estimators_:
            pred = pred + self.learning_rate * tree.predict(X)
        return pred

    def staged_predict(self, X: Any) -> Iterable[np.ndarray]:
        _check_fitted(self, ["estimators_"])
        X = _as_2d_float(X)
        pred = np.full(X.shape[0], self.init_, dtype=float)
        for tree in self.estimators_:
            pred = pred + self.learning_rate * tree.predict(X)
            yield pred.copy()

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


class GradientBoostingClassifier:
    """Multinomial log-loss boosting (one regression tree per class/stage).

    For two classes this reduces to the usual log-odds boosting up to the
    symmetric parametrisation; probabilities come from a softmax over the
    accumulated class scores.
    """

    def __init__(self, n_estimators: int = 150, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_leaf: int = 5,
                 subsample: float = 1.0, max_features: Any = None,
                 random_state: Optional[int] = None) -> None:
        if n_estimators < 1 or learning_rate <= 0:
            raise ValueError("n_estimators >= 1 and learning_rate > 0 required")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must lie in (0, 1]")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "GradientBoostingClassifier":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        priors = np.bincount(encoded, minlength=self.n_classes_).astype(float)
        priors = priors / priors.sum()
        self.init_scores_ = np.log(np.maximum(priors, _EPS))
        scores = np.tile(self.init_scores_, (X.shape[0], 1))
        target = _one_hot(encoded, self.n_classes_)
        self.estimators_: list[list[DecisionTreeRegressor]] = []
        self.train_loss_: list[float] = []
        n = X.shape[0]
        for _ in range(self.n_estimators):
            proba = _softmax(scores)
            residual = target - proba
            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(10, int(self.subsample * n)),
                                 replace=False)
            else:
                idx = np.arange(n)
            stage: list[DecisionTreeRegressor] = []
            for k in range(self.n_classes_):
                tree = DecisionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features,
                    random_state=int(rng.integers(0, 2 ** 31 - 1)))
                tree.fit(X[idx], residual[idx, k])
                scores[:, k] += self.learning_rate * tree.predict(X)
                stage.append(tree)
            self.estimators_.append(stage)
            proba = _softmax(scores)
            self.train_loss_.append(
                float(-np.mean(np.log(np.maximum(
                    proba[np.arange(n), encoded], _EPS)))))
        flat = [t for stage in self.estimators_ for t in stage]
        importances = np.mean([t.feature_importances_ for t in flat], axis=0)
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > _EPS else importances
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["estimators_"])
        X = _as_2d_float(X)
        scores = np.tile(self.init_scores_, (X.shape[0], 1))
        for stage in self.estimators_:
            for k, tree in enumerate(stage):
                scores[:, k] += self.learning_rate * tree.predict(X)
        return scores

    def predict_proba(self, X: Any) -> np.ndarray:
        return _softmax(self.decision_function(X))

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Linear models
# --------------------------------------------------------------------------- #
class LinearRegression:
    """Ordinary least squares (optionally ridge) via the normal equations."""

    def __init__(self, alpha: float = 0.0, fit_intercept: bool = True) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X: Any, y: Any) -> "LinearRegression":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0]).astype(float)
        self.n_features_in_ = X.shape[1]
        if self.fit_intercept:
            x_mean, y_mean = np.mean(X, axis=0), float(np.mean(y))
        else:
            x_mean, y_mean = np.zeros(X.shape[1]), 0.0
        Xc, yc = X - x_mean, y - y_mean
        gram = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        rhs = Xc.T @ yc
        try:
            self.coef_ = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["coef_"])
        return _as_2d_float(X) @ self.coef_ + self.intercept_

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


class Ridge(LinearRegression):
    """Ridge regression: L2-penalised least squares."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        super().__init__(alpha=alpha, fit_intercept=fit_intercept)


class LogisticRegression:
    """Multinomial (softmax) logistic regression trained by full-batch Adam.

    Features are standardised internally for conditioning; ``coef_`` is
    reported in the original feature space.  ``C`` is the inverse L2
    strength (penalty ``||W||^2 / (2 * C * n)`` on standardised weights).
    """

    def __init__(self, C: float = 1.0, learning_rate: float = 0.05,
                 max_iter: int = 1000, tol: float = 1e-7,
                 random_state: Optional[int] = 0) -> None:
        if C <= 0 or learning_rate <= 0 or max_iter < 1:
            raise ValueError("C, learning_rate and max_iter must be positive")
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "LogisticRegression":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        n, d = X.shape
        k = len(self.classes_)
        self.n_features_in_ = d
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        rng = np.random.default_rng(self.random_state)
        W = rng.normal(0.0, 0.01, size=(d, k))
        b = np.zeros(k, dtype=float)
        target = _one_hot(encoded, k)
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b)
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        lam = 1.0 / (self.C * n)
        self.loss_history_: list[float] = []
        prev_loss = math.inf
        self.n_iter_ = 0
        for step in range(1, self.max_iter + 1):
            proba = _softmax(Xs @ W + b)
            grad = (proba - target) / n
            gW = Xs.T @ grad + lam * W
            gb = np.sum(grad, axis=0)
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW ** 2
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb ** 2
            W -= self.learning_rate * (mW / (1 - beta1 ** step)) / (
                np.sqrt(vW / (1 - beta2 ** step)) + adam_eps)
            b -= self.learning_rate * (mb / (1 - beta1 ** step)) / (
                np.sqrt(vb / (1 - beta2 ** step)) + adam_eps)
            self.n_iter_ = step
            if step % 25 == 0 or step == self.max_iter:
                proba = _softmax(Xs @ W + b)
                loss = float(-np.mean(np.log(np.maximum(
                    proba[np.arange(n), encoded], _EPS)))
                    + 0.5 * lam * np.sum(W ** 2))
                self.loss_history_.append(loss)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss
        self._W_std, self._b_std = W, b
        # Convert back to the original feature space for inspection.
        self.coef_ = (W / self._scaler.scale_[:, None]).T.copy()
        self.intercept_ = b - np.sum(
            W * (self._scaler.mean_ / self._scaler.scale_)[:, None], axis=0)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["coef_"])
        X = _as_2d_float(X)
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X: Any) -> np.ndarray:
        return _softmax(self.decision_function(X))

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Support vector machines (SMO dual solver + Pegasos linear variant)
# --------------------------------------------------------------------------- #
def _kernel_matrix(A: np.ndarray, B: np.ndarray, kernel: str,
                   gamma: float, degree: int, coef0: float) -> np.ndarray:
    if kernel == "linear":
        return A @ B.T
    if kernel == "rbf":
        a_sq = np.sum(A ** 2, axis=1)[:, None]
        b_sq = np.sum(B ** 2, axis=1)[None, :]
        dist_sq = np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0)
        return np.exp(-gamma * dist_sq)
    if kernel == "poly":
        return (gamma * (A @ B.T) + coef0) ** degree
    if kernel == "sigmoid":
        return np.tanh(gamma * (A @ B.T) + coef0)
    raise ValueError(f"unknown kernel {kernel!r}")


class _BinarySVM:
    """Soft-margin SVM trained with Platt's SMO on the dual problem.

    Maximises  sum(alpha) - 1/2 sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)
    subject to 0 <= alpha_i <= C and sum(alpha_i y_i) = 0, updating two
    multipliers at a time while maintaining an error cache.
    """

    def __init__(self, C: float, kernel: str, gamma: float, degree: int,
                 coef0: float, tol: float, max_passes: int,
                 rng: np.random.Generator) -> None:
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.degree, self.coef0 = degree, coef0
        self.tol, self.max_passes, self.rng = tol, max_passes, rng

    def fit(self, X: np.ndarray, y_pm: np.ndarray) -> "_BinarySVM":
        n = X.shape[0]
        K = _kernel_matrix(X, X, self.kernel, self.gamma, self.degree, self.coef0)
        alpha = np.zeros(n, dtype=float)
        b = 0.0
        errors = -y_pm.astype(float).copy()   # f(x_i) - y_i, f == 0 initially
        def take_step(i: int, j: int) -> float:
            """One SMO pair update; returns |delta alpha_j| (0 = no step)."""
            nonlocal b, errors
            yi, ai, ei = y_pm[i], alpha[i], errors[i]
            yj, aj, ej = y_pm[j], alpha[j], errors[j]
            if yi != yj:
                lo = max(0.0, aj - ai)
                hi = min(self.C, self.C + aj - ai)
            else:
                lo = max(0.0, ai + aj - self.C)
                hi = min(self.C, ai + aj)
            if lo >= hi - 1e-12:
                return 0.0
            eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
            if eta >= -1e-12:
                return 0.0
            aj_new = aj - yj * (ei - ej) / eta
            aj_new = min(hi, max(lo, aj_new))
            if abs(aj_new - aj) < 1e-8:
                return 0.0
            ai_new = ai + yi * yj * (aj - aj_new)
            ai_new = min(self.C, max(0.0, ai_new))
            dai, daj = ai_new - ai, aj_new - aj
            b1 = b - ei - yi * dai * K[i, i] - yj * daj * K[i, j]
            b2 = b - ej - yi * dai * K[i, j] - yj * daj * K[j, j]
            if 0.0 < ai_new < self.C:
                b_new = b1
            elif 0.0 < aj_new < self.C:
                b_new = b2
            else:
                b_new = 0.5 * (b1 + b2)
            errors = errors + yi * dai * K[:, i] + yj * daj * K[:, j] \
                + (b_new - b)
            alpha[i], alpha[j], b = ai_new, aj_new, b_new
            return abs(daj)

        passes = 0
        sweeps = 0
        max_sweeps = 300
        prev_objective = -math.inf
        while passes < self.max_passes and sweeps < max_sweeps:
            sweeps += 1
            changed = 0
            sweep_movement = 0.0
            for i in range(n):
                yi, ai, ei = y_pm[i], alpha[i], errors[i]
                ri = yi * ei
                violates = (ri < -self.tol and ai < self.C) or \
                           (ri > self.tol and ai > 0.0)
                if not violates:
                    continue
                # Partner heuristic: largest |E_i - E_j| first.  Trying
                # only that single partner stalls when the pair is
                # box-constrained (lo >= hi), so fall back to the other
                # candidates in decreasing |E_i - E_j| order.
                diffs = np.abs(errors - ei)
                diffs[i] = -1.0
                j_best = int(np.argmax(diffs))
                movement = take_step(i, j_best)
                if movement > 0.0:
                    changed += 1
                    sweep_movement += movement
                    continue
                for j in np.argsort(-diffs):
                    if j == j_best or diffs[j] < 0:
                        continue
                    movement = take_step(i, int(j))
                    if movement > 0.0:
                        changed += 1
                        sweep_movement += movement
                        break
            # Degenerate (heavily non-separable) problems can cycle with
            # microscopic steps forever while the dual objective is flat;
            # a sweep that barely improves the objective counts as a
            # clean pass.
            ay = alpha * y_pm
            objective = float(alpha.sum() - 0.5 * ay @ (K @ ay))
            if changed == 0 or objective - prev_objective < 1e-3:
                passes += 1
            else:
                passes = 0
            prev_objective = objective
        self.n_sweeps_ = sweeps
        support = alpha > 1e-6
        if not np.any(support):       # degenerate: keep the largest alphas
            support[np.argsort(alpha)[-min(10, n):]] = True
        self.support_vectors_ = X[support]
        self.dual_coef_ = (alpha[support] * y_pm[support])
        self.alpha_ = alpha
        self.intercept_ = float(b)
        self.n_support_ = int(np.sum(support))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        K = _kernel_matrix(X, self.support_vectors_, self.kernel, self.gamma,
                           self.degree, self.coef0)
        return K @ self.dual_coef_ + self.intercept_


class SVMClassifier:
    """Kernel SVM (linear / RBF / poly / sigmoid), one-vs-one multiclass."""

    def __init__(self, C: float = 1.0, kernel: str = "rbf",
                 gamma: Any = "scale", degree: int = 3, coef0: float = 0.0,
                 tol: float = 1e-3, max_passes: int = 10,
                 random_state: Optional[int] = 0) -> None:
        if C <= 0:
            raise ValueError("C must be positive")
        if kernel not in ("linear", "rbf", "poly", "sigmoid"):
            raise ValueError(f"unknown kernel {kernel!r}")
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.degree, self.coef0 = degree, coef0
        self.tol, self.max_passes = tol, max_passes
        self.random_state = random_state

    def _resolve_gamma(self, X: np.ndarray) -> float:
        if isinstance(self.gamma, (int, float)):
            if self.gamma <= 0:
                raise ValueError("gamma must be positive")
            return float(self.gamma)
        if self.gamma == "scale":
            var = float(np.var(X))
            return 1.0 / (X.shape[1] * var) if var > _EPS else 1.0 / X.shape[1]
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        raise ValueError(f"unknown gamma {self.gamma!r}")

    def fit(self, X: Any, y: Any) -> "SVMClassifier":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        if len(self.classes_) < 2:
            raise ValueError("SVM needs at least two classes")
        self.n_features_in_ = X.shape[1]
        self.gamma_ = self._resolve_gamma(X)
        rng = np.random.default_rng(self.random_state)
        self._pairs: list[tuple[int, int, _BinarySVM]] = []
        for a, b in combinations(range(len(self.classes_)), 2):
            mask = (encoded == a) | (encoded == b)
            y_pm = np.where(encoded[mask] == b, 1.0, -1.0)
            solver = _BinarySVM(self.C, self.kernel, self.gamma_, self.degree,
                                self.coef0, self.tol, self.max_passes, rng)
            solver.fit(X[mask], y_pm)
            self._pairs.append((a, b, solver))
        self.n_support_ = int(sum(s.n_support_ for _, _, s in self._pairs))
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        """Aggregated one-vs-one scores, shape (n, n_classes)."""
        _check_fitted(self, ["_pairs"])
        X = _as_2d_float(X)
        scores = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for a, b, solver in self._pairs:
            d = solver.decision_function(X)
            scores[:, b] += d
            scores[:, a] -= d
        if len(self.classes_) == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["_pairs"])
        X = _as_2d_float(X)
        votes = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for a, b, solver in self._pairs:
            d = solver.decision_function(X)
            votes[d > 0, b] += 1.0
            votes[d <= 0, a] += 1.0
            # decision magnitude breaks vote ties deterministically
            votes[:, b] += 1e-6 * np.tanh(d)
            votes[:, a] -= 1e-6 * np.tanh(d)
        return self.classes_[np.argmax(votes, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


SVC = SVMClassifier


class LinearSVM:
    """Linear SVM by Pegasos subgradient descent on the hinge loss.

    Minimises (lam/2)||w||^2 + mean(max(0, 1 - y (w.x + b))) with
    mini-batch subgradient steps of size 1/(lam t) and projection onto
    the ||w|| <= 1/sqrt(lam) ball.  ``max_iter`` counts epochs.
    Multiclass is one-vs-rest.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 2000,
                 random_state: Optional[int] = 0) -> None:
        if C <= 0 or max_iter < 1:
            raise ValueError("C and max_iter must be positive")
        self.C, self.max_iter, self.random_state = C, max_iter, random_state

    def fit(self, X: Any, y: Any) -> "LinearSVM":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        n, d = X.shape
        k = len(self.classes_)
        self.n_features_in_ = d
        lam = 1.0 / (self.C * n)
        rng = np.random.default_rng(self.random_state)
        W = np.zeros((k, d), dtype=float)
        b = np.zeros(k, dtype=float)
        target = np.where(_one_hot(encoded, k) > 0, 1.0, -1.0)
        radius = 1.0 / math.sqrt(lam)
        batch_size = min(32, n)
        t = 0
        for _epoch in range(self.max_iter):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                t += batch.shape[0]
                eta = 1.0 / (lam * t)
                margins = target[batch] * (X[batch] @ W.T + b)
                active = (margins < 1.0).astype(float) * target[batch]
                grad_W = lam * W - (active.T @ X[batch]) / batch.shape[0]
                grad_b = -np.sum(active, axis=0) / batch.shape[0]
                W = W - eta * grad_W
                b = b - eta * grad_b * 0.01
                norms = np.linalg.norm(W, axis=1)
                too_big = norms > radius
                if np.any(too_big):
                    W[too_big] *= (radius / norms[too_big])[:, None]
        self.coef_, self.intercept_ = W, b
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["coef_"])
        scores = _as_2d_float(X) @ self.coef_.T + self.intercept_
        if len(self.classes_) == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["coef_"])
        scores = _as_2d_float(X) @ self.coef_.T + self.intercept_
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# k-nearest neighbours
# --------------------------------------------------------------------------- #
def _pairwise_distances(A: np.ndarray, B: np.ndarray, p: float) -> np.ndarray:
    if p == 2:
        a_sq = np.sum(A ** 2, axis=1)[:, None]
        b_sq = np.sum(B ** 2, axis=1)[None, :]
        return np.sqrt(np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0))
    if p == 1:
        return np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    if math.isinf(p):
        return np.max(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    return np.sum(np.abs(A[:, None, :] - B[None, :, :]) ** p, axis=2) ** (1.0 / p)


class _BaseKNN:
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform",
                 p: float = 2) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if p <= 0:
            raise ValueError("p must be positive")
        self.n_neighbors, self.weights, self.p = n_neighbors, weights, p

    def _neighbours(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _check_fitted(self, ["_X_train"])
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("feature count mismatch")
        dists = _pairwise_distances(X, self._X_train, self.p)
        k = min(self.n_neighbors, self._X_train.shape[0])
        idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        neigh_dists = np.take_along_axis(dists, idx, axis=1)
        order = np.argsort(neigh_dists, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        neigh_dists = np.take_along_axis(neigh_dists, order, axis=1)
        return idx, neigh_dists

    def _weights(self, dists: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones_like(dists)
        exact = dists <= _EPS
        if np.any(exact):
            w = np.where(exact, 1.0, 0.0)
            rows = np.any(exact, axis=1)
            w[~rows] = 1.0 / np.maximum(dists[~rows], _EPS)
            return w
        return 1.0 / np.maximum(dists, _EPS)


class KNeighborsClassifier(_BaseKNN):
    def fit(self, X: Any, y: Any) -> "KNeighborsClassifier":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, self._y_enc = _encode_labels(y)
        self._X_train = X
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        idx, dists = self._neighbours(X)
        w = self._weights(dists)
        proba = np.zeros((idx.shape[0], len(self.classes_)), dtype=float)
        for row in range(idx.shape[0]):
            np.add.at(proba[row], self._y_enc[idx[row]], w[row])
        totals = np.sum(proba, axis=1, keepdims=True)
        return proba / np.maximum(totals, _EPS)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


class KNeighborsRegressor(_BaseKNN):
    def fit(self, X: Any, y: Any) -> "KNeighborsRegressor":
        X = _as_2d_float(X)
        self._y_train = _as_1d(y, X.shape[0]).astype(float)
        self._X_train = X
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        idx, dists = self._neighbours(X)
        w = self._weights(dists)
        values = self._y_train[idx]
        return np.sum(w * values, axis=1) / np.maximum(np.sum(w, axis=1), _EPS)

    def score(self, X: Any, y: Any) -> float:
        return r2_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# Naive Bayes
# --------------------------------------------------------------------------- #
class GaussianNB:
    """Gaussian naive Bayes with per-class mean/variance per feature."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be >= 0")
        self.var_smoothing = var_smoothing

    def fit(self, X: Any, y: Any) -> "GaussianNB":
        X = _as_2d_float(X)
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        self.n_features_in_ = X.shape[1]
        epsilon = self.var_smoothing * float(np.max(np.var(X, axis=0)))
        self.theta_ = np.zeros((len(self.classes_), X.shape[1]))
        self.var_ = np.zeros_like(self.theta_)
        self.class_prior_ = np.zeros(len(self.classes_))
        for k in range(len(self.classes_)):
            block = X[encoded == k]
            self.theta_[k] = np.mean(block, axis=0)
            self.var_[k] = np.var(block, axis=0) + epsilon + _EPS
            self.class_prior_[k] = block.shape[0] / X.shape[0]
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        _check_fitted(self, ["theta_"])
        X = _as_2d_float(X)
        out = np.zeros((X.shape[0], len(self.classes_)))
        for k in range(len(self.classes_)):
            var = self.var_[k]
            out[:, k] = (np.log(max(self.class_prior_[k], _EPS))
                         - 0.5 * np.sum(np.log(2.0 * np.pi * var))
                         - 0.5 * np.sum((X - self.theta_[k]) ** 2 / var, axis=1))
        return out

    def predict_log_proba(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        log_norm = np.logaddexp.reduce(jll, axis=1, keepdims=True)
        return jll - log_norm

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


class MultinomialNB:
    """Multinomial naive Bayes for non-negative count features."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha

    def fit(self, X: Any, y: Any) -> "MultinomialNB":
        X = _as_2d_float(X)
        if np.any(X < 0):
            raise ValueError("MultinomialNB requires non-negative features")
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        self.n_features_in_ = X.shape[1]
        counts = np.zeros((len(self.classes_), X.shape[1]))
        for k in range(len(self.classes_)):
            counts[k] = np.sum(X[encoded == k], axis=0)
        smoothed = counts + self.alpha
        self.feature_log_prob_ = np.log(
            smoothed / np.sum(smoothed, axis=1, keepdims=True))
        priors = np.bincount(encoded, minlength=len(self.classes_)).astype(float)
        self.class_log_prior_ = np.log(priors / priors.sum())
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        _check_fitted(self, ["feature_log_prob_"])
        if np.any(X < 0):
            raise ValueError("MultinomialNB requires non-negative features")
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_log_proba(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        return jll - np.logaddexp.reduce(jll, axis=1, keepdims=True)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


class BernoulliNB:
    """Bernoulli naive Bayes; features are binarised at ``binarize``."""

    def __init__(self, alpha: float = 1.0, binarize: float = 0.0) -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha, self.binarize = alpha, binarize

    def _binarise(self, X: np.ndarray) -> np.ndarray:
        return (X > self.binarize).astype(float)

    def fit(self, X: Any, y: Any) -> "BernoulliNB":
        X = self._binarise(_as_2d_float(X))
        y = _as_1d(y, X.shape[0])
        self.classes_, encoded = _encode_labels(y)
        self.n_features_in_ = X.shape[1]
        counts = np.zeros((len(self.classes_), X.shape[1]))
        class_counts = np.zeros(len(self.classes_))
        for k in range(len(self.classes_)):
            block = X[encoded == k]
            counts[k] = np.sum(block, axis=0)
            class_counts[k] = block.shape[0]
        prob = (counts + self.alpha) / (class_counts[:, None] + 2.0 * self.alpha)
        prob = np.clip(prob, _EPS, 1.0 - _EPS)
        self.feature_log_prob_ = np.log(prob)
        self.feature_log_neg_prob_ = np.log(1.0 - prob)
        self.class_log_prior_ = np.log(class_counts / class_counts.sum())
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        _check_fitted(self, ["feature_log_prob_"])
        Xb = self._binarise(X)
        return (Xb @ self.feature_log_prob_.T
                + (1.0 - Xb) @ self.feature_log_neg_prob_.T
                + self.class_log_prior_)

    def predict_log_proba(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        return jll - np.logaddexp.reduce(jll, axis=1, keepdims=True)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        jll = self._joint_log_likelihood(_as_2d_float(X))
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        return accuracy_score(y, self.predict(X))


# --------------------------------------------------------------------------- #
# PCA
# --------------------------------------------------------------------------- #
class PCA:
    """Principal component analysis via SVD of the centred data matrix.

    ``n_components`` may be an int, a float in (0, 1] meaning "keep enough
    components to explain at least this fraction of variance", or None for
    all components.  Component signs are fixed deterministically (largest
    absolute loading positive).
    """

    def __init__(self, n_components: Any = None, whiten: bool = False) -> None:
        self.n_components, self.whiten = n_components, whiten

    def fit(self, X: Any) -> "PCA":
        X = _as_2d_float(X)
        n, d = X.shape
        self.mean_ = np.mean(X, axis=0)
        centred = X - self.mean_
        _u, singular, vt = np.linalg.svd(centred, full_matrices=False)
        explained = (singular ** 2) / max(n - 1, 1)
        total_var = float(np.sum(np.var(X, axis=0, ddof=1))) if n > 1 else 0.0
        # Pad when d > n so ratios still account for the null directions.
        if explained.shape[0] < d:
            explained = np.concatenate(
                [explained, np.zeros(d - explained.shape[0])])
            vt = np.vstack([vt, np.zeros((d - vt.shape[0], d))])
        ratio = explained / total_var if total_var > _EPS else np.zeros_like(explained)
        if self.n_components is None:
            k = min(n, d)
        elif isinstance(self.n_components, float):
            if not 0.0 < self.n_components <= 1.0:
                raise ValueError("float n_components must lie in (0, 1]")
            cumulative = np.cumsum(ratio)
            k = int(np.searchsorted(cumulative, self.n_components) + 1)
            k = min(max(k, 1), min(n, d))
        else:
            k = int(self.n_components)
            if k < 1 or k > min(n, d):
                raise ValueError(f"n_components must lie in [1, {min(n, d)}]")
        components = vt[:k].copy()
        for i in range(k):
            pivot = int(np.argmax(np.abs(components[i])))
            if components[i, pivot] < 0:
                components[i] *= -1.0
        self.components_ = components
        self.explained_variance_ = explained[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.singular_values_ = singular[:k]
        self.n_components_ = k
        self.n_features_in_ = d
        self.n_samples_ = n
        return self

    def transform(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["components_"])
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("feature count mismatch")
        projected = (X - self.mean_) @ self.components_.T
        if self.whiten:
            projected = projected / np.sqrt(
                np.maximum(self.explained_variance_, _EPS))
        return projected

    def fit_transform(self, X: Any) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: Any) -> np.ndarray:
        _check_fitted(self, ["components_"])
        Z = _as_2d_float(Z)
        if Z.shape[1] != self.n_components_:
            raise ValueError("component count mismatch")
        if self.whiten:
            Z = Z * np.sqrt(np.maximum(self.explained_variance_, _EPS))
        return Z @ self.components_ + self.mean_

    def reconstruction_error(self, X: Any) -> float:
        X = _as_2d_float(X)
        rebuilt = self.inverse_transform(self.transform(X))
        return float(np.mean(np.sum((X - rebuilt) ** 2, axis=1)))


# --------------------------------------------------------------------------- #
# K-means
# --------------------------------------------------------------------------- #
class KMeans:
    """Lloyd's algorithm with k-means++ seeding and multiple restarts."""

    def __init__(self, n_clusters: int = 8, max_iter: int = 300,
                 n_init: int = 10, tol: float = 1e-4,
                 random_state: Optional[int] = None) -> None:
        if n_clusters < 1 or max_iter < 1 or n_init < 1:
            raise ValueError("n_clusters, max_iter and n_init must be >= 1")
        self.n_clusters, self.max_iter = n_clusters, max_iter
        self.n_init, self.tol = n_init, tol
        self.random_state = random_state

    def _kmeans_plus_plus(self, X: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        centres = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        centres[0] = X[int(rng.integers(0, n))]
        closest_sq = np.sum((X - centres[0]) ** 2, axis=1)
        for k in range(1, self.n_clusters):
            total = float(np.sum(closest_sq))
            if total <= _EPS:
                centres[k] = X[int(rng.integers(0, n))]
            else:
                probs = closest_sq / total
                centres[k] = X[int(rng.choice(n, p=probs))]
            dist_sq = np.sum((X - centres[k]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, dist_sq)
        return centres

    def _single_run(self, X: np.ndarray, rng: np.random.Generator):
        centres = self._kmeans_plus_plus(X, rng)
        labels = np.zeros(X.shape[0], dtype=int)
        for iteration in range(1, self.max_iter + 1):
            dists = _pairwise_distances(X, centres, 2)
            new_labels = np.argmin(dists, axis=1)
            new_centres = centres.copy()
            for k in range(self.n_clusters):
                members = X[new_labels == k]
                if members.shape[0] > 0:
                    new_centres[k] = np.mean(members, axis=0)
                else:
                    # Re-seed an empty cluster at the worst-served point.
                    worst = int(np.argmax(np.min(dists, axis=1)))
                    new_centres[k] = X[worst]
            shift = float(np.linalg.norm(new_centres - centres))
            centres, labels = new_centres, new_labels
            if shift <= self.tol:
                break
        dists = _pairwise_distances(X, centres, 2)
        labels = np.argmin(dists, axis=1)
        inertia = float(np.sum(np.min(dists, axis=1) ** 2))
        return centres, labels, inertia, iteration

    def fit(self, X: Any) -> "KMeans":
        X = _as_2d_float(X)
        if self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters cannot exceed n_samples")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            result = self._single_run(X, rng)
            if best is None or result[2] < best[2]:
                best = result
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["cluster_centers_"])
        X = _as_2d_float(X)
        return np.argmin(_pairwise_distances(X, self.cluster_centers_, 2), axis=1)

    def fit_predict(self, X: Any) -> np.ndarray:
        return self.fit(X).labels_

    def transform(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["cluster_centers_"])
        return _pairwise_distances(_as_2d_float(X), self.cluster_centers_, 2)

    def score(self, X: Any) -> float:
        """Negative inertia (higher is better)."""
        X = _as_2d_float(X)
        dists = self.transform(X)
        return -float(np.sum(np.min(dists, axis=1) ** 2))


# --------------------------------------------------------------------------- #
# Gaussian mixture model
# --------------------------------------------------------------------------- #
class GaussianMixture:
    """Gaussian mixture fitted by EM (full / diag / spherical covariances).

    Initialised from a k-means run.  ``reg_covar`` is added to covariance
    diagonals to keep them positive definite.
    """

    def __init__(self, n_components: int = 2, covariance_type: str = "full",
                 max_iter: int = 200, tol: float = 1e-4, reg_covar: float = 1e-6,
                 n_init: int = 1, random_state: Optional[int] = None) -> None:
        if n_components < 1 or max_iter < 1 or n_init < 1:
            raise ValueError("n_components, max_iter and n_init must be >= 1")
        if covariance_type not in ("full", "diag", "spherical"):
            raise ValueError("covariance_type must be full/diag/spherical")
        if reg_covar < 0:
            raise ValueError("reg_covar must be >= 0")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter, self.tol = max_iter, tol
        self.reg_covar, self.n_init = reg_covar, n_init
        self.random_state = random_state

    # -- covariance helpers --------------------------------------------------
    def _regularise(self, cov: np.ndarray, d: int) -> np.ndarray:
        if self.covariance_type == "full":
            return cov + self.reg_covar * np.eye(d)
        return np.maximum(cov, self.reg_covar + _EPS)

    def _estimate_covariances(self, X, resp, means, nk) -> np.ndarray:
        n, d = X.shape
        k = self.n_components
        if self.covariance_type == "full":
            covs = np.zeros((k, d, d))
            for j in range(k):
                diff = X - means[j]
                covs[j] = (diff * resp[:, j:j + 1]).T @ diff / max(nk[j], _EPS)
                covs[j] = self._regularise(covs[j], d)
            return covs
        if self.covariance_type == "diag":
            covs = np.zeros((k, d))
            for j in range(k):
                diff = X - means[j]
                covs[j] = np.sum(resp[:, j:j + 1] * diff ** 2, axis=0) / max(nk[j], _EPS)
            return self._regularise(covs, d)
        covs = np.zeros(k)
        for j in range(k):
            diff = X - means[j]
            covs[j] = np.sum(resp[:, j] * np.sum(diff ** 2, axis=1)) \
                / max(nk[j] * d, _EPS)
        return self._regularise(covs, d)

    def _log_gaussian(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        out = np.zeros((n, self.n_components))
        const = d * math.log(2.0 * math.pi)
        for j in range(self.n_components):
            diff = X - self.means_[j]
            if self.covariance_type == "full":
                cov = self.covariances_[j]
                sign, logdet = np.linalg.slogdet(cov)
                if sign <= 0:
                    cov = cov + (abs(logdet) + 1e-6) * np.eye(d) \
                        if np.isfinite(logdet) else cov + 1e-6 * np.eye(d)
                    sign, logdet = np.linalg.slogdet(cov)
                solved = np.linalg.solve(cov, diff.T).T
                maha = np.sum(diff * solved, axis=1)
                out[:, j] = -0.5 * (const + logdet + maha)
            elif self.covariance_type == "diag":
                var = self.covariances_[j]
                out[:, j] = -0.5 * (const + np.sum(np.log(var))
                                    + np.sum(diff ** 2 / var, axis=1))
            else:
                var = float(self.covariances_[j])
                out[:, j] = -0.5 * (const + d * math.log(var)
                                    + np.sum(diff ** 2, axis=1) / var)
        return out

    def _e_step(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        log_resp = self._log_gaussian(X) + np.log(np.maximum(self.weights_, _EPS))
        log_norm = np.logaddexp.reduce(log_resp, axis=1)
        resp = np.exp(log_resp - log_norm[:, None])
        return resp, float(np.mean(log_norm))

    def _single_fit(self, X: np.ndarray, seed: int):
        n, d = X.shape
        km = KMeans(n_clusters=self.n_components, n_init=4, random_state=seed)
        labels = km.fit_predict(X)
        resp = _one_hot(labels, self.n_components) + 0.01
        resp = resp / np.sum(resp, axis=1, keepdims=True)
        prev_ll = -math.inf
        lower_bounds: list[float] = []
        for iteration in range(1, self.max_iter + 1):
            nk = np.sum(resp, axis=0) + 10.0 * _EPS
            self.weights_ = nk / n
            self.means_ = (resp.T @ X) / nk[:, None]
            self.covariances_ = self._estimate_covariances(X, resp, self.means_, nk)
            resp, ll = self._e_step(X)
            lower_bounds.append(ll)
            if abs(ll - prev_ll) < self.tol:
                prev_ll = ll
                break
            prev_ll = ll
        return prev_ll, iteration, lower_bounds

    def fit(self, X: Any) -> "GaussianMixture":
        X = _as_2d_float(X)
        if self.n_components > X.shape[0]:
            raise ValueError("n_components cannot exceed n_samples")
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            seed = int(rng.integers(0, 2 ** 31 - 1))
            ll, n_iter, bounds = self._single_fit(X, seed)
            snapshot = (ll, n_iter, bounds, self.weights_.copy(),
                        self.means_.copy(), self.covariances_.copy())
            if best is None or ll > best[0]:
                best = snapshot
        (self.lower_bound_, self.n_iter_, self.lower_bounds_,
         self.weights_, self.means_, self.covariances_) = best
        self.converged_ = self.n_iter_ < self.max_iter
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        _check_fitted(self, ["means_"])
        resp, _ll = self._e_step(_as_2d_float(X))
        return resp

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def fit_predict(self, X: Any) -> np.ndarray:
        return self.fit(X).predict(X)

    def score(self, X: Any) -> float:
        """Mean log-likelihood per sample."""
        _check_fitted(self, ["means_"])
        _resp, ll = self._e_step(_as_2d_float(X))
        return ll

    def _n_parameters(self) -> int:
        d, k = self.n_features_in_, self.n_components
        if self.covariance_type == "full":
            cov_params = k * d * (d + 1) // 2
        elif self.covariance_type == "diag":
            cov_params = k * d
        else:
            cov_params = k
        return (k - 1) + k * d + cov_params

    def bic(self, X: Any) -> float:
        X = _as_2d_float(X)
        return float(-2.0 * self.score(X) * X.shape[0]
                     + self._n_parameters() * math.log(X.shape[0]))

    def aic(self, X: Any) -> float:
        X = _as_2d_float(X)
        return float(-2.0 * self.score(X) * X.shape[0]
                     + 2.0 * self._n_parameters())


# --------------------------------------------------------------------------- #
# Benchmark on synthetic data
# --------------------------------------------------------------------------- #
def _timed_fit_predict(model: Any, X_train, y_train, X_test) -> tuple[Any, float]:
    start = time.perf_counter()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return pred, time.perf_counter() - start


def run_classical_benchmark(random_state: int = 42,
                            output_path: Optional[str | Path] = None) -> dict:
    """Benchmark every estimator on generated (synthetic) datasets.

    Returns a JSON-serialisable dict and, when ``output_path`` is given,
    writes it there.  All data are generated in-process with a fixed seed;
    the payload says so explicitly so the numbers are never mistaken for
    real-world results.
    """
    seed = random_state
    results: dict[str, Any] = {
        "benchmark": "classical_ml_synthetic",
        "data_origin": "synthetic (generated in-process; not real-world data)",
        "random_state": seed,
        "numpy_version": np.__version__,
        "classification": {},
        "regression": {},
        "unsupervised": {},
    }

    datasets = {
        "moons": make_moons(600, noise=0.22, random_state=seed),
        "circles": make_circles(600, noise=0.08, factor=0.45, random_state=seed),
        "blobs": make_blobs(600, centers=3, cluster_std=1.1, random_state=seed),
        "xor": make_xor(600, noise=0.35, random_state=seed),
    }

    def classifiers() -> dict[str, Any]:
        return {
            "decision_tree_gini": DecisionTreeClassifier(
                criterion="gini", max_depth=6, random_state=seed),
            "decision_tree_entropy_pruned": DecisionTreeClassifier(
                criterion="entropy", ccp_alpha=0.005, random_state=seed),
            "random_forest": RandomForestClassifier(
                n_estimators=60, random_state=seed),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=60, learning_rate=0.12, max_depth=3,
                random_state=seed),
            "svm_rbf": SVMClassifier(C=2.0, kernel="rbf", gamma="scale",
                                     random_state=seed),
            "svm_linear": SVMClassifier(C=1.0, kernel="linear",
                                        random_state=seed),
            "linear_svm_pegasos": LinearSVM(C=1.0, max_iter=300,
                                            random_state=seed),
            "logistic_regression": LogisticRegression(C=1.0, max_iter=600,
                                                      random_state=seed),
            "knn_5": KNeighborsClassifier(n_neighbors=5),
            "gaussian_nb": GaussianNB(),
        }

    for name, (X, y) in datasets.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=True)
        scaler = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
        entry: dict[str, Any] = {
            "n_train": int(X_tr.shape[0]), "n_test": int(X_te.shape[0]),
            "n_classes": int(len(np.unique(y))), "models": {},
        }
        for model_name, model in classifiers().items():
            # Margin/distance models get standardised features; trees do not
            # need it and are measured on the raw coordinates.
            if model_name.startswith(("svm", "linear_svm", "logistic", "knn")):
                pred, elapsed = _timed_fit_predict(model, X_tr_s, y_tr, X_te_s)
            else:
                pred, elapsed = _timed_fit_predict(model, X_tr, y_tr, X_te)
            entry["models"][model_name] = {
                "accuracy": round(accuracy_score(y_te, pred), 4),
                "fit_predict_seconds": round(elapsed, 4),
            }
        results["classification"][name] = entry

    # Regression: one linear problem, one nonlinear problem.
    for name, nonlinear in (("linear", False), ("nonlinear", True)):
        X, y = make_regression(600, n_features=5, noise=0.6,
                               random_state=seed, nonlinear=nonlinear)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                                  random_state=seed)
        scaler = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
        models: dict[str, Any] = {
            "linear_regression": (LinearRegression(), False),
            "ridge_alpha_1": (Ridge(alpha=1.0), False),
            "decision_tree_regressor": (
                DecisionTreeRegressor(max_depth=6, random_state=seed), False),
            "random_forest_regressor": (
                RandomForestRegressor(n_estimators=50, min_samples_leaf=2,
                                          random_state=seed), False),
            "gradient_boosting_regressor": (
                GradientBoostingRegressor(n_estimators=120, learning_rate=0.08,
                                          max_depth=3, random_state=seed), False),
            "knn_regressor": (KNeighborsRegressor(n_neighbors=7), True),
        }
        entry = {"n_train": int(X_tr.shape[0]), "n_test": int(X_te.shape[0]),
                 "models": {}}
        for model_name, (model, needs_scale) in models.items():
            if needs_scale:
                pred, elapsed = _timed_fit_predict(model, X_tr_s, y_tr, X_te_s)
            else:
                pred, elapsed = _timed_fit_predict(model, X_tr, y_tr, X_te)
            entry["models"][model_name] = {
                "r2": round(r2_score(y_te, pred), 4),
                "rmse": round(math.sqrt(mean_squared_error(y_te, pred)), 4),
                "fit_predict_seconds": round(elapsed, 4),
            }
        results["regression"][name] = entry

    # Unsupervised: clustering quality + PCA compression on blobs / a
    # correlated Gaussian cloud.
    X, y = make_blobs(600, centers=3, n_features=4, cluster_std=1.0,
                      random_state=seed)
    km = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(X)
    gmm = GaussianMixture(n_components=3, covariance_type="full",
                          random_state=seed).fit(X)
    results["unsupervised"]["blobs_4d"] = {
        "kmeans_adjusted_rand": round(adjusted_rand_score(y, km.labels_), 4),
        "kmeans_inertia": round(float(km.inertia_), 2),
        "gmm_adjusted_rand": round(adjusted_rand_score(y, gmm.predict(X)), 4),
        "gmm_mean_log_likelihood": round(float(gmm.score(X)), 4),
        "gmm_bic": round(float(gmm.bic(X)), 2),
    }
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(600, 2)) @ np.array([[2.0, 0.0], [0.0, 0.4]])
    mixing = rng.normal(size=(2, 6))
    X_corr = latent @ mixing + rng.normal(0.0, 0.15, size=(600, 6))
    pca = PCA(n_components=2).fit(X_corr)
    results["unsupervised"]["pca_correlated_6d"] = {
        "explained_variance_ratio_2_components": [
            round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cumulative_explained_variance_ratio": round(
            float(np.sum(pca.explained_variance_ratio_)), 4),
        "mean_reconstruction_error": round(
            float(pca.reconstruction_error(X_corr)), 4),
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":  # pragma: no cover - manual benchmark entry point
    _here = Path(__file__).resolve().parent.parent
    _out = _here / "results" / "classical_benchmark.json"
    _payload = run_classical_benchmark(output_path=_out)
    print(f"wrote {_out}")
    for _dataset, _entry in _payload["classification"].items():
        _best = max(_entry["models"].items(), key=lambda kv: kv[1]["accuracy"])
        print(f"  {_dataset}: best {_best[0]} accuracy={_best[1]['accuracy']}")
    for _dataset, _entry in _payload["regression"].items():
        _best = max(_entry["models"].items(), key=lambda kv: kv[1]["r2"])
        print(f"  regression/{_dataset}: best {_best[0]} R2={_best[1]['r2']}")
