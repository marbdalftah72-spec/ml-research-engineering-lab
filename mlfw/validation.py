"""Train/test splitting and cross-validation (NumPy only).

Estimators are duck-typed: anything with ``fit(X, y)`` and ``predict(X)``
(and optionally ``score(X, y)`` / ``get_params`` / ``set_params``) works.
Cloning uses ``get_params`` reconstruction when available, else deepcopy.
"""
from __future__ import annotations

import copy
import inspect

import numpy as np

from .metrics import SCORERS

__all__ = [
    "train_test_split", "KFold", "StratifiedKFold", "ShuffleSplit",
    "LeaveOneOut", "cross_val_score", "cross_validate", "clone",
]


def clone(estimator):
    """Return a fresh, unfitted copy of an estimator."""
    get_params = getattr(estimator, "get_params", None)
    if callable(get_params):
        try:
            params = get_params()
            sig = inspect.signature(type(estimator).__init__)
            init_params = {k: copy.deepcopy(v) for k, v in params.items()
                           if k in sig.parameters}
            return type(estimator)(**init_params)
        except Exception:
            pass  # fall through to deepcopy
    return copy.deepcopy(estimator)


def _rng(seed):
    return np.random.default_rng(seed)


def train_test_split(*arrays, test_size=0.25, train_size=None, shuffle=True,
                     stratify=None, random_state=None):
    """Split arrays into train/test. Returns [X_train, X_test, y_train, ...]."""
    if not arrays:
        raise ValueError("at least one array is required")
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays must have the same length")
    if isinstance(test_size, float):
        if not 0 < test_size < 1:
            raise ValueError("float test_size must be in (0, 1)")
        n_test = int(np.ceil(test_size * n))
    else:
        n_test = int(test_size)
    if train_size is None:
        n_train = n - n_test
    elif isinstance(train_size, float):
        n_train = int(np.floor(train_size * n))
    else:
        n_train = int(train_size)
    if n_train <= 0 or n_test <= 0 or n_train + n_test > n:
        raise ValueError(f"invalid split sizes train={n_train} test={n_test} n={n}")
    rng = _rng(random_state)
    if stratify is not None:
        y = np.asarray(stratify)
        if len(y) != n:
            raise ValueError("stratify length mismatch")
        test_idx, train_idx = [], []
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            if shuffle:
                idx = rng.permutation(idx)
            k = int(round(len(idx) * n_test / n))
            k = min(max(k, 1), len(idx) - 1) if len(idx) > 1 else 0
            test_idx.extend(idx[:k].tolist())
            train_idx.extend(idx[k:].tolist())
        # Trim/pad to exact sizes deterministically if rounding drifted.
        test_idx, train_idx = np.array(test_idx), np.array(train_idx)
        if len(test_idx) > n_test:
            extra = test_idx[n_test:]
            test_idx, train_idx = test_idx[:n_test], np.concatenate([train_idx, extra])
        elif len(test_idx) < n_test:
            need = n_test - len(test_idx)
            test_idx = np.concatenate([test_idx, train_idx[:need]])
            train_idx = train_idx[need:]
        train_idx = train_idx[:n_train]
    else:
        idx = rng.permutation(n) if shuffle else np.arange(n)
        test_idx, train_idx = idx[:n_test], idx[n_test:n_test + n_train]
    out = []
    for a in arrays:
        arr = np.asarray(a)
        out.extend([arr[train_idx], arr[test_idx]])
    return out


class KFold:
    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits, self.shuffle, self.random_state = n_splits, shuffle, random_state

    def get_n_splits(self, X=None, y=None):
        return self.n_splits

    def split(self, X, y=None):
        n = len(X)
        if self.n_splits > n:
            raise ValueError("n_splits cannot exceed n_samples")
        idx = np.arange(n)
        if self.shuffle:
            idx = _rng(self.random_state).permutation(n)
        folds = np.array_split(idx, self.n_splits)
        for i in range(self.n_splits):
            test = folds[i]
            train = np.concatenate([folds[j] for j in range(self.n_splits) if j != i])
            yield train, test


class StratifiedKFold:
    """Each fold preserves class proportions (round-robin per class)."""

    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits, self.shuffle, self.random_state = n_splits, shuffle, random_state

    def get_n_splits(self, X=None, y=None):
        return self.n_splits

    def split(self, X, y):
        if y is None:
            raise ValueError("StratifiedKFold requires y")
        y = np.asarray(y)
        rng = _rng(self.random_state)
        fold_of = np.empty(len(y), dtype=int)
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            if len(idx) < self.n_splits:
                raise ValueError(
                    f"class {cls!r} has {len(idx)} members < n_splits={self.n_splits}")
            if self.shuffle:
                idx = rng.permutation(idx)
            fold_of[idx] = np.arange(len(idx)) % self.n_splits
        for i in range(self.n_splits):
            test = np.where(fold_of == i)[0]
            train = np.where(fold_of != i)[0]
            yield train, test


class ShuffleSplit:
    def __init__(self, n_splits=5, test_size=0.2, random_state=None):
        self.n_splits, self.test_size, self.random_state = n_splits, test_size, random_state

    def get_n_splits(self, X=None, y=None):
        return self.n_splits

    def split(self, X, y=None):
        n = len(X)
        n_test = int(np.ceil(self.test_size * n)) if isinstance(self.test_size, float) \
            else int(self.test_size)
        rng = _rng(self.random_state)
        for _ in range(self.n_splits):
            idx = rng.permutation(n)
            yield idx[n_test:], idx[:n_test]


class LeaveOneOut:
    def get_n_splits(self, X, y=None):
        return len(X)

    def split(self, X, y=None):
        idx = np.arange(len(X))
        for i in idx:
            yield idx[idx != i], np.array([i])


def _resolve_cv(cv, y):
    if hasattr(cv, "split"):
        return cv
    if isinstance(cv, int):
        # Stratify when y looks like a small set of class labels.
        if y is not None and len(np.unique(y)) <= 20 and \
                np.min([np.sum(y == c) for c in np.unique(y)]) >= cv:
            return StratifiedKFold(n_splits=cv)
        return KFold(n_splits=cv)
    raise ValueError("cv must be an int or a splitter with .split()")


def _score(estimator, X, y, scoring):
    if scoring is None:
        if hasattr(estimator, "score"):
            return float(estimator.score(X, y))
        from .metrics import accuracy_score
        return float(accuracy_score(y, estimator.predict(X)))
    if isinstance(scoring, str):
        if scoring not in SCORERS:
            raise ValueError(f"unknown scoring {scoring!r}; choices: {sorted(SCORERS)}")
        return float(SCORERS[scoring](y, estimator.predict(X)))
    return float(scoring(estimator, X, y))


def cross_val_score(estimator, X, y, cv=5, scoring=None) -> np.ndarray:
    X, y = np.asarray(X), np.asarray(y)
    splitter = _resolve_cv(cv, y)
    scores = []
    for train_idx, test_idx in splitter.split(X, y):
        est = clone(estimator)
        est.fit(X[train_idx], y[train_idx])
        scores.append(_score(est, X[test_idx], y[test_idx], scoring))
    return np.asarray(scores, dtype=float)


def cross_validate(estimator, X, y, cv=5, scoring=None, return_train_score=False):
    X, y = np.asarray(X), np.asarray(y)
    splitter = _resolve_cv(cv, y)
    test_scores, train_scores = [], []
    for train_idx, test_idx in splitter.split(X, y):
        est = clone(estimator)
        est.fit(X[train_idx], y[train_idx])
        test_scores.append(_score(est, X[test_idx], y[test_idx], scoring))
        if return_train_score:
            train_scores.append(_score(est, X[train_idx], y[train_idx], scoring))
    result = {"test_score": np.asarray(test_scores)}
    if return_train_score:
        result["train_score"] = np.asarray(train_scores)
    return result
