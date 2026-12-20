"""Hyperparameter search (grid / random) and early stopping."""
from __future__ import annotations

import copy
import itertools

import numpy as np

from .validation import _resolve_cv, _score, clone

__all__ = [
    "ParameterGrid", "ParameterSampler", "GridSearchCV",
    "RandomizedSearchCV", "EarlyStopping",
]


class ParameterGrid:
    """Cartesian product of ``{name: [values]}`` (or list of such dicts)."""

    def __init__(self, param_grid):
        self.param_grid = param_grid

    def __iter__(self):
        grids = self.param_grid if isinstance(self.param_grid, list) \
            else [self.param_grid]
        for grid in grids:
            if not grid:
                yield {}
                continue
            keys = sorted(grid)
            for values in itertools.product(*(grid[k] for k in keys)):
                yield dict(zip(keys, values))

    def __len__(self):
        return sum(1 for _ in self)


class ParameterSampler:
    """Sample ``n_iter`` combos; values may be lists or ``callable(rng)``."""

    def __init__(self, param_distributions, n_iter=10, random_state=None):
        self.param_distributions = param_distributions
        self.n_iter = int(n_iter)
        self.random_state = random_state

    def __iter__(self):
        rng = np.random.default_rng(self.random_state)
        dists = self.param_distributions
        if isinstance(dists, list):  # pick a sub-grid per draw
            for _ in range(self.n_iter):
                yield from ParameterSampler(
                    dists[rng.integers(len(dists))], 1,
                    random_state=int(rng.integers(2 ** 31)))
            return
        for _ in range(self.n_iter):
            params = {}
            for name, dist in dists.items():
                if callable(dist):
                    params[name] = dist(rng)
                elif isinstance(dist, (list, tuple, np.ndarray)):
                    params[name] = dist[rng.integers(len(dist))]
                else:
                    params[name] = dist
            yield params

    def __len__(self):
        return self.n_iter


def _set_params(estimator, params):
    if callable(getattr(estimator, "set_params", None)):
        estimator.set_params(**params)
    else:
        for k, v in params.items():
            setattr(estimator, k, v)
    return estimator


class _BaseSearch:
    """Shared CV evaluation; subclasses supply candidate parameters."""

    def __init__(self, estimator, cv=5, scoring=None, refit=True):
        self.estimator, self.cv, self.scoring, self.refit = \
            estimator, cv, scoring, refit

    def _candidates(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        splitter = _resolve_cv(self.cv, y)
        splits = list(splitter.split(X, y))
        self.cv_results_ = []
        for params in self._candidates():
            scores = []
            for train_idx, test_idx in splits:
                est = _set_params(clone(self.estimator), copy.deepcopy(params))
                est.fit(X[train_idx], y[train_idx])
                scores.append(_score(est, X[test_idx], y[test_idx], self.scoring))
            self.cv_results_.append({
                "params": copy.deepcopy(params),
                "scores": np.asarray(scores),
                "mean_test_score": float(np.mean(scores)),
                "std_test_score": float(np.std(scores)),
            })
        if not self.cv_results_:
            raise ValueError("empty parameter search space")
        best = int(np.argmax([r["mean_test_score"] for r in self.cv_results_]))
        self.best_index_ = best
        self.best_params_ = self.cv_results_[best]["params"]
        self.best_score_ = self.cv_results_[best]["mean_test_score"]
        if self.refit:
            self.best_estimator_ = _set_params(
                clone(self.estimator), copy.deepcopy(self.best_params_))
            self.best_estimator_.fit(X, y)
        return self

    def _check_fitted(self):
        if not hasattr(self, "best_estimator_"):
            raise RuntimeError("search is not fitted (or refit=False)")

    def predict(self, X):
        self._check_fitted()
        return self.best_estimator_.predict(X)

    def score(self, X, y):
        self._check_fitted()
        return _score(self.best_estimator_, np.asarray(X), np.asarray(y),
                      self.scoring)


class GridSearchCV(_BaseSearch):
    def __init__(self, estimator, param_grid, cv=5, scoring=None, refit=True):
        super().__init__(estimator, cv=cv, scoring=scoring, refit=refit)
        self.param_grid = param_grid

    def _candidates(self):
        return list(ParameterGrid(self.param_grid))


class RandomizedSearchCV(_BaseSearch):
    def __init__(self, estimator, param_distributions, n_iter=10, cv=5,
                 scoring=None, refit=True, random_state=None):
        super().__init__(estimator, cv=cv, scoring=scoring, refit=refit)
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.random_state = random_state

    def _candidates(self):
        return list(ParameterSampler(self.param_distributions,
                                     n_iter=self.n_iter,
                                     random_state=self.random_state))


class EarlyStopping:
    """Stop when a monitored metric stops improving.

    Usable standalone (``if es(value): break``) or as a Trainer callback
    via ``on_epoch_end(epoch, logs)``.  With ``restore_best_weights`` and a
    model exposing ``state_dict``/``__dict__``, the best snapshot is kept
    in ``best_state_`` and restored by :meth:`restore`.
    """

    def __init__(self, monitor="val_loss", patience=5, min_delta=0.0,
                 mode="auto", restore_best_weights=False, baseline=None):
        if mode not in ("auto", "min", "max"):
            raise ValueError("mode must be 'auto', 'min' or 'max'")
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = ("max" if any(s in monitor for s in
                    ("acc", "auc", "f1", "r2", "score")) else "min") \
            if mode == "auto" else mode
        self.restore_best_weights = restore_best_weights
        self.baseline = baseline
        self.reset()

    def reset(self):
        self.best = self.baseline
        self.best_epoch = -1
        self.wait = 0
        self.stopped_epoch = -1
        self.best_state_ = None
        self._epoch = -1

    def _improved(self, value) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def __call__(self, value, model=None) -> bool:
        """Feed one metric value; returns True when training should stop."""
        self._epoch += 1
        if self._improved(value):
            self.best, self.best_epoch, self.wait = value, self._epoch, 0
            if self.restore_best_weights and model is not None:
                self.best_state_ = copy.deepcopy(
                    model.state_dict() if callable(getattr(model, "state_dict", None))
                    else vars(model))
            return False
        self.wait += 1
        if self.wait >= self.patience:
            self.stopped_epoch = self._epoch
            return True
        return False

    # Trainer-callback interface -------------------------------------------
    def on_train_begin(self, trainer=None, logs=None):
        self.reset()

    def on_epoch_end(self, epoch, logs=None, trainer=None) -> bool:
        logs = logs or {}
        if self.monitor not in logs:
            return False
        model = getattr(trainer, "model", None) if trainer is not None else None
        stop = self(logs[self.monitor], model=model)
        if stop and self.restore_best_weights and model is not None:
            self.restore(model)
        return stop

    def restore(self, model):
        if self.best_state_ is None:
            return model
        state = copy.deepcopy(self.best_state_)
        if callable(getattr(model, "load_state_dict", None)):
            model.load_state_dict(state)
        else:
            vars(model).update(state)
        return model
