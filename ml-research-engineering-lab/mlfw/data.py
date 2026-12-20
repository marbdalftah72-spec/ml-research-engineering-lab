"""Synthetic dataset generators, preprocessing and batching (NumPy only)."""
from __future__ import annotations

import numpy as np

__all__ = [
    "make_blobs", "make_moons", "make_circles", "make_spiral",
    "make_regression", "make_classification", "make_xor",
    "StandardScaler", "MinMaxScaler", "RobustScaler", "OneHotEncoder",
    "LabelEncoder", "SimpleImputer", "DataLoader", "polynomial_features",
    "normalize",
]


def _rng(random_state):
    return np.random.default_rng(random_state)


# ------------------------------------------------------------- generators
def make_blobs(n_samples=100, centers=3, n_features=2, cluster_std=1.0,
               center_box=(-10.0, 10.0), shuffle=True, random_state=None):
    rng = _rng(random_state)
    if isinstance(centers, int):
        centers_arr = rng.uniform(center_box[0], center_box[1],
                                  size=(centers, n_features))
    else:
        centers_arr = np.asarray(centers, dtype=float)
        n_features = centers_arr.shape[1]
    stds = np.broadcast_to(np.asarray(cluster_std, dtype=float), (len(centers_arr),))
    counts = np.full(len(centers_arr), n_samples // len(centers_arr))
    counts[: n_samples % len(centers_arr)] += 1
    X, y = [], []
    for k, (c, n, s) in enumerate(zip(centers_arr, counts, stds)):
        X.append(rng.normal(loc=c, scale=s, size=(n, n_features)))
        y.extend([k] * n)
    X, y = np.vstack(X), np.asarray(y)
    if shuffle:
        idx = rng.permutation(len(y))
        X, y = X[idx], y[idx]
    return X, y


def make_moons(n_samples=100, noise=None, shuffle=True, random_state=None):
    rng = _rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    outer = np.column_stack([np.cos(np.linspace(0, np.pi, n_out)),
                             np.sin(np.linspace(0, np.pi, n_out))])
    inner = np.column_stack([1 - np.cos(np.linspace(0, np.pi, n_in)),
                             1 - np.sin(np.linspace(0, np.pi, n_in)) - 0.5])
    X = np.vstack([outer, inner])
    y = np.array([0] * n_out + [1] * n_in)
    if noise is not None:
        X = X + rng.normal(scale=noise, size=X.shape)
    if shuffle:
        idx = rng.permutation(n_samples)
        X, y = X[idx], y[idx]
    return X, y


def make_circles(n_samples=100, noise=None, factor=0.8, shuffle=True,
                 random_state=None):
    if not 0 < factor < 1:
        raise ValueError("factor must be in (0, 1)")
    rng = _rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    outer = np.column_stack([np.cos(t_out), np.sin(t_out)])
    inner = factor * np.column_stack([np.cos(t_in), np.sin(t_in)])
    X = np.vstack([outer, inner])
    y = np.array([0] * n_out + [1] * n_in)
    if noise is not None:
        X = X + rng.normal(scale=noise, size=X.shape)
    if shuffle:
        idx = rng.permutation(n_samples)
        X, y = X[idx], y[idx]
    return X, y


def make_spiral(n_samples=300, n_classes=2, noise=0.2, random_state=None):
    rng = _rng(random_state)
    per = n_samples // n_classes
    X, y = [], []
    for k in range(n_classes):
        r = np.linspace(0.0, 1.0, per)
        t = np.linspace(k * 4, (k + 1) * 4, per) + rng.normal(scale=noise, size=per)
        X.append(np.column_stack([r * np.sin(t), r * np.cos(t)]))
        y.extend([k] * per)
    X, y = np.vstack(X), np.asarray(y)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def make_regression(n_samples=100, n_features=1, noise=0.0, bias=0.0,
                    coef=None, random_state=None):
    rng = _rng(random_state)
    X = rng.normal(size=(n_samples, n_features))
    true_coef = rng.normal(size=n_features) if coef is None else np.asarray(coef, float)
    y = X @ true_coef + bias
    if noise:
        y = y + rng.normal(scale=noise, size=n_samples)
    return X, y


def make_classification(n_samples=100, n_features=5, n_informative=3,
                        n_classes=2, class_sep=1.0, flip_y=0.01,
                        random_state=None):
    if n_informative > n_features:
        raise ValueError("n_informative cannot exceed n_features")
    rng = _rng(random_state)
    centers = rng.normal(scale=class_sep, size=(n_classes, n_informative)) * 2
    y = rng.integers(0, n_classes, size=n_samples)
    X_inf = centers[y] + rng.normal(size=(n_samples, n_informative))
    X_noise = rng.normal(size=(n_samples, n_features - n_informative))
    X = np.hstack([X_inf, X_noise]) if n_features > n_informative else X_inf
    if flip_y:
        mask = rng.random(n_samples) < flip_y
        y = y.copy()
        y[mask] = rng.integers(0, n_classes, size=int(mask.sum()))
    return X, y


def make_xor(n_samples=100, noise=0.1, random_state=None):
    rng = _rng(random_state)
    X = rng.normal(size=(n_samples, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    if noise:
        X = X + rng.normal(scale=noise, size=X.shape)
    return X, y


# ------------------------------------------------------------ preprocessing
class _BaseScaler:
    def fit(self, X):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        raise NotImplementedError

    def _check(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X


class StandardScaler(_BaseScaler):
    """Zero mean, unit variance (population std, ddof=0)."""

    def __init__(self, with_mean=True, with_std=True):
        self.with_mean, self.with_std = with_mean, with_std

    def fit(self, X):
        X = self._check(X)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        scale = X.std(axis=0) if self.with_std else np.ones(X.shape[1])
        self.scale_ = np.where(scale == 0, 1.0, scale)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return (self._check(X) - self.mean_) / self.scale_

    def inverse_transform(self, X):
        return self._check(X) * self.scale_ + self.mean_


class MinMaxScaler(_BaseScaler):
    def __init__(self, feature_range=(0.0, 1.0)):
        self.feature_range = feature_range

    def fit(self, X):
        X = self._check(X)
        self.data_min_ = X.min(axis=0)
        span = X.max(axis=0) - self.data_min_
        self.scale_ = np.where(span == 0, 1.0, span)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        lo, hi = self.feature_range
        return lo + (self._check(X) - self.data_min_) / self.scale_ * (hi - lo)

    def inverse_transform(self, X):
        lo, hi = self.feature_range
        return (self._check(X) - lo) / (hi - lo) * self.scale_ + self.data_min_


class RobustScaler(_BaseScaler):
    """Median / IQR scaling — resistant to outliers."""

    def fit(self, X):
        X = self._check(X)
        self.center_ = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = q75 - q25
        self.scale_ = np.where(iqr == 0, 1.0, iqr)
        return self

    def transform(self, X):
        return (self._check(X) - self.center_) / self.scale_

    def inverse_transform(self, X):
        return self._check(X) * self.scale_ + self.center_


class LabelEncoder:
    def fit(self, y):
        self.classes_ = np.unique(np.asarray(y))
        self._index = {v: i for i, v in enumerate(self.classes_.tolist())}
        return self

    def transform(self, y):
        try:
            return np.array([self._index[v] for v in np.asarray(y).tolist()])
        except KeyError as exc:
            raise ValueError(f"unseen label: {exc.args[0]!r}") from None

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, codes):
        return self.classes_[np.asarray(codes, dtype=int)]


class OneHotEncoder:
    """One-hot encode one categorical column (1-D) or several (2-D)."""

    def __init__(self, drop_first=False, handle_unknown="error"):
        self.drop_first = drop_first
        self.handle_unknown = handle_unknown

    def fit(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.categories_ = [np.unique(X[:, j]) for j in range(X.shape[1])]
        self._index = [{v: i for i, v in enumerate(c.tolist())}
                       for c in self.categories_]
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        blocks = []
        for j, cats in enumerate(self.categories_):
            block = np.zeros((len(X), len(cats)))
            for i, v in enumerate(X[:, j].tolist()):
                if v in self._index[j]:
                    block[i, self._index[j][v]] = 1.0
                elif self.handle_unknown != "ignore":
                    raise ValueError(f"unseen category: {v!r}")
            blocks.append(block[:, 1:] if self.drop_first else block)
        return np.hstack(blocks) if blocks else np.empty((len(X), 0))

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = np.asarray(Z)
        out, start = [], 0
        for cats in self.categories_:
            width = len(cats) - (1 if self.drop_first else 0)
            block = Z[:, start:start + width]
            start += width
            if self.drop_first:
                block = np.column_stack([1 - block.sum(axis=1), block])
            out.append(cats[np.argmax(block, axis=1)])
        return np.column_stack(out) if len(out) > 1 else out[0]


class SimpleImputer:
    def __init__(self, strategy="mean"):
        if strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ValueError(f"unknown strategy {strategy!r}")
        self.strategy = strategy

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.strategy == "mean":
            self.statistics_ = np.nanmean(X, axis=0)
        elif self.strategy == "median":
            self.statistics_ = np.nanmedian(X, axis=0)
        elif self.strategy == "constant":
            self.statistics_ = np.zeros(X.shape[1])
        else:
            self.statistics_ = np.array([
                np.bincount(X[~np.isnan(X[:, j])].astype(int)).argmax()
                if np.any(~np.isnan(X[:, j])) else 0.0
                for j in range(X.shape[1])], dtype=float)
        self.statistics_ = np.where(np.isnan(self.statistics_), 0.0, self.statistics_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        rows, cols = np.where(np.isnan(X))
        X[rows, cols] = self.statistics_[cols]
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def normalize(X, norm="l2", axis=1):
    X = np.asarray(X, dtype=float)
    if norm == "l2":
        denom = np.linalg.norm(X, axis=axis, keepdims=True)
    elif norm == "l1":
        denom = np.sum(np.abs(X), axis=axis, keepdims=True)
    elif norm == "max":
        denom = np.max(np.abs(X), axis=axis, keepdims=True)
    else:
        raise ValueError(f"unknown norm {norm!r}")
    return np.divide(X, denom, out=np.zeros_like(X), where=denom != 0)


def polynomial_features(X, degree=2, include_bias=True):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    cols = [np.ones(len(X))] if include_bias else []
    cols.extend(X[:, j] for j in range(X.shape[1]))
    if degree >= 2:
        for i in range(X.shape[1]):
            for j in range(i, X.shape[1]):
                cols.append(X[:, i] * X[:, j])
    if degree >= 3:
        for i in range(X.shape[1]):
            for j in range(i, X.shape[1]):
                for k in range(j, X.shape[1]):
                    cols.append(X[:, i] * X[:, j] * X[:, k])
    return np.column_stack(cols)


# ---------------------------------------------------------------- batching
class DataLoader:
    """Iterate mini-batches ``(X_batch, y_batch)`` (or X only if y=None).

    A fresh shuffle order is drawn each epoch when ``shuffle=True``; the
    internal RNG advances, so successive epochs differ but the whole
    sequence is reproducible from ``seed``.
    """

    def __init__(self, X, y=None, batch_size=32, shuffle=False,
                 drop_last=False, seed=None):
        self.X = np.asarray(X)
        self.y = None if y is None else np.asarray(y)
        if self.y is not None and len(self.y) != len(self.X):
            raise ValueError("X and y length mismatch")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._rng = _rng(seed)

    def __len__(self):
        n = len(self.X)
        full = n // self.batch_size
        return full if self.drop_last or n % self.batch_size == 0 else full + 1

    def __iter__(self):
        idx = np.arange(len(self.X))
        if self.shuffle:
            self._rng.shuffle(idx)
        for start in range(0, len(idx), self.batch_size):
            batch = idx[start:start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                break
            if self.y is None:
                yield self.X[batch]
            else:
                yield self.X[batch], self.y[batch]
