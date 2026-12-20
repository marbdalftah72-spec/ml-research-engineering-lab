"""Tests for mlfw metrics / validation / search / trainer / serialize / data."""
import json
import os
import sys

import numpy as np
try:
    import pytest
except ModuleNotFoundError:  # minimal shim so unittest can run this file
    import contextlib
    import math as _math
    import types as _types

    class _Approx:
        def __init__(self, expected, rel=None, abs=None):
            self.expected, self.rel, self.abs = expected, rel, abs

        def __eq__(self, actual):
            return _math.isclose(actual, self.expected,
                                 rel_tol=self.rel if self.rel is not None else 1e-6,
                                 abs_tol=self.abs if self.abs is not None else 1e-12)

        __req__ = __eq__

    @contextlib.contextmanager
    def _raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"DID NOT RAISE {exc}")

    pytest = _types.SimpleNamespace(approx=_Approx, raises=_raises)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlfw import data as D
from mlfw import metrics as M
from mlfw import serialize as S
from mlfw.search import (EarlyStopping, GridSearchCV, ParameterGrid,
                         ParameterSampler, RandomizedSearchCV)
from mlfw.trainer import (EarlyStoppingCallback, History, LambdaCallback,
                          ModelCheckpoint, ReduceLROnPlateau, Trainer,
                          clip_grad_norm)
from mlfw.validation import (KFold, LeaveOneOut, ShuffleSplit,
                             StratifiedKFold, clone, cross_val_score,
                             cross_validate, train_test_split)


# ------------------------------------------------------------ dummy models
class MajorityClassifier:
    def __init__(self, bias=0):
        self.bias = bias

    def get_params(self):
        return {"bias": self.bias}

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.label_ = vals[np.argmax(counts)]
        return self

    def predict(self, X):
        return np.full(len(X), self.label_)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


class ThresholdClassifier:
    """Predict 1 when X[:, 0] > threshold — searchable single parameter."""

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def get_params(self):
        return {"threshold": self.threshold}

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (np.asarray(X)[:, 0] > self.threshold).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


class MeanRegressor:
    def __init__(self, offset=0.0):
        self.offset = offset

    def get_params(self):
        return {"offset": self.offset}

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_ + self.offset)


class LinearGD:
    """Mini-batch gradient descent linear regression (partial_fit)."""

    def __init__(self, lr=0.05):
        self.lr = lr
        self.w = None
        self.b = 0.0

    def _init(self, n):
        if self.w is None:
            self.w = np.zeros(n)

    def partial_fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self._init(X.shape[1])
        err = X @ self.w + self.b - y
        grad_w = 2 * X.T @ err / len(y)
        self.w -= self.lr * grad_w
        self.b -= self.lr * 2 * err.mean()
        return float(np.mean(err ** 2))

    def predict(self, X):
        X = np.asarray(X, float)
        self._init(X.shape[1])
        return X @ self.w + self.b

    def state_dict(self):
        return {"w": self.w, "b": self.b, "lr": self.lr}

    def load_state_dict(self, state):
        self.w, self.b, self.lr = state["w"], state["b"], state["lr"]


class SGD:
    def __init__(self, lr=0.1):
        self.lr = lr


# ------------------------------------------------------------------ metrics
def test_accuracy():
    assert M.accuracy_score([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75
    assert M.accuracy_score([1, 0], [1, 1], normalize=False) == 1


def test_accuracy_length_mismatch():
    with pytest.raises(ValueError):
        M.accuracy_score([1, 0], [1])


def test_confusion_matrix():
    cm = M.confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 1, 2])
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]


def test_confusion_matrix_normalized():
    cm = M.confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], normalize="true")
    assert np.allclose(cm.sum(axis=1), 1.0)
    assert cm[0, 0] == 0.5


def test_precision_recall_f1_binary():
    y, p = [1, 1, 0, 0, 1], [1, 0, 0, 1, 1]
    assert M.precision_score(y, p) == pytest.approx(2 / 3)
    assert M.recall_score(y, p) == pytest.approx(2 / 3)
    assert M.f1_score(y, p) == pytest.approx(2 / 3)


def test_prf_macro_and_weighted():
    y, p = [0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]
    assert 0 < M.f1_score(y, p, average="macro") < 1
    assert 0 < M.f1_score(y, p, average="weighted") < 1
    prec, rec, f1, sup = M.precision_recall_fscore_support(y, p, average=None)
    assert len(prec) == 3 and sup.sum() == 6


def test_prf_micro_equals_accuracy():
    y, p = [0, 1, 2, 2, 1], [0, 2, 2, 1, 1]
    assert M.f1_score(y, p, average="micro") == pytest.approx(
        M.accuracy_score(y, p))


def test_zero_division():
    assert M.precision_score([0, 0], [0, 0], zero_division=0.0) == 0.0


def test_balanced_accuracy():
    # recall per class: 1.0 and 0.5 -> 0.75 despite 3/4 accuracy
    assert M.balanced_accuracy_score([0, 0, 0, 1], [0, 0, 0, 0]) == 0.5


def test_roc_auc_perfect_and_random():
    assert M.roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.roc_auc_score([0, 1], [0.5, 0.5]) == 0.5  # ties
    assert M.roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_roc_auc_known_value():
    # pairs: pos scores .35,.8 vs neg .1,.4 -> 3 of 4 correct
    assert M.roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75


def test_roc_auc_multiclass():
    y = [0, 1, 2, 0, 1, 2]
    scores = np.eye(3)[y] * 0.8 + 0.1
    assert M.roc_auc_score(y, scores) == 1.0
    assert M.roc_auc_score(y, scores, average=None).shape == (3,)


def test_roc_curve_endpoints():
    fpr, tpr, thr = M.roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert fpr[0] == 0 and tpr[0] == 0
    assert fpr[-1] == 1 and tpr[-1] == 1


def test_precision_recall_curve():
    prec, rec, thr = M.precision_recall_curve([0, 1, 1], [0.1, 0.9, 0.8])
    assert rec[-1] == 1.0 and len(prec) == len(thr)


def test_log_loss():
    assert M.log_loss([1, 0], [0.9, 0.1]) == pytest.approx(-np.log(0.9))
    assert M.log_loss([0, 1], [[0.9, 0.1], [0.2, 0.8]]) == pytest.approx(
        -(np.log(0.9) + np.log(0.8)) / 2)


def test_classification_report():
    rep = M.classification_report([0, 1, 1], [0, 1, 0], output_dict=True)
    assert rep["accuracy"] == pytest.approx(2 / 3)
    assert "macro avg" in rep and rep["1"]["support"] == 2
    assert "precision" in M.classification_report([0, 1], [0, 1])


def test_matthews_and_kappa():
    assert M.matthews_corrcoef([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0
    assert M.cohen_kappa_score([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0
    assert M.cohen_kappa_score([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)


def test_regression_metrics():
    y, p = [1.0, 2.0, 3.0], [1.0, 2.0, 5.0]
    assert M.mean_absolute_error(y, p) == pytest.approx(2 / 3)
    assert M.mean_squared_error(y, p) == pytest.approx(4 / 3)
    assert M.root_mean_squared_error(y, p) == pytest.approx(np.sqrt(4 / 3))
    assert M.median_absolute_error(y, p) == 0.0
    assert M.max_error(y, p) == 2.0


def test_r2():
    assert M.r2_score([1, 2, 3], [1, 2, 3]) == 1.0
    assert M.r2_score([1, 2, 3], [2, 2, 2]) == 0.0
    assert M.r2_score([5, 5], [5, 5]) == 1.0  # constant y, perfect pred


def test_mape_and_explained_variance():
    assert M.mean_absolute_percentage_error([100, 50], [110, 50]) == \
        pytest.approx(0.05)
    assert M.explained_variance_score([1, 2, 3], [1, 2, 3]) == 1.0


# --------------------------------------------------------------------- data
def test_make_blobs():
    X, y = D.make_blobs(90, centers=3, random_state=0)
    assert X.shape == (90, 2) and set(y) == {0, 1, 2}
    X2, y2 = D.make_blobs(90, centers=3, random_state=0)
    assert np.array_equal(X, X2)  # reproducible


def test_make_moons_and_circles():
    X, y = D.make_moons(100, noise=0.05, random_state=1)
    assert X.shape == (100, 2) and np.bincount(y).tolist() == [50, 50]
    X, y = D.make_circles(80, random_state=1)
    assert X.shape == (80, 2)
    with pytest.raises(ValueError):
        D.make_circles(10, factor=1.5)


def test_make_spiral():
    X, y = D.make_spiral(200, n_classes=2, random_state=0)
    assert X.shape == (200, 2) and set(y) == {0, 1}


def test_make_regression_noiseless():
    X, y = D.make_regression(50, n_features=2, coef=[3.0, -1.0], bias=2.0,
                             random_state=0)
    assert np.allclose(y, X @ [3.0, -1.0] + 2.0)


def test_make_classification_and_xor():
    X, y = D.make_classification(60, n_features=4, n_classes=3, random_state=0)
    assert X.shape == (60, 4) and set(y) <= {0, 1, 2}
    X, y = D.make_xor(40, noise=0.0, random_state=0)
    assert set(y) == {0, 1}


def test_standard_scaler():
    X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    sc = D.StandardScaler()
    Z = sc.fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0), 1)
    assert np.allclose(sc.inverse_transform(Z), X)


def test_minmax_and_robust_scaler():
    X = np.array([[0.0], [5.0], [10.0], [1000.0]])
    mm = D.MinMaxScaler().fit(X)
    assert mm.transform(X).min() == 0 and mm.transform(X).max() == 1
    rb = D.RobustScaler().fit(X)
    assert np.median(rb.transform(X)) == pytest.approx(0.0)
    assert np.allclose(mm.inverse_transform(mm.transform(X)), X)


def test_label_encoder():
    le = D.LabelEncoder().fit(["b", "a", "b", "c"])
    assert le.transform(["a", "c"]).tolist() == [0, 2]
    assert le.inverse_transform([1]).tolist() == ["b"]
    with pytest.raises(ValueError):
        le.transform(["zzz"])


def test_one_hot_encoder():
    enc = D.OneHotEncoder().fit(["red", "green", "blue"])
    Z = enc.transform(["blue", "red"])
    assert Z.tolist() == [[1, 0, 0], [0, 0, 1]]
    assert enc.inverse_transform(Z).tolist() == ["blue", "red"]
    drop = D.OneHotEncoder(drop_first=True).fit(["a", "b", "c"])
    assert drop.transform(["a", "b"]).tolist() == [[0, 0], [1, 0]]


def test_one_hot_unknown_ignore():
    enc = D.OneHotEncoder(handle_unknown="ignore").fit(["a", "b"])
    assert enc.transform(["zzz"]).tolist() == [[0, 0]]


def test_simple_imputer():
    X = np.array([[1.0, np.nan], [3.0, 4.0]])
    out = D.SimpleImputer().fit_transform(X)
    assert not np.isnan(out).any() and out[0, 1] == 4.0


def test_normalize_and_polynomial():
    Z = D.normalize(np.array([[3.0, 4.0]]))
    assert np.linalg.norm(Z) == pytest.approx(1.0)
    P = D.polynomial_features(np.array([[2.0, 3.0]]), degree=2)
    assert P.tolist() == [[1, 2, 3, 4, 6, 9]]


def test_dataloader_batches():
    X, y = np.arange(20).reshape(10, 2), np.arange(10)
    loader = D.DataLoader(X, y, batch_size=3)
    batches = list(loader)
    assert len(loader) == 4 and [len(b[1]) for b in batches] == [3, 3, 3, 1]
    assert len(list(D.DataLoader(X, y, batch_size=3, drop_last=True))) == 3


def test_dataloader_shuffle_reproducible_and_complete():
    X, y = np.arange(50).reshape(25, 2), np.arange(25)
    a = np.concatenate([b[1] for b in D.DataLoader(X, y, 5, shuffle=True, seed=7)])
    b = np.concatenate([b[1] for b in D.DataLoader(X, y, 5, shuffle=True, seed=7)])
    assert np.array_equal(a, b) and sorted(a.tolist()) == list(range(25))


# --------------------------------------------------------------- validation
def test_train_test_split_sizes_and_repro():
    X, y = np.arange(100).reshape(50, 2), np.arange(50)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    assert len(Xte) == 10 and len(Xtr) == 40
    again = train_test_split(X, y, test_size=0.2, random_state=0)
    assert np.array_equal(Xte, again[1])
    assert set(ytr) | set(yte) == set(range(50))


def test_train_test_split_stratify():
    y = np.array([0] * 80 + [1] * 20)
    X = np.zeros((100, 1))
    _, _, _, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                    random_state=0)
    assert np.mean(yte == 1) == pytest.approx(0.2, abs=0.05)


def test_kfold_coverage():
    seen = []
    for train, test in KFold(5).split(np.zeros((20, 1))):
        assert len(train) == 16 and len(test) == 4
        assert not set(train) & set(test)
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(20))


def test_stratified_kfold_proportions():
    y = np.array([0] * 30 + [1] * 10)
    for _, test in StratifiedKFold(5).split(np.zeros((40, 1)), y):
        assert np.sum(y[test] == 1) == 2
    with pytest.raises(ValueError):
        list(StratifiedKFold(5).split(np.zeros((6, 1)), np.array([0] * 5 + [1])))


def test_shuffle_split_and_loo():
    splits = list(ShuffleSplit(3, test_size=0.25, random_state=0)
                  .split(np.zeros((20, 1))))
    assert len(splits) == 3 and all(len(t) == 5 for _, t in splits)
    loo = list(LeaveOneOut().split(np.zeros((4, 1))))
    assert len(loo) == 4 and all(len(t) == 1 for _, t in loo)


def test_clone_is_independent():
    est = ThresholdClassifier(threshold=1.5)
    copy_est = clone(est)
    copy_est.threshold = 9
    assert est.threshold == 1.5 and copy_est is not est


def test_cross_val_score():
    X, y = D.make_blobs(60, centers=2, random_state=0)
    scores = cross_val_score(MajorityClassifier(), X, y, cv=3)
    assert scores.shape == (3,) and np.all((scores >= 0) & (scores <= 1))


def test_cross_val_score_scoring_string_and_callable():
    X = np.random.default_rng(0).normal(size=(40, 2))
    y = X[:, 0] * 2 + 1
    scores = cross_val_score(MeanRegressor(), X, y, cv=4, scoring="r2")
    assert scores.shape == (4,)
    scores = cross_val_score(MeanRegressor(), X, y, cv=4,
                             scoring=lambda e, X_, y_: 0.5)
    assert np.allclose(scores, 0.5)
    with pytest.raises(ValueError):
        cross_val_score(MeanRegressor(), X, y, cv=2, scoring="nope")


def test_cross_validate_train_score():
    X, y = D.make_blobs(60, centers=2, random_state=0)
    out = cross_validate(MajorityClassifier(), X, y, cv=3,
                         return_train_score=True)
    assert out["test_score"].shape == out["train_score"].shape == (3,)


# ------------------------------------------------------------------- search
def test_parameter_grid():
    grid = list(ParameterGrid({"a": [1, 2], "b": ["x", "y", "z"]}))
    assert len(grid) == 6 and {"a": 2, "b": "y"} in grid
    assert len(ParameterGrid([{"a": [1, 2]}, {"b": [3]}])) == 3


def test_parameter_sampler():
    samples = list(ParameterSampler(
        {"lr": lambda rng: float(rng.uniform(0, 1)), "k": [1, 2, 3]},
        n_iter=8, random_state=0))
    assert len(samples) == 8
    assert all(0 <= s["lr"] <= 1 and s["k"] in (1, 2, 3) for s in samples)
    again = list(ParameterSampler(
        {"lr": lambda rng: float(rng.uniform(0, 1)), "k": [1, 2, 3]},
        n_iter=8, random_state=0))
    assert samples == again


def _threshold_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


def test_grid_search_finds_best():
    X, y = _threshold_data()
    search = GridSearchCV(ThresholdClassifier(),
                          {"threshold": [-1.0, 0.0, 0.5, 1.0]}, cv=3)
    search.fit(X, y)
    assert search.best_params_["threshold"] == 0.5
    assert search.best_score_ == pytest.approx(1.0)
    assert len(search.cv_results_) == 4
    assert np.array_equal(search.predict(X), y)


def test_randomized_search():
    X, y = _threshold_data()
    search = RandomizedSearchCV(
        ThresholdClassifier(),
        {"threshold": lambda rng: float(rng.uniform(-1, 2))},
        n_iter=12, cv=3, random_state=0)
    search.fit(X, y)
    assert len(search.cv_results_) == 12
    assert search.best_score_ > 0.9


def test_search_refit_false():
    X, y = _threshold_data()
    search = GridSearchCV(ThresholdClassifier(), {"threshold": [0.5]},
                          cv=2, refit=False).fit(X, y)
    with pytest.raises(RuntimeError):
        search.predict(X)


def test_early_stopping_min_mode():
    es = EarlyStopping(monitor="val_loss", patience=2)
    assert [es(v) for v in [1.0, 0.9, 0.95, 0.96]] == [False, False, False, True]
    assert es.best == 0.9 and es.best_epoch == 1


def test_early_stopping_max_mode_and_min_delta():
    es = EarlyStopping(monitor="val_accuracy", patience=1, min_delta=0.05)
    assert es(0.80) is False
    assert es(0.83) is True  # improvement below min_delta does not count


def test_early_stopping_restore_weights():
    model = LinearGD()
    model.w, model.b = np.array([1.0]), 1.0
    es = EarlyStopping(patience=1, restore_best_weights=True)
    assert es(1.0, model=model) is False
    model.w, model.b = np.array([9.0]), 9.0
    assert es(2.0, model=model) is True
    es.restore(model)
    assert model.w.tolist() == [1.0] and model.b == 1.0


# ------------------------------------------------------------------ trainer
def _regression_data(n=120):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2))
    y = X @ np.array([2.0, -1.0]) + 0.5 + rng.normal(scale=0.05, size=n)
    return X, y


def test_trainer_learns_and_logs_history():
    X, y = _regression_data()
    model = LinearGD(lr=0.1)
    history = Trainer(model, metrics={"mae": M.mean_absolute_error}).fit(
        X, y, epochs=30, batch_size=16, validation_split=0.25, seed=0)
    assert len(history["loss"]) == 30
    assert history["loss"][-1] < history["loss"][0]
    assert "val_loss" in history and "mae" in history
    assert np.allclose(model.w, [2.0, -1.0], atol=0.15)


def test_trainer_validation_data_and_evaluate():
    X, y = _regression_data()
    trainer = Trainer(LinearGD(lr=0.1))
    trainer.fit(X, y, epochs=5, batch_size=32, validation_data=(X, y))
    assert "val_loss" in trainer.history_
    assert trainer.evaluate(X, y)["loss"] >= 0
    assert trainer.predict(X).shape == y.shape


def test_trainer_early_stopping_callback():
    X, y = _regression_data()
    # lr=0 -> loss never improves after epoch 0, patience 2 stops early
    cb = EarlyStoppingCallback(monitor="val_loss", patience=2)
    trainer = Trainer(LinearGD(lr=0.0), callbacks=[cb])
    trainer.fit(X, y, epochs=50, batch_size=32, validation_data=(X, y))
    assert trainer.stopped_early_ and trainer.epochs_run_ <= 4


def test_trainer_history_and_lambda_callbacks():
    X, y = _regression_data(40)
    hist, seen = History(), []
    lam = LambdaCallback(on_epoch_end=lambda e, t, logs: seen.append(e))
    Trainer(LinearGD(), callbacks=[hist, lam]).fit(X, y, epochs=3, batch_size=10)
    assert hist.epoch == [0, 1, 2] and seen == [0, 1, 2]
    assert len(hist.history["loss"]) == 3


def test_model_checkpoint_best_only(tmp_path):
    X, y = _regression_data()
    path = str(tmp_path / "ckpt-{epoch}")
    cb = ModelCheckpoint(path, monitor="val_loss", save_best_only=True)
    Trainer(LinearGD(lr=0.1), callbacks=[cb]).fit(
        X, y, epochs=6, batch_size=32, validation_data=(X, y))
    assert cb.saved_paths
    payload = S.load_checkpoint(cb.saved_paths[-1])
    assert "model_params" in payload and payload["epoch"] is not None


def test_reduce_lr_on_plateau():
    X, y = _regression_data()
    opt = SGD(lr=0.1)
    cb = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1)
    Trainer(LinearGD(lr=0.0), optimizer=opt, callbacks=[cb]).fit(
        X, y, epochs=5, batch_size=32, validation_data=(X, y))
    assert opt.lr < 0.1 and cb.lr_history


def test_trainer_fit_only_model():
    X, y = D.make_blobs(40, centers=2, random_state=0)
    trainer = Trainer(MajorityClassifier(),
                      metrics={"acc": M.accuracy_score})
    history = trainer.fit(X, y, epochs=2)
    assert len(history["acc"]) == 2


def test_clip_grad_norm():
    grads = [np.array([3.0, 4.0])]
    norm = clip_grad_norm(grads, max_norm=1.0)
    assert norm == pytest.approx(5.0)
    assert np.linalg.norm(grads[0]) == pytest.approx(1.0)
    small = [np.array([0.1])]
    clip_grad_norm(small, max_norm=1.0)
    assert small[0].tolist() == [0.1]


# --------------------------------------------------------------- serialize
def test_save_load_model_roundtrip(tmp_path):
    model = LinearGD(lr=0.2)
    model.w, model.b = np.array([1.5, -2.5]), 0.75
    path = str(tmp_path / "model")
    S.save_model(model, path)
    assert os.path.exists(path + ".json") and os.path.exists(path + ".npz")
    loaded = S.load_model(path, model_class=LinearGD)
    assert np.allclose(loaded.w, model.w) and loaded.b == 0.75
    assert loaded.lr == 0.2


def test_load_model_artifact_without_class(tmp_path):
    path = str(tmp_path / "m")
    S.save_model(ThresholdClassifier(threshold=0.3), path)
    artifact = S.load_model(path)
    assert artifact.class_name == "ThresholdClassifier"
    assert artifact.params["threshold"] == 0.3
    assert artifact.metadata["format_version"] == S.FORMAT_VERSION


def test_save_load_nested_params(tmp_path):
    params = {"layers": [{"w": np.eye(2), "act": "relu"}, {"w": np.ones(3)}],
              "config": {"lr": 0.01, "shape": (4, 5), "name": "net",
                         "flag": True, "none": None}}
    path = str(tmp_path / "nested.json")  # .json suffix = stem
    S.save_params(params, path)
    loaded, meta = S.load_params(path)
    assert np.array_equal(loaded["layers"][0]["w"], np.eye(2))
    assert loaded["config"]["shape"] == (4, 5)
    assert loaded["config"]["flag"] is True and loaded["config"]["none"] is None


def test_serialize_rejects_unserializable(tmp_path):
    with pytest.raises(S.SerializationError):
        S.save_params({"fn": lambda x: x}, str(tmp_path / "bad"))


def test_load_missing_and_bad_version(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.load_model(str(tmp_path / "missing"))
    path = str(tmp_path / "v")
    S.save_params({"a": 1}, path)
    with open(path + ".json") as fh:
        payload = json.load(fh)
    payload["metadata"]["format_version"] = "99.0"
    with open(path + ".json", "w") as fh:
        json.dump(payload, fh)
    with pytest.raises(S.SerializationError):
        S.load_params(path)


def test_checkpoint_roundtrip_restores_model(tmp_path):
    model = LinearGD()
    model.w, model.b = np.array([3.0, 4.0]), 1.0
    path = str(tmp_path / "ckpt")
    S.save_checkpoint(path, model=model, epoch=7,
                      history={"loss": [0.5, 0.2]},
                      optimizer_state={"lr": 0.01})
    fresh = LinearGD()
    payload = S.load_checkpoint(path, model=fresh)
    assert payload["epoch"] == 7 and payload["history"]["loss"] == [0.5, 0.2]
    assert np.allclose(fresh.w, [3.0, 4.0]) and fresh.b == 1.0


def test_fitted_estimator_params_saved(tmp_path):
    X, y = D.make_blobs(30, centers=2, random_state=0)
    est = MajorityClassifier().fit(X, y)
    path = str(tmp_path / "maj")
    S.save_model(est, path)
    loaded = S.load_model(path, model_class=MajorityClassifier)
    assert loaded.label_ == est.label_
    assert np.array_equal(loaded.predict(X), est.predict(X))


# unittest bridge: expose the pytest-style functions to unittest discovery
import inspect as _inspect
import tempfile as _tempfile
import unittest as _unittest
from pathlib import Path as _Path


class TestTraining(_unittest.TestCase):
    pass


def _make(fn):
    def run(self):
        if "tmp_path" in _inspect.signature(fn).parameters:
            with _tempfile.TemporaryDirectory() as d:
                fn(_Path(d))
        else:
            fn()
    return run


for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(TestTraining, _name, _make(_fn))
