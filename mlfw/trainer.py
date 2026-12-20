"""Training loop with callbacks, checkpointing and LR scheduling.

Model protocol (first match wins, per mini-batch unless noted):

1. ``model.train_step(X_batch, y_batch, optimizer) -> loss`` (optimizer
   argument omitted if the method takes only ``(X, y)``)
2. ``model.partial_fit(X_batch, y_batch) -> loss | None``
3. ``model.train_epoch(X, y, batch_size=..., optimizer=...) -> loss``
   (called once per epoch instead of per batch)
4. ``model.fit(X, y)`` — full refit each epoch (last resort)

``model.predict(X)`` is used for metric / validation logging.
The optimizer is duck-typed too: only its ``lr`` attribute is touched
(by :class:`ReduceLROnPlateau`); stepping is the model's business.
"""
from __future__ import annotations

import inspect
import time

import numpy as np

from .data import DataLoader
from .metrics import accuracy_score, mean_squared_error
from .search import EarlyStopping
from .serialize import save_checkpoint

__all__ = [
    "Trainer", "Callback", "History", "EarlyStoppingCallback",
    "ModelCheckpoint", "ReduceLROnPlateau", "LambdaCallback",
    "clip_grad_norm",
]


def clip_grad_norm(grads, max_norm: float) -> float:
    """Scale ``grads`` (list of arrays, in place) to ``max_norm``; return norm."""
    total = float(np.sqrt(sum(np.sum(np.asarray(g, dtype=float) ** 2)
                              for g in grads)))
    if total > max_norm and total > 0:
        scale = max_norm / total
        for g in grads:
            g *= scale
    return total


class Callback:
    """Base callback; return True from on_epoch_end to stop training."""

    def on_train_begin(self, trainer, logs=None):
        pass

    def on_epoch_begin(self, epoch, trainer, logs=None):
        pass

    def on_batch_end(self, batch, trainer, logs=None):
        pass

    def on_epoch_end(self, epoch, trainer, logs=None):
        return False

    def on_train_end(self, trainer, logs=None):
        pass


class History(Callback):
    def __init__(self):
        self.history: dict[str, list] = {}
        self.epoch: list[int] = []

    def on_epoch_end(self, epoch, trainer, logs=None):
        self.epoch.append(epoch)
        for k, v in (logs or {}).items():
            self.history.setdefault(k, []).append(v)
        return False


class EarlyStoppingCallback(Callback):
    """Adapter exposing :class:`mlfw.search.EarlyStopping` as a callback."""

    def __init__(self, monitor="val_loss", patience=5, min_delta=0.0,
                 mode="auto", restore_best_weights=False):
        self._es = EarlyStopping(monitor=monitor, patience=patience,
                                 min_delta=min_delta, mode=mode,
                                 restore_best_weights=restore_best_weights)

    @property
    def best_epoch(self):
        return self._es.best_epoch

    @property
    def stopped_epoch(self):
        return self._es.stopped_epoch

    def on_train_begin(self, trainer, logs=None):
        self._es.reset()

    def on_epoch_end(self, epoch, trainer, logs=None):
        return self._es.on_epoch_end(epoch, logs=logs, trainer=trainer)


class ModelCheckpoint(Callback):
    """Save checkpoints via :func:`mlfw.serialize.save_checkpoint`.

    ``filepath`` may contain ``{epoch}`` and log placeholders such as
    ``{val_loss:.4f}``.  With ``save_best_only`` only improvements of
    ``monitor`` are written.
    """

    def __init__(self, filepath, monitor="val_loss", save_best_only=False,
                 mode="auto", save_freq=1):
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.save_freq = int(save_freq)
        self.best = None
        self.saved_paths: list[str] = []

    def _is_best(self, value):
        if self.best is None:
            return True
        mode = self.mode
        if mode == "auto":
            mode = "max" if any(s in self.monitor for s in
                                ("acc", "auc", "f1", "r2", "score")) else "min"
        return value > self.best if mode == "max" else value < self.best

    def on_epoch_end(self, epoch, trainer, logs=None):
        logs = logs or {}
        if (epoch + 1) % self.save_freq != 0:
            return False
        value = logs.get(self.monitor, logs.get("loss"))
        if self.save_best_only:
            if value is None or not self._is_best(value):
                return False
            self.best = value
        path = self.filepath.format(epoch=epoch, **logs)
        save_checkpoint(path, model=trainer.model, epoch=epoch,
                        history=dict(trainer.history_),
                        optimizer_state=_optimizer_state(trainer.optimizer),
                        extra={"logs": {k: float(v) for k, v in logs.items()
                                        if isinstance(v, (int, float))}})
        self.saved_paths.append(path)
        return False


def _optimizer_state(optimizer):
    if optimizer is None:
        return None
    if callable(getattr(optimizer, "state_dict", None)):
        return optimizer.state_dict()
    state = {k: v for k, v in vars(optimizer).items()
             if isinstance(v, (int, float, bool, str)) or isinstance(v, np.ndarray)}
    return state or None


class ReduceLROnPlateau(Callback):
    def __init__(self, monitor="val_loss", factor=0.5, patience=3,
                 min_lr=1e-6, min_delta=0.0, mode="auto"):
        if not 0 < factor < 1:
            raise ValueError("factor must be in (0, 1)")
        self.monitor, self.factor = monitor, factor
        self.patience, self.min_lr, self.min_delta = patience, min_lr, min_delta
        self.mode = mode
        self.best = None
        self.wait = 0
        self.lr_history: list[float] = []

    def _target(self, trainer):
        for obj in (trainer.optimizer, trainer.model):
            if obj is not None and hasattr(obj, "lr"):
                return obj
        return None

    def on_epoch_end(self, epoch, trainer, logs=None):
        logs = logs or {}
        if self.monitor not in logs:
            return False
        value = logs[self.monitor]
        mode = self.mode
        if mode == "auto":
            mode = "max" if any(s in self.monitor for s in
                                ("acc", "auc", "f1", "r2", "score")) else "min"
        improved = self.best is None or (
            value > self.best + self.min_delta if mode == "max"
            else value < self.best - self.min_delta)
        if improved:
            self.best, self.wait = value, 0
            return False
        self.wait += 1
        if self.wait >= self.patience:
            target = self._target(trainer)
            if target is not None:
                target.lr = max(float(target.lr) * self.factor, self.min_lr)
                self.lr_history.append(float(target.lr))
            self.wait = 0
        return False


class LambdaCallback(Callback):
    def __init__(self, on_epoch_end=None, on_train_begin=None,
                 on_train_end=None, on_batch_end=None):
        self._on_epoch_end = on_epoch_end
        self._on_train_begin = on_train_begin
        self._on_train_end = on_train_end
        self._on_batch_end = on_batch_end

    def on_train_begin(self, trainer, logs=None):
        if self._on_train_begin:
            self._on_train_begin(trainer, logs)

    def on_batch_end(self, batch, trainer, logs=None):
        if self._on_batch_end:
            self._on_batch_end(batch, trainer, logs)

    def on_epoch_end(self, epoch, trainer, logs=None):
        if self._on_epoch_end:
            return bool(self._on_epoch_end(epoch, trainer, logs))
        return False

    def on_train_end(self, trainer, logs=None):
        if self._on_train_end:
            self._on_train_end(trainer, logs)


class Trainer:
    def __init__(self, model, optimizer=None, loss_fn=None, metrics=None,
                 callbacks=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metrics = dict(metrics or {})
        self.callbacks = list(callbacks or [])
        self.history_: dict[str, list] = {}
        self.epochs_run_ = 0
        self.stopped_early_ = False

    # -- internals ---------------------------------------------------------
    def _default_loss(self, y, pred):
        y_arr, p_arr = np.asarray(y), np.asarray(pred)
        if np.issubdtype(y_arr.dtype, np.floating) or p_arr.ndim > 1:
            return float(mean_squared_error(
                y_arr.astype(float).ravel(), p_arr.astype(float).ravel()
                if p_arr.size == y_arr.size else p_arr.argmax(axis=1)))
        return float(1.0 - accuracy_score(y_arr, p_arr))

    def _evaluate(self, X, y, prefix=""):
        logs = {}
        if hasattr(self.model, "predict"):
            pred = self.model.predict(X)
            logs[prefix + "loss"] = float(
                self.loss_fn(y, pred)) if self.loss_fn else self._default_loss(y, pred)
            for name, fn in self.metrics.items():
                logs[prefix + name] = float(fn(y, pred))
        return logs

    def _train_batch(self, Xb, yb):
        model = self.model
        if callable(getattr(model, "train_step", None)):
            params = inspect.signature(model.train_step).parameters
            if len(params) >= 3:
                return model.train_step(Xb, yb, self.optimizer)
            return model.train_step(Xb, yb)
        if callable(getattr(model, "partial_fit", None)):
            return model.partial_fit(Xb, yb)
        raise TypeError("model needs train_step, partial_fit, train_epoch or fit")

    def _train_epoch(self, X, y, batch_size, shuffle, seed, epoch):
        model = self.model
        if callable(getattr(model, "train_epoch", None)):
            return model.train_epoch(X, y, batch_size=batch_size,
                                     optimizer=self.optimizer)
        if not (callable(getattr(model, "train_step", None))
                or callable(getattr(model, "partial_fit", None))):
            model.fit(X, y)  # last-resort full refit
            return None
        loader = DataLoader(X, y, batch_size=batch_size, shuffle=shuffle,
                            seed=None if seed is None else seed + epoch)
        total, seen = 0.0, 0
        for batch, (Xb, yb) in enumerate(loader):
            loss = self._train_batch(Xb, yb)
            if loss is not None:
                total += float(loss) * len(yb)
                seen += len(yb)
            for cb in self.callbacks:
                cb.on_batch_end(batch, self, {"loss": loss})
        return total / seen if seen else None

    # -- public ------------------------------------------------------------
    def fit(self, X, y, epochs=10, batch_size=32, validation_data=None,
            validation_split=0.0, shuffle=True, seed=None, verbose=0):
        X, y = np.asarray(X), np.asarray(y)
        if validation_data is None and validation_split:
            if not 0 < validation_split < 1:
                raise ValueError("validation_split must be in (0, 1)")
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(X))
            n_val = int(round(validation_split * len(X)))
            val_idx, train_idx = idx[:n_val], idx[n_val:]
            validation_data = (X[val_idx], y[val_idx])
            X, y = X[train_idx], y[train_idx]
        self.history_ = {}
        self.stopped_early_ = False
        for cb in self.callbacks:
            cb.on_train_begin(self)
        start = time.time()
        for epoch in range(int(epochs)):
            for cb in self.callbacks:
                cb.on_epoch_begin(epoch, self)
            train_loss = self._train_epoch(X, y, batch_size, shuffle, seed, epoch)
            logs = self._evaluate(X, y)
            if train_loss is not None:
                logs["loss"] = float(train_loss)
            if validation_data is not None:
                logs.update(self._evaluate(
                    np.asarray(validation_data[0]),
                    np.asarray(validation_data[1]), prefix="val_"))
            logs["epoch_time"] = time.time() - start
            for k, v in logs.items():
                self.history_.setdefault(k, []).append(v)
            self.epochs_run_ = epoch + 1
            if verbose:
                summary = " ".join(f"{k}={v:.4f}" for k, v in logs.items()
                                   if k != "epoch_time")
                print(f"epoch {epoch + 1}/{epochs} {summary}")
            stop = False
            for cb in self.callbacks:
                if cb.on_epoch_end(epoch, self, logs):
                    stop = True
            if stop:
                self.stopped_early_ = True
                break
        for cb in self.callbacks:
            cb.on_train_end(self, self.history_)
        return self.history_

    def evaluate(self, X, y):
        return self._evaluate(np.asarray(X), np.asarray(y))

    def predict(self, X):
        return self.model.predict(np.asarray(X))
