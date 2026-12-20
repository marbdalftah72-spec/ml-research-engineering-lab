"""Loss functions on NumPy arrays, with manual backward passes.

Interface contract (shared with ``layers.py``; no autograd type assumed)
--------------------------------------------------------------------------------
Every loss is a callable object::

    criterion = CrossEntropyLoss()
    value = criterion.forward(logits, targets)   # float (or array if
                                                 # reduction="none")
    dlogits = criterion.backward()               # d value / d logits,
                                                 # same shape as logits

``backward`` uses the cache from the most recent ``forward`` and returns the
gradient already scaled by the reduction, so it can be fed straight into
``model.backward(dlogits)``.  Functional aliases (``mse_loss`` etc.) return
only the value, for logging/evaluation.

Reductions: ``"mean"`` (default) averages over all elements -- for
cross-entropy, over the batch; ``"sum"`` sums; ``"none"`` returns the
per-element / per-sample loss array and ``backward`` then returns the
gradient of the *sum* of that array (documented per class), which is the
useful convention when weighting samples externally.

Targets
-------
* Regression / BCE / hinge / huber: same shape as the prediction.
* Cross-entropy: either integer class indices of shape ``(N,)`` or a
  probability / one-hot matrix of shape ``(N, num_classes)``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "Loss",
    "MSELoss",
    "MAELoss",
    "L1Loss",
    "HuberLoss",
    "SmoothL1Loss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "HingeLoss",
    "mse_loss",
    "mae_loss",
    "huber_loss",
    "bce_loss",
    "cross_entropy_loss",
    "hinge_loss",
]

_REDUCTIONS = ("mean", "sum", "none")


class Loss:
    """Base class: reduction handling + forward/backward cache protocol."""

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, "
                             f"got {reduction!r}")
        self.reduction = reduction
        self._cache = None

    def forward(self, pred, target):  # pragma: no cover - overridden
        raise NotImplementedError

    def backward(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def __call__(self, pred, target):
        return self.forward(pred, target)

    # -- helpers --------------------------------------------------------------
    def _reduce(self, per_element: np.ndarray):
        if self.reduction == "mean":
            return float(per_element.mean())
        if self.reduction == "sum":
            return float(per_element.sum())
        return per_element

    def _scale(self, count: int) -> float:
        """Gradient multiplier implied by the reduction.

        ``"none"`` deliberately uses the sum convention (scale 1 per element)
        so externally weighted losses can multiply the returned gradient.
        """
        return 1.0 / count if self.reduction == "mean" else 1.0

    def _check_cache(self):
        if self._cache is None:
            raise RuntimeError(f"{type(self).__name__}.backward before forward")
        return self._cache

    @staticmethod
    def _paired(pred, target):
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if pred.shape != target.shape:
            # Allow a scalar / broadcastable target (e.g. all-ones), but never
            # silently broadcast two different non-trivial shapes.
            try:
                target = np.broadcast_to(target, pred.shape).astype(np.float64)
            except ValueError:
                raise ValueError(
                    f"pred shape {pred.shape} != target shape {target.shape}"
                ) from None
        return pred, target


class MSELoss(Loss):
    """Mean squared error: ``mean((pred - target)^2)``."""

    def forward(self, pred, target):
        pred, target = self._paired(pred, target)
        diff = pred - target
        self._cache = diff
        return self._reduce(diff ** 2)

    def backward(self):
        diff = self._check_cache()
        return 2.0 * diff * self._scale(diff.size)


class MAELoss(Loss):
    """Mean absolute error.  Subgradient at 0 is taken as 0."""

    def forward(self, pred, target):
        pred, target = self._paired(pred, target)
        diff = pred - target
        self._cache = diff
        return self._reduce(np.abs(diff))

    def backward(self):
        diff = self._check_cache()
        return np.sign(diff) * self._scale(diff.size)


L1Loss = MAELoss


class HuberLoss(Loss):
    """Huber / smooth-L1 loss with transition point ``delta``:

    ``0.5 * d^2`` for ``|d| <= delta``, else ``delta * (|d| - 0.5 * delta)``.
    Quadratic near zero (smooth), linear in the tails (outlier-robust).
    """

    def __init__(self, delta: float = 1.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = float(delta)

    def forward(self, pred, target):
        pred, target = self._paired(pred, target)
        diff = pred - target
        self._cache = diff
        a = np.abs(diff)
        per_element = np.where(a <= self.delta, 0.5 * diff ** 2,
                               self.delta * (a - 0.5 * self.delta))
        return self._reduce(per_element)

    def backward(self):
        diff = self._check_cache()
        grad = np.where(np.abs(diff) <= self.delta, diff,
                        self.delta * np.sign(diff))
        return grad * self._scale(diff.size)


SmoothL1Loss = HuberLoss


class BCELoss(Loss):
    """Binary cross-entropy from *probabilities* in (0, 1).

    Predictions are clipped to ``[eps, 1-eps]`` for the value; the gradient
    is the exact derivative of the unclipped loss at the clipped point, which
    keeps it finite (if large) at saturated predictions.  Prefer
    :class:`BCEWithLogitsLoss` when the model outputs logits -- it is
    numerically stable and its gradient is simply ``sigmoid(z) - y``.
    """

    def __init__(self, reduction: str = "mean", eps: float = 1e-12) -> None:
        super().__init__(reduction)
        self.eps = float(eps)

    def forward(self, pred, target):
        pred, target = self._paired(pred, target)
        if np.any((target < 0) | (target > 1)):
            raise ValueError("BCE targets must lie in [0, 1]")
        p = np.clip(pred, self.eps, 1.0 - self.eps)
        self._cache = (p, target)
        per_element = -(target * np.log(p) + (1 - target) * np.log(1 - p))
        return self._reduce(per_element)

    def backward(self):
        p, target = self._check_cache()
        grad = (p - target) / (p * (1.0 - p))
        return grad * self._scale(p.size)


class BCEWithLogitsLoss(Loss):
    """Binary cross-entropy from raw logits (stable log-sum-exp form).

    ``loss = max(z,0) - z*y + log(1 + exp(-|z|))`` per element;
    gradient ``sigmoid(z) - y``.  Optional ``pos_weight`` up-weights the
    positive class (scalar or broadcastable array), as in PyTorch:
    ``loss = -(pos_weight*y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z)))``.
    """

    def __init__(self, reduction: str = "mean", pos_weight=None) -> None:
        super().__init__(reduction)
        self.pos_weight = (None if pos_weight is None
                           else np.asarray(pos_weight, dtype=np.float64))

    def forward(self, logits, target):
        z, target = self._paired(logits, target)
        if np.any((target < 0) | (target > 1)):
            raise ValueError("BCE targets must lie in [0, 1]")
        # Stable sigmoid, shared shape with the gradient computation.
        sigmoid = np.empty_like(z)
        pos = z >= 0
        sigmoid[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_z = np.exp(z[~pos])
        sigmoid[~pos] = exp_z / (1.0 + exp_z)
        self._cache = (z, target, sigmoid)
        if self.pos_weight is None:
            per_element = (np.maximum(z, 0.0) - z * target
                           + np.log1p(np.exp(-np.abs(z))))
        else:
            # log(sigmoid(z)) and log(1-sigmoid(z)) without overflow.
            log_p = -np.logaddexp(0.0, -z)
            log_1mp = -np.logaddexp(0.0, z)
            per_element = -(self.pos_weight * target * log_p
                            + (1 - target) * log_1mp)
        return self._reduce(per_element)

    def backward(self):
        z, target, sigmoid = self._check_cache()
        if self.pos_weight is None:
            grad = sigmoid - target
        else:
            # d/dz [-(w*y*log p + (1-y)*log(1-p))] = p*(w*y + 1 - y) - w*y
            grad = sigmoid * (self.pos_weight * target + 1 - target) \
                - self.pos_weight * target
        return grad * self._scale(z.size)


class CrossEntropyLoss(Loss):
    """Softmax cross-entropy from logits ``(N, num_classes)``.

    Targets are integer class indices ``(N,)`` or a target distribution /
    one-hot matrix ``(N, num_classes)``.  ``label_smoothing`` (in [0, 1))
    mixes the target distribution with the uniform distribution.
    Gradient: ``(softmax(logits) - target_distribution) / N`` for mean
    reduction.  Computed with the log-sum-exp trick, so arbitrarily large
    logits are safe.
    """

    def __init__(self, reduction: str = "mean",
                 label_smoothing: float = 0.0) -> None:
        super().__init__(reduction)
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.label_smoothing = float(label_smoothing)

    def _target_distribution(self, logits, target):
        n, num_classes = logits.shape
        target = np.asarray(target)
        if target.ndim == 1:
            idx = target.astype(np.int64)
            if idx.shape != (n,):
                raise ValueError(f"class indices must have shape ({n},), "
                                 f"got {target.shape}")
            if idx.size and (idx.min() < 0 or idx.max() >= num_classes):
                raise IndexError("class index out of range")
            dist = np.zeros((n, num_classes))
            dist[np.arange(n), idx] = 1.0
        elif target.shape == logits.shape:
            dist = target.astype(np.float64)
            if np.any(dist < 0):
                raise ValueError("target distribution must be non-negative")
            row_sums = dist.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError("target distribution rows must sum to > 0")
            dist = dist / row_sums
        else:
            raise ValueError(
                f"target must be class indices (N,) or a distribution "
                f"{logits.shape}, got {target.shape}")
        if self.label_smoothing:
            dist = ((1 - self.label_smoothing) * dist
                    + self.label_smoothing / num_classes)
        return dist

    def forward(self, logits, target):
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2:
            raise ValueError(f"cross-entropy expects logits (N, C), "
                             f"got {logits.shape}")
        dist = self._target_distribution(logits, target)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        log_probs = shifted - np.log(exp.sum(axis=1, keepdims=True))
        per_sample = -(dist * log_probs).sum(axis=1)     # (N,)
        self._cache = (probs, dist)
        if self.reduction == "mean":
            return float(per_sample.mean())
        if self.reduction == "sum":
            return float(per_sample.sum())
        return per_sample

    def backward(self):
        probs, dist = self._check_cache()
        return (probs - dist) * self._scale(probs.shape[0])


class HingeLoss(Loss):
    """Hinge loss ``max(0, margin - y * pred)`` for targets ``y in {-1, +1}``.

    Subgradient is ``-y`` where the margin is violated (strictly), else 0;
    at exactly ``y*pred == margin`` the gradient is taken as 0.
    """

    def __init__(self, margin: float = 1.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        if margin <= 0:
            raise ValueError("margin must be positive")
        self.margin = float(margin)

    def forward(self, pred, target):
        pred, target = self._paired(pred, target)
        if np.any(~np.isin(target, (-1.0, 1.0))):
            raise ValueError("hinge targets must be -1 or +1")
        slack = self.margin - target * pred
        self._cache = (slack, target)
        return self._reduce(np.maximum(slack, 0.0))

    def backward(self):
        slack, target = self._check_cache()
        grad = np.where(slack > 0, -target, 0.0)
        return grad * self._scale(slack.size)


# --------------------------------------------------------------------------- #
# Functional aliases (value only; handy for evaluation / logging)
# --------------------------------------------------------------------------- #
def mse_loss(pred, target, reduction: str = "mean"):
    return MSELoss(reduction)(pred, target)


def mae_loss(pred, target, reduction: str = "mean"):
    return MAELoss(reduction)(pred, target)


def huber_loss(pred, target, delta: float = 1.0, reduction: str = "mean"):
    return HuberLoss(delta, reduction)(pred, target)


def bce_loss(pred, target, reduction: str = "mean", from_logits: bool = False):
    cls = BCEWithLogitsLoss if from_logits else BCELoss
    return cls(reduction)(pred, target)


def cross_entropy_loss(logits, target, reduction: str = "mean",
                       label_smoothing: float = 0.0):
    return CrossEntropyLoss(reduction, label_smoothing)(logits, target)


def hinge_loss(pred, target, margin: float = 1.0, reduction: str = "mean"):
    return HingeLoss(margin, reduction)(pred, target)
