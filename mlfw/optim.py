"""First-order optimizers operating on ``Parameter``-like objects.

Interface contract (no autograd tensor type assumed; see ``layers.py``)
--------------------------------------------------------------------------------
An optimizer is constructed from either

* a flat iterable of parameters -- ``Adam(model.parameters(), lr=1e-3)``, or
* an iterable of *param-group dicts* -- ``[{"params": [...], "lr": 1e-3},
  {"params": [...], "lr": 1e-4, "weight_decay": 0.01}]`` -- where per-group
  values override the constructor defaults.  Learning-rate schedulers
  (``mlfw.schedulers``) read/write ``group["lr"]``.

Each parameter only needs ``.data`` and ``.grad`` ndarrays of the same shape
and a ``zero_grad()`` method (``layers.Parameter`` provides all three, plus
optional ``.requires_grad`` / ``.no_decay`` flags).  ``step()`` updates
``param.data`` **in place** using the current ``param.grad``; it does not
clear gradients -- call ``zero_grad()`` once per training step, before the
backward pass that fills ``.grad``.

Weight decay semantics differ per optimizer and are documented on each class:
SGD / Adam / RMSProp / AdaGrad add ``weight_decay * data`` to the gradient
(classic L2), while AdamW applies decay directly to the weights (decoupled).
With ``respect_no_decay=True`` parameters flagged ``no_decay`` (biases, norm
gains) are exempt; by default decay applies to every parameter in the group,
which is the predictable textbook behaviour.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np

__all__ = [
    "Optimizer",
    "SGD",
    "Adam",
    "AdamW",
    "RMSProp",
    "AdaGrad",
    "clip_grad_norm_",
    "clip_grad_value_",
]


def _is_parameter(obj) -> bool:
    return hasattr(obj, "data") and hasattr(obj, "grad")


class Optimizer:
    """Base class: param-group normalisation, state, zero_grad, state_dict."""

    #: keys each subclass accepts as per-group overrides
    _group_keys: tuple = ("lr", "weight_decay")

    def __init__(self, params, defaults: Dict) -> None:
        self.defaults = dict(defaults)
        self.param_groups: List[Dict] = []
        params = list(params)
        if not params:
            raise ValueError("optimizer got an empty parameter list")
        if _is_parameter(params[0]):
            params = [{"params": params}]
        seen = set()
        for group in params:
            if not isinstance(group, dict) or "params" not in group:
                raise TypeError(
                    "params must be parameters or dicts with a 'params' key")
            merged = dict(self.defaults)
            for key, value in group.items():
                if key != "params" and key not in self._group_keys:
                    raise ValueError(
                        f"{type(self).__name__} got unexpected group key {key!r}; "
                        f"allowed: {self._group_keys}")
                merged[key] = value
            merged["params"] = list(group["params"])
            if not merged["params"]:
                raise ValueError("param group with no parameters")
            for p in merged["params"]:
                if not _is_parameter(p):
                    raise TypeError(f"not a parameter (needs .data/.grad): {p!r}")
                if id(p) in seen:
                    raise ValueError("same parameter appears in two groups")
                seen.add(id(p))
                if np.shape(p.data) != np.shape(p.grad):
                    raise ValueError("parameter data/grad shape mismatch")
            if merged.get("lr", 0) < 0:
                raise ValueError("learning rate must be >= 0")
            self.param_groups.append(merged)
        # Per-parameter algorithm state (momentum buffers, moments, step
        # count), keyed by identity so equal-valued parameters stay distinct.
        self.state: Dict[int, Dict] = {}

    # -- plumbing -------------------------------------------------------------
    def _state_for(self, param) -> Dict:
        return self.state.setdefault(id(param), {"step": 0})

    def parameters(self) -> List:
        return [p for group in self.param_groups for p in group["params"]]

    def zero_grad(self) -> None:
        for p in self.parameters():
            if hasattr(p, "zero_grad"):
                p.zero_grad()
            else:  # duck-typed fallback
                p.grad[...] = 0.0

    def step(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _effective_grad(self, param, group, decoupled: bool = False):
        """Gradient with L2 weight decay folded in (unless decoupled/none)."""
        grad = np.array(param.grad, dtype=np.float64, copy=True)
        wd = group.get("weight_decay", 0.0)
        if wd and not decoupled:
            if not (group.get("respect_no_decay") and getattr(param, "no_decay", False)):
                grad = grad + wd * param.data
        return grad

    def _apply_decoupled_decay(self, param, group) -> None:
        wd = group.get("weight_decay", 0.0)
        if wd and not (group.get("respect_no_decay")
                       and getattr(param, "no_decay", False)):
            param.data -= group["lr"] * wd * param.data

    @staticmethod
    def _trainable(param) -> bool:
        return getattr(param, "requires_grad", True)

    # -- serialisation ----------------------------------------------------------
    def state_dict(self) -> Dict:
        """Snapshot hyper-parameters + per-parameter state (arrays copied).

        Parameters are referenced by position in ``parameters()`` order, so a
        state dict can be loaded into an optimizer built over an identically
        ordered parameter list (e.g. a freshly rebuilt model).
        """
        index = {id(p): i for i, p in enumerate(self.parameters())}
        return {
            "param_groups": [
                {k: v for k, v in g.items() if k != "params"}
                for g in self.param_groups
            ],
            "state": {
                index[pid]: {
                    k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                    for k, v in st.items()
                }
                for pid, st in self.state.items() if pid in index
            },
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("state_dict param-group count mismatch")
        for group, saved in zip(self.param_groups, groups):
            group.update(saved)
        params = self.parameters()
        self.state = {}
        for idx, st in state_dict["state"].items():
            self.state[id(params[int(idx)])] = {
                k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in st.items()
            }


class SGD(Optimizer):
    """Stochastic gradient descent with optional (Nesterov) momentum.

    Update (PyTorch formulation): with velocity ``v`` starting at 0,

        v <- momentum * v + (1 - dampening) * grad
        update = grad + momentum * v   if nesterov
                 v                     otherwise
        data <- data - lr * update

    Weight decay is classic L2: ``grad += weight_decay * data`` first.
    """

    _group_keys = ("lr", "momentum", "dampening", "weight_decay",
                   "nesterov", "respect_no_decay")

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0,
                 dampening: float = 0.0, weight_decay: float = 0.0,
                 nesterov: bool = False, respect_no_decay: bool = False) -> None:
        if momentum < 0:
            raise ValueError("momentum must be >= 0")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("nesterov requires momentum > 0 and dampening == 0")
        super().__init__(params, dict(
            lr=lr, momentum=momentum, dampening=dampening,
            weight_decay=weight_decay, nesterov=nesterov,
            respect_no_decay=respect_no_decay))

    def step(self) -> None:
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if not self._trainable(p):
                    continue
                grad = self._effective_grad(p, group)
                if momentum:
                    state = self._state_for(p)
                    if "velocity" not in state:
                        state["velocity"] = np.zeros_like(p.data, dtype=np.float64)
                    velocity = state["velocity"]
                    velocity *= momentum
                    velocity += (1.0 - group["dampening"]) * grad
                    update = grad + momentum * velocity if group["nesterov"] \
                        else velocity
                else:
                    update = grad
                p.data -= lr * update


class _AdamBase(Optimizer):
    """Shared Adam/AdamW machinery; subclasses differ only in weight decay."""

    _group_keys = ("lr", "betas", "eps", "weight_decay", "amsgrad",
                   "respect_no_decay")
    _decoupled_decay = False

    def __init__(self, params, lr, betas, eps, weight_decay, amsgrad,
                 respect_no_decay) -> None:
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if eps < 0:
            raise ValueError("eps must be >= 0")
        super().__init__(params, dict(
            lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, respect_no_decay=respect_no_decay))

    def step(self) -> None:
        for group in self.param_groups:
            lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
            for p in group["params"]:
                if not self._trainable(p):
                    continue
                if self._decoupled_decay:
                    self._apply_decoupled_decay(p, group)
                grad = self._effective_grad(p, group,
                                            decoupled=self._decoupled_decay)
                state = self._state_for(p)
                state["step"] += 1
                t = state["step"]
                if "exp_avg" not in state:
                    state["exp_avg"] = np.zeros_like(p.data, dtype=np.float64)
                    state["exp_avg_sq"] = np.zeros_like(p.data, dtype=np.float64)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = np.zeros_like(p.data)
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m *= beta1
                m += (1 - beta1) * grad
                v *= beta2
                v += (1 - beta2) * grad ** 2
                if group["amsgrad"]:
                    np.maximum(state["max_exp_avg_sq"], v,
                               out=state["max_exp_avg_sq"])
                    denom_source = state["max_exp_avg_sq"]
                else:
                    denom_source = v
                # Bias correction folded into step size / denominator.
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                step_size = lr / bias_correction1
                denom = np.sqrt(denom_source) / math.sqrt(bias_correction2) + eps
                p.data -= step_size * m / denom


class Adam(_AdamBase):
    """Adam (Kingma & Ba, 2015).  Weight decay is L2-in-gradient."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 amsgrad: bool = False, respect_no_decay: bool = False) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad,
                         respect_no_decay)


class AdamW(_AdamBase):
    """AdamW (Loshchilov & Hutter, 2019): decoupled weight decay.

    Before the Adam update, ``data -= lr * weight_decay * data``; the decay
    is *not* added to the gradient, so it is not rescaled by the adaptive
    denominator.  Default ``weight_decay=0.01`` matches common practice.
    """

    _decoupled_decay = True

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01,
                 amsgrad: bool = False, respect_no_decay: bool = False) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad,
                         respect_no_decay)


class RMSProp(Optimizer):
    """RMSProp (Hinton): divide the gradient by a running RMS of itself.

        avg_sq <- alpha * avg_sq + (1 - alpha) * grad^2
        data   <- data - lr * grad / (sqrt(avg_sq) + eps)

    With ``centered=True`` the variance estimate ``avg_sq - grad_avg^2`` is
    used instead.  Optional ``momentum`` adds a velocity buffer on the
    normalised update.  Weight decay is L2-in-gradient.
    """

    _group_keys = ("lr", "alpha", "eps", "weight_decay", "momentum",
                   "centered", "respect_no_decay")

    def __init__(self, params, lr: float = 0.01, alpha: float = 0.99,
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 momentum: float = 0.0, centered: bool = False,
                 respect_no_decay: bool = False) -> None:
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        super().__init__(params, dict(
            lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay,
            momentum=momentum, centered=centered,
            respect_no_decay=respect_no_decay))

    def step(self) -> None:
        for group in self.param_groups:
            lr, alpha, eps = group["lr"], group["alpha"], group["eps"]
            for p in group["params"]:
                if not self._trainable(p):
                    continue
                grad = self._effective_grad(p, group)
                state = self._state_for(p)
                state["step"] += 1
                if "square_avg" not in state:
                    state["square_avg"] = np.zeros_like(p.data, dtype=np.float64)
                    if group["centered"]:
                        state["grad_avg"] = np.zeros_like(p.data)
                    if group["momentum"]:
                        state["velocity"] = np.zeros_like(p.data)
                square_avg = state["square_avg"]
                square_avg *= alpha
                square_avg += (1 - alpha) * grad ** 2
                if group["centered"]:
                    grad_avg = state["grad_avg"]
                    grad_avg *= alpha
                    grad_avg += (1 - alpha) * grad
                    denom = np.sqrt(np.maximum(square_avg - grad_avg ** 2, 0.0)) + eps
                else:
                    denom = np.sqrt(square_avg) + eps
                update = grad / denom
                if group["momentum"]:
                    velocity = state["velocity"]
                    velocity *= group["momentum"]
                    velocity += update
                    update = velocity
                p.data -= lr * update


class AdaGrad(Optimizer):
    """AdaGrad (Duchi et al., 2011): per-coordinate accumulated squared grads.

        sum_sq <- sum_sq + grad^2        (starts at initial_accumulator_value)
        data   <- data - lr_t * grad / (sqrt(sum_sq) + eps)

    where ``lr_t = lr / (1 + (t-1) * lr_decay)``.  Weight decay is L2.
    """

    _group_keys = ("lr", "lr_decay", "eps", "weight_decay",
                   "initial_accumulator_value", "respect_no_decay")

    def __init__(self, params, lr: float = 0.01, lr_decay: float = 0.0,
                 eps: float = 1e-10, weight_decay: float = 0.0,
                 initial_accumulator_value: float = 0.0,
                 respect_no_decay: bool = False) -> None:
        if initial_accumulator_value < 0:
            raise ValueError("initial_accumulator_value must be >= 0")
        super().__init__(params, dict(
            lr=lr, lr_decay=lr_decay, eps=eps, weight_decay=weight_decay,
            initial_accumulator_value=initial_accumulator_value,
            respect_no_decay=respect_no_decay))

    def step(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if not self._trainable(p):
                    continue
                grad = self._effective_grad(p, group)
                state = self._state_for(p)
                state["step"] += 1
                if "sum_sq" not in state:
                    state["sum_sq"] = np.full_like(
                        p.data, group["initial_accumulator_value"],
                        dtype=np.float64)
                state["sum_sq"] += grad ** 2
                lr_t = group["lr"] / (1 + (state["step"] - 1) * group["lr_decay"])
                p.data -= lr_t * grad / (np.sqrt(state["sum_sq"]) + group["eps"])


# --------------------------------------------------------------------------- #
# Gradient clipping (operate in place on .grad; return pre-clip total norm)
# --------------------------------------------------------------------------- #
def _parameter_list(params) -> List:
    """Accept an optimizer, a layer (has .parameters()), or a param iterable."""
    if isinstance(params, Optimizer):
        return params.parameters()
    if hasattr(params, "parameters") and callable(params.parameters):
        return list(params.parameters())
    params = list(params)
    if params and isinstance(params[0], dict):      # param groups
        return [p for group in params for p in group["params"]]
    return params


def clip_grad_norm_(params, max_norm: float, norm_type: float = 2.0) -> float:
    """Clip the *global* gradient norm to ``max_norm`` (in place).

    ``params`` may be an optimizer, a layer/model, param groups, or a list of
    parameters.  Returns the total norm *before* clipping, which is the value
    worth logging.  ``norm_type`` may be ``float('inf')`` for the max-abs norm.
    """
    if max_norm < 0:
        raise ValueError("max_norm must be >= 0")
    plist = [p for p in _parameter_list(params)
             if getattr(p, "requires_grad", True)]
    if not plist:
        return 0.0
    if norm_type == float("inf"):
        total = max(float(np.max(np.abs(p.grad))) if p.grad.size else 0.0
                    for p in plist)
    else:
        total = float(sum(
            float(np.sum(np.abs(p.grad) ** norm_type)) for p in plist
        ) ** (1.0 / norm_type))
    if total > max_norm and total > 0:
        scale = max_norm / (total + 1e-12)
        for p in plist:
            p.grad *= scale
    return total


def clip_grad_value_(params, clip_value: float) -> None:
    """Clamp every gradient element to ``[-clip_value, clip_value]`` in place."""
    if clip_value < 0:
        raise ValueError("clip_value must be >= 0")
    for p in _parameter_list(params):
        if getattr(p, "requires_grad", True):
            np.clip(p.grad, -clip_value, clip_value, out=p.grad)
