"""Learning-rate schedulers that adjust an optimizer's param groups.

Interface contract
--------------------------------------------------------------------------------
A scheduler wraps an optimizer (anything with ``param_groups``: a list of
dicts each holding at least ``"lr"`` -- see ``mlfw.optim``) and rewrites
``group["lr"]`` on every ``step()``::

    opt = Adam(model.parameters(), lr=1e-3)
    sched = CosineAnnealingLR(opt, T_max=100)
    for epoch in range(100):
        train_one_epoch(...)
        sched.step()                 # once per epoch (or per batch -- the
                                     # scheduler only counts its own steps)

Semantics, chosen to be unsurprising and testable:

* The learning rate in effect at construction is captured as each group's
  ``base_lr``; all schedules are functions of ``base_lr`` and the number of
  ``step()`` calls so far (``last_epoch``, starting at 0 after construction
  -- construction itself does not change the lr).
* ``get_lr()`` returns the current lr of every group; ``get_last_lr()`` is an
  alias.  ``state_dict()`` / ``load_state_dict()`` round-trip the schedule
  position (not the optimizer's own state).
* :class:`ReduceLROnPlateau` is the exception: call ``sched.step(metric)``
  with the monitored value each epoch.
* Warmup is provided both standalone (:class:`LinearWarmupLR`, which holds
  the final lr after warmup) and composed with cosine decay
  (:class:`WarmupCosineLR`), the combination most training recipes want.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

__all__ = [
    "LRScheduler",
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "CosineAnnealingLR",
    "CosineAnnealingWarmRestarts",
    "LinearWarmupLR",
    "WarmupCosineLR",
    "ConstantLR",
    "LambdaLR",
    "ReduceLROnPlateau",
]


class LRScheduler:
    """Base class: captures base lrs, counts steps, writes group lrs."""

    def __init__(self, optimizer) -> None:
        if not hasattr(optimizer, "param_groups"):
            raise TypeError("scheduler needs an optimizer with param_groups")
        self.optimizer = optimizer
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        self.base_lrs: List[float] = [g["initial_lr"]
                                      for g in optimizer.param_groups]
        self.last_epoch = 0
        self._last_lr = self.get_lr()

    # -- to override ------------------------------------------------------------
    def _lr_at(self, step: int) -> List[float]:  # pragma: no cover
        raise NotImplementedError

    # -- public API ---------------------------------------------------------------
    def step(self, metric=None) -> None:
        """Advance the schedule by one step and write the new lrs."""
        self.last_epoch += 1
        for group, lr in zip(self.optimizer.param_groups,
                             self._lr_at(self.last_epoch)):
            group["lr"] = lr
        self._last_lr = self.get_lr()

    def get_lr(self) -> List[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def get_last_lr(self) -> List[float]:
        return list(self._last_lr)

    def state_dict(self) -> Dict:
        return {"last_epoch": self.last_epoch, "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, state_dict: Dict) -> None:
        self.last_epoch = int(state_dict["last_epoch"])
        self.base_lrs = list(state_dict["base_lrs"])
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["initial_lr"] = base
        # Re-apply the schedule at the restored position.
        for group, lr in zip(self.optimizer.param_groups,
                             self._lr_at(self.last_epoch)):
            group["lr"] = lr
        self._last_lr = self.get_lr()


class StepLR(LRScheduler):
    """Multiply lr by ``gamma`` every ``step_size`` steps.

    ``lr(step) = base_lr * gamma ** (step // step_size)`` -- so the first
    decay happens exactly at step ``step_size``.
    """

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1) -> None:
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        factor = self.gamma ** (step // self.step_size)
        return [base * factor for base in self.base_lrs]


class MultiStepLR(LRScheduler):
    """Multiply lr by ``gamma`` at each milestone step (cumulative)."""

    def __init__(self, optimizer, milestones: Sequence[int],
                 gamma: float = 0.1) -> None:
        milestones = sorted(int(m) for m in milestones)
        if any(m <= 0 for m in milestones):
            raise ValueError("milestones must be positive")
        self.milestones = milestones
        self.gamma = float(gamma)
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        decays = sum(1 for m in self.milestones if step >= m)
        factor = self.gamma ** decays
        return [base * factor for base in self.base_lrs]


class ExponentialLR(LRScheduler):
    """``lr(step) = base_lr * gamma ** step`` (decay every step)."""

    def __init__(self, optimizer, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.gamma = float(gamma)
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        factor = self.gamma ** step
        return [base * factor for base in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    """Cosine decay from ``base_lr`` to ``eta_min`` over ``T_max`` steps:

    ``lr(step) = eta_min + (base_lr - eta_min) * (1 + cos(pi*step/T_max)) / 2``

    Steps beyond ``T_max`` keep following the cosine (it rises again), as in
    PyTorch; clamp by simply not stepping past ``T_max`` if that is unwanted.
    """

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0) -> None:
        if T_max <= 0:
            raise ValueError("T_max must be positive")
        self.T_max = int(T_max)
        self.eta_min = float(eta_min)
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        factor = (1.0 + math.cos(math.pi * step / self.T_max)) / 2.0
        return [self.eta_min + (base - self.eta_min) * factor
                for base in self.base_lrs]


class CosineAnnealingWarmRestarts(LRScheduler):
    """Cosine decay with periodic restarts (SGDR).

    Each cycle lasts ``T_0`` steps, then ``T_mult`` times longer than the
    previous cycle; lr restarts at ``base_lr`` at each cycle boundary and
    cosine-decays to ``eta_min`` within the cycle.
    """

    def __init__(self, optimizer, T_0: int, T_mult: int = 1,
                 eta_min: float = 0.0) -> None:
        if T_0 <= 0 or T_mult < 1:
            raise ValueError("T_0 must be positive and T_mult >= 1")
        self.T_0, self.T_mult, self.eta_min = int(T_0), int(T_mult), float(eta_min)
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        # Locate the cycle containing `step` and the position within it.
        cycle_len, cycle_start = self.T_0, 0
        while step >= cycle_start + cycle_len:
            cycle_start += cycle_len
            cycle_len *= self.T_mult
        progress = (step - cycle_start) / cycle_len
        factor = (1.0 + math.cos(math.pi * progress)) / 2.0
        return [self.eta_min + (base - self.eta_min) * factor
                for base in self.base_lrs]


class LinearWarmupLR(LRScheduler):
    """Linear warmup from ``start_factor * base_lr`` to ``base_lr``.

    ``lr(step) = base_lr * (start_factor + (1-start_factor) * step/warmup)``
    for ``step <= warmup_steps``, then ``base_lr`` forever after.  Note the
    optimizer's lr at construction *is* ``base_lr`` (the warmup target); the
    first ``step()`` moves it onto the warmup ramp -- call ``step()`` once
    before the first training step if the very first update should already
    use the smallest lr, or use :class:`WarmupCosineLR` semantics below.
    """

    def __init__(self, optimizer, warmup_steps: int,
                 start_factor: float = 0.01) -> None:
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive")
        if not 0.0 < start_factor <= 1.0:
            raise ValueError("start_factor must be in (0, 1]")
        self.warmup_steps = int(warmup_steps)
        self.start_factor = float(start_factor)
        super().__init__(optimizer)
        # Put the optimizer on the ramp immediately (step 0 of the ramp), so
        # training that starts right away uses the warmup lr, not base_lr.
        for group, lr in zip(optimizer.param_groups, self._lr_at(0)):
            group["lr"] = lr
        self._last_lr = self.get_lr()

    def _factor(self, step: int) -> float:
        if step >= self.warmup_steps:
            return 1.0
        return self.start_factor + (1.0 - self.start_factor) * step / self.warmup_steps

    def _lr_at(self, step: int) -> List[float]:
        factor = self._factor(step)
        return [base * factor for base in self.base_lrs]


class WarmupCosineLR(LRScheduler):
    """Linear warmup then cosine decay to ``eta_min`` -- the standard recipe.

    Total schedule length is ``total_steps``: warmup occupies the first
    ``warmup_steps``, cosine decay the remainder.  Like
    :class:`LinearWarmupLR`, construction immediately places the optimizer at
    the start of the warmup ramp.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 eta_min: float = 0.0, start_factor: float = 0.01) -> None:
        if warmup_steps < 0 or total_steps <= warmup_steps:
            raise ValueError("need 0 <= warmup_steps < total_steps")
        if not 0.0 < start_factor <= 1.0:
            raise ValueError("start_factor must be in (0, 1]")
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.eta_min = float(eta_min)
        self.start_factor = float(start_factor)
        super().__init__(optimizer)
        for group, lr in zip(optimizer.param_groups, self._lr_at(0)):
            group["lr"] = lr
        self._last_lr = self.get_lr()

    def _lr_at(self, step: int) -> List[float]:
        if step < self.warmup_steps:
            factor = self.start_factor + (1.0 - self.start_factor) \
                * step / max(1, self.warmup_steps)
            return [base * factor for base in self.base_lrs]
        progress = min(1.0, (step - self.warmup_steps)
                       / (self.total_steps - self.warmup_steps))
        factor = (1.0 + math.cos(math.pi * progress)) / 2.0
        return [self.eta_min + (base - self.eta_min) * factor
                for base in self.base_lrs]


class ConstantLR(LRScheduler):
    """Hold ``factor * base_lr`` for ``total_steps``, then ``base_lr``."""

    def __init__(self, optimizer, factor: float = 0.5,
                 total_steps: int = 5) -> None:
        if total_steps < 0 or factor <= 0:
            raise ValueError("total_steps >= 0 and factor > 0 required")
        self.factor, self.total_steps = float(factor), int(total_steps)
        super().__init__(optimizer)
        for group, lr in zip(optimizer.param_groups, self._lr_at(0)):
            group["lr"] = lr
        self._last_lr = self.get_lr()

    def _lr_at(self, step: int) -> List[float]:
        factor = self.factor if step < self.total_steps else 1.0
        return [base * factor for base in self.base_lrs]


class LambdaLR(LRScheduler):
    """``lr(step) = base_lr * lr_lambda(step)`` for a user function.

    ``lr_lambda`` may be a single callable applied to every group, or a list
    of callables, one per param group.
    """

    def __init__(self, optimizer,
                 lr_lambda: Callable[[int], float] | Sequence[Callable]) -> None:
        if callable(lr_lambda):
            self.lr_lambdas = [lr_lambda] * len(optimizer.param_groups)
        else:
            self.lr_lambdas = list(lr_lambda)
            if len(self.lr_lambdas) != len(optimizer.param_groups):
                raise ValueError("one lr_lambda per param group required")
        super().__init__(optimizer)

    def _lr_at(self, step: int) -> List[float]:
        return [base * fn(step) for base, fn in zip(self.base_lrs, self.lr_lambdas)]


class ReduceLROnPlateau(LRScheduler):
    """Reduce lr when a monitored metric stops improving.

    Call ``step(metric)`` once per epoch.  The metric counts as improved if
    it beats the best-so-far by more than ``threshold`` (relative by default,
    ``threshold_mode="rel"``; absolute with ``"abs"``).  After ``patience``
    consecutive non-improving epochs the lr of every group is multiplied by
    ``factor`` (never below ``min_lr``), the bad-epoch counter resets, and
    ``cooldown`` epochs are skipped before monitoring resumes.  Unlike the
    other schedulers this one is *stateful in the metric history*, so its
    ``state_dict`` carries the full monitoring state.
    """

    def __init__(self, optimizer, mode: str = "min", factor: float = 0.1,
                 patience: int = 10, threshold: float = 1e-4,
                 threshold_mode: str = "rel", cooldown: int = 0,
                 min_lr: float | Sequence[float] = 0.0) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        if not 0.0 < factor < 1.0:
            raise ValueError("factor must be in (0, 1)")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError("threshold_mode must be 'rel' or 'abs'")
        self.mode, self.factor = mode, float(factor)
        self.patience, self.threshold = int(patience), float(threshold)
        self.threshold_mode, self.cooldown = threshold_mode, int(cooldown)
        super().__init__(optimizer)
        if isinstance(min_lr, (int, float)):
            self.min_lrs = [float(min_lr)] * len(optimizer.param_groups)
        else:
            self.min_lrs = [float(v) for v in min_lr]
            if len(self.min_lrs) != len(optimizer.param_groups):
                raise ValueError("one min_lr per param group required")
        self.best: Optional[float] = None
        self.num_bad_epochs = 0
        self.cooldown_counter = 0

    def _is_better(self, metric: float) -> bool:
        if self.best is None:
            return True
        if self.threshold_mode == "rel":
            margin = self.best * (1 - self.threshold) if self.mode == "min" \
                else self.best * (1 + self.threshold)
        else:
            margin = self.best - self.threshold if self.mode == "min" \
                else self.best + self.threshold
        return metric < margin if self.mode == "min" else metric > margin

    def step(self, metric=None) -> None:
        if metric is None:
            raise ValueError("ReduceLROnPlateau.step requires a metric value")
        metric = float(metric)
        self.last_epoch += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0
            # Still track the best value during cooldown (PyTorch behaviour).
            if self._is_better(metric):
                self.best = metric
        elif self._is_better(metric):
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs > self.patience:
                for group, min_lr in zip(self.optimizer.param_groups,
                                         self.min_lrs):
                    group["lr"] = max(group["lr"] * self.factor, min_lr)
                self.cooldown_counter = self.cooldown
                self.num_bad_epochs = 0
        self._last_lr = self.get_lr()

    def _lr_at(self, step: int) -> List[float]:
        return self.get_lr()  # metric-driven; no closed form

    def state_dict(self) -> Dict:
        state = super().state_dict()
        state.update(best=self.best, num_bad_epochs=self.num_bad_epochs,
                     cooldown_counter=self.cooldown_counter,
                     last_lrs=self.get_lr())
        return state

    def load_state_dict(self, state_dict: Dict) -> None:
        self.last_epoch = int(state_dict["last_epoch"])
        self.base_lrs = list(state_dict["base_lrs"])
        self.best = state_dict["best"]
        self.num_bad_epochs = int(state_dict["num_bad_epochs"])
        self.cooldown_counter = int(state_dict["cooldown_counter"])
        for group, lr in zip(self.optimizer.param_groups,
                             state_dict["last_lrs"]):
            group["lr"] = lr
        self._last_lr = self.get_lr()
