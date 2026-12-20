"""Recurrent neural networks from scratch in NumPy.

Implements vanilla RNN, LSTM and GRU cells plus their sequence wrappers
with full manual backpropagation through time (BPTT).  No autograd, no
framework: every gradient below is derived and coded by hand and is
verified against finite differences in ``tests/test_architectures.py``.

Conventions
-----------
* Inputs are batch-first: ``X`` has shape ``(batch, time, input_dim)``.
* Hidden states have shape ``(batch, hidden_dim)``.
* Parameters live in ``self.params`` (dict of arrays); gradients
  accumulate into ``self.grads`` with identical keys/shapes.  Call
  ``zero_grad()`` before each backward pass.  Updates must be in-place
  (``p -= lr * g``) so external references stay valid.
* Initialisation is Xavier/Glorot uniform for input weights and
  orthogonal for recurrent weights (via QR), which keeps early BPTT
  gradients from exploding/vanishing quite as fast.  The LSTM forget
  gate bias starts at 1.0 (Jozefowicz et al., 2015), a well-known
  trick that makes long-range dependencies much easier to learn.

BPTT note: ``backward`` unrolls the full sequence.  For very long
sequences gradients still vanish/explode through the product of
Jacobians; :func:`clip_grad_norm` is provided and used by the
classifier's training step.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "sigmoid",
    "RNNCell",
    "LSTMCell",
    "GRUCell",
    "RNN",
    "LSTM",
    "GRU",
    "SequenceClassifier",
    "clip_grad_norm",
    "global_grad_norm",
]


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def _orthogonal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Orthogonal matrix (rows x cols) from QR of a Gaussian matrix."""
    a = rng.standard_normal((max(rows, cols), max(rows, cols)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))  # make QR unique / uniform-ish
    return q[:rows, :cols].copy()


def global_grad_norm(grads: dict) -> float:
    """Euclidean norm over every gradient array in ``grads``."""
    total = 0.0
    for g in grads.values():
        total += float(np.sum(np.asarray(g, dtype=float) ** 2))
    return float(np.sqrt(total))


def clip_grad_norm(grads: dict, max_norm: float) -> float:
    """Scale gradients in-place so their global norm <= ``max_norm``.

    Returns the norm *before* clipping (useful for logging / tests).
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = global_grad_norm(grads)
    if norm > max_norm:
        scale = max_norm / norm
        for g in grads.values():
            g *= scale
    return norm


class _Module:
    """Common parameter/gradient bookkeeping."""

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def _register(self, name: str, value: np.ndarray) -> None:
        self.params[name] = value
        self.grads[name] = np.zeros_like(value)

    def zero_grad(self) -> None:
        for g in self.grads.values():
            g[...] = 0.0

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))


# ----------------------------------------------------------------------
# cells (single time step)
# ----------------------------------------------------------------------
class RNNCell(_Module):
    """Vanilla Elman RNN cell:  h' = tanh(x Wxh + h Whh + b)."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        rng = np.random.default_rng(seed)
        self._register("Wxh", _xavier(rng, input_dim, hidden_dim))
        self._register("Whh", _orthogonal(rng, hidden_dim, hidden_dim))
        self._register("b", np.zeros(hidden_dim))
        self._cache = None

    def forward(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        """x: (B, D), h: (B, H) -> h_next: (B, H)."""
        p = self.params
        h_next = np.tanh(x @ p["Wxh"] + h @ p["Whh"] + p["b"])
        self._cache = (x, h, h_next)
        return h_next

    def backward(self, dh_next: np.ndarray):
        """Return (dx, dh_prev); accumulate parameter gradients."""
        x, h, h_next = self._cache
        p = self.params
        da = dh_next * (1.0 - h_next ** 2)          # through tanh
        self.grads["Wxh"] += x.T @ da
        self.grads["Whh"] += h.T @ da
        self.grads["b"] += da.sum(axis=0)
        return da @ p["Wxh"].T, da @ p["Whh"].T


class LSTMCell(_Module):
    """LSTM cell with gate order (input, forget, candidate, output).

    i = sigmoid(x Wxi + h Whi + bi)
    f = sigmoid(x Wxf + h Whf + bf)      (bf initialised to 1)
    g = tanh   (x Wxg + h Whg + bg)
    o = sigmoid(x Wxo + h Who + bo)
    c' = f * c + i * g
    h' = o * tanh(c')
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        rng = np.random.default_rng(seed)
        self._register("Wx", _xavier(rng, input_dim, 4 * hidden_dim))
        # Orthogonal per gate block: a single orthogonal (H, 4H) block
        # matrix cannot have orthonormal columns when 4H > H.
        wh = np.concatenate(
            [_orthogonal(rng, hidden_dim, hidden_dim) for _ in range(4)], axis=1
        )
        self._register("Wh", wh)
        b = np.zeros(4 * hidden_dim)
        b[hidden_dim:2 * hidden_dim] = 1.0  # forget-gate bias trick
        self._register("b", b)
        self._cache = None

    def forward(self, x, h, c):
        """x: (B, D), h/c: (B, H) -> (h_next, c_next)."""
        p, H = self.params, self.hidden_dim
        a = x @ p["Wx"] + h @ p["Wh"] + p["b"]
        i = sigmoid(a[:, 0:H])
        f = sigmoid(a[:, H:2 * H])
        g = np.tanh(a[:, 2 * H:3 * H])
        o = sigmoid(a[:, 3 * H:4 * H])
        c_next = f * c + i * g
        tanh_c = np.tanh(c_next)
        h_next = o * tanh_c
        self._cache = (x, h, c, i, f, g, o, tanh_c)
        return h_next, c_next

    def backward(self, dh_next, dc_next):
        """Return (dx, dh_prev, dc_prev); accumulate parameter grads."""
        x, h, c, i, f, g, o, tanh_c = self._cache
        p = self.params
        # h' = o * tanh(c')
        do = dh_next * tanh_c
        dc = dc_next + dh_next * o * (1.0 - tanh_c ** 2)
        # c' = f*c + i*g
        df = dc * c
        dc_prev = dc * f
        di = dc * g
        dg = dc * i
        # through gate nonlinearities
        da = np.concatenate(
            [di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2),
             do * o * (1 - o)],
            axis=1,
        )
        self.grads["Wx"] += x.T @ da
        self.grads["Wh"] += h.T @ da
        self.grads["b"] += da.sum(axis=0)
        return da @ p["Wx"].T, da @ p["Wh"].T, dc_prev


class GRUCell(_Module):
    """GRU cell (Cho et al., 2014) with separate input/recurrent biases.

    r = sigmoid(x Wxr + h Whr + bxr + bhr)          (reset gate)
    z = sigmoid(x Wxz + h Whz + bxz + bhz)          (update gate)
    n = tanh   (x Wxn + bxn + r * (h Whn + bhn))    (candidate)
    h' = (1 - z) * n + z * h
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        rng = np.random.default_rng(seed)
        self._register("Wx", _xavier(rng, input_dim, 3 * hidden_dim))
        wh = np.concatenate(
            [_orthogonal(rng, hidden_dim, hidden_dim) for _ in range(3)], axis=1
        )
        self._register("Wh", wh)
        self._register("bx", np.zeros(3 * hidden_dim))
        self._register("bh", np.zeros(3 * hidden_dim))
        self._cache = None

    def forward(self, x, h):
        """x: (B, D), h: (B, H) -> h_next: (B, H)."""
        p, H = self.params, self.hidden_dim
        ax = x @ p["Wx"] + p["bx"]
        ah = h @ p["Wh"] + p["bh"]
        r = sigmoid(ax[:, 0:H] + ah[:, 0:H])
        z = sigmoid(ax[:, H:2 * H] + ah[:, H:2 * H])
        n = np.tanh(ax[:, 2 * H:3 * H] + r * ah[:, 2 * H:3 * H])
        h_next = (1.0 - z) * n + z * h
        self._cache = (x, h, r, z, n, ah[:, 2 * H:3 * H])
        return h_next

    def backward(self, dh_next):
        """Return (dx, dh_prev); accumulate parameter gradients."""
        x, h, r, z, n, ah_n = self._cache
        p, H = self.params, self.hidden_dim
        dn = dh_next * (1.0 - z)
        dz = dh_next * (h - n)
        dh_prev = dh_next * z
        da_n = dn * (1.0 - n ** 2)              # d loss / d candidate pre-act
        # candidate pre-act = ax_n + r * ah_n
        dr = da_n * ah_n
        dah_n = da_n * r
        da_r = dr * r * (1.0 - r)
        da_z = dz * z * (1.0 - z)
        dax = np.concatenate([da_r, da_z, da_n], axis=1)
        dah = np.concatenate([da_r, da_z, dah_n], axis=1)
        self.grads["Wx"] += x.T @ dax
        self.grads["Wh"] += h.T @ dah
        self.grads["bx"] += dax.sum(axis=0)
        self.grads["bh"] += dah.sum(axis=0)
        dx = dax @ p["Wx"].T
        dh_prev = dh_prev + dah @ p["Wh"].T
        return dx, dh_prev


# ----------------------------------------------------------------------
# sequence wrappers (full BPTT)
# ----------------------------------------------------------------------
class _SequenceRNN(_Module):
    """Shared unroll/BPTT machinery; subclasses supply the cell type."""

    cell_cls = None
    has_cell_state = False

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0,
                 return_sequences: bool = True):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.return_sequences = return_sequences
        self.cell = self.cell_cls(input_dim, hidden_dim, seed=seed)
        # Share (do not copy) the cell's parameter/gradient arrays.
        self.params = self.cell.params
        self.grads = self.cell.grads
        self._caches = []
        self._shape = None

    # -- forward -------------------------------------------------------
    def forward(self, X: np.ndarray, h0: np.ndarray | None = None,
                c0: np.ndarray | None = None):
        """X: (B, T, D).

        Returns ``(outputs, h_T)`` or ``(outputs, h_T, c_T)`` for LSTM,
        where outputs is (B, T, H) if ``return_sequences`` else (B, H)
        (the last hidden state).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[2] != self.input_dim:
            raise ValueError(
                f"expected X of shape (B, T, {self.input_dim}), got {X.shape}")
        B, T, _ = X.shape
        h = np.zeros((B, self.hidden_dim)) if h0 is None else np.array(h0, float)
        c = np.zeros((B, self.hidden_dim)) if c0 is None else np.array(c0, float)
        outputs, self._caches = [], []
        for t in range(T):
            if self.has_cell_state:
                h, c = self.cell.forward(X[:, t], h, c)
                self._caches.append(self.cell._cache)
            else:
                h = self.cell.forward(X[:, t], h)
                self._caches.append(self.cell._cache)
            outputs.append(h)
        self._shape = X.shape
        out = np.stack(outputs, axis=1) if T else np.zeros((B, 0, self.hidden_dim))
        if not self.return_sequences:
            out = h
        if self.has_cell_state:
            return out, h, c
        return out, h

    # -- backward (BPTT) ----------------------------------------------
    def backward(self, d_outputs: np.ndarray,
                  dh_T: np.ndarray | None = None,
                  dc_T: np.ndarray | None = None) -> np.ndarray:
        """Backpropagate through time; returns dX with X's shape.

        ``d_outputs`` matches whatever ``forward`` returned as its
        first value; ``dh_T``/``dc_T`` are extra gradients arriving at
        the final states (e.g. from a classification head).
        """
        B, T, D = self._shape
        d_outputs = np.asarray(d_outputs, dtype=float)
        if self.return_sequences:
            if d_outputs.shape != (B, T, self.hidden_dim):
                raise ValueError(f"d_outputs shape {d_outputs.shape} != "
                                 f"{(B, T, self.hidden_dim)}")
            d_seq = d_outputs
        else:
            d_seq = np.zeros((B, T, self.hidden_dim))
            if T:
                d_seq[:, -1] = d_outputs
        dh = np.zeros((B, self.hidden_dim)) if dh_T is None else np.array(dh_T, float)
        dc = np.zeros((B, self.hidden_dim)) if dc_T is None else np.array(dc_T, float)
        dX = np.zeros((B, T, D))
        for t in reversed(range(T)):
            dh = dh + d_seq[:, t]
            self.cell._cache = self._caches[t]
            if self.has_cell_state:
                dx, dh, dc = self.cell.backward(dh, dc)
            else:
                dx, dh = self.cell.backward(dh)
            dX[:, t] = dx
        return dX


class RNN(_SequenceRNN):
    cell_cls = RNNCell


class LSTM(_SequenceRNN):
    cell_cls = LSTMCell
    has_cell_state = True


class GRU(_SequenceRNN):
    cell_cls = GRUCell


# ----------------------------------------------------------------------
# trainable sequence classifier (last hidden state -> linear head)
# ----------------------------------------------------------------------
class SequenceClassifier:
    """RNN/LSTM/GRU encoder + linear head, trained with Adam + clipping.

    Loss is mean softmax cross-entropy over the batch.  This is the
    model exercised on the synthetic sequence task in the tests.
    """

    _CELLS = {"rnn": RNN, "lstm": LSTM, "gru": GRU}

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int,
                 cell_type: str = "lstm", seed: int = 0):
        if cell_type not in self._CELLS:
            raise ValueError(f"cell_type must be one of {sorted(self._CELLS)}")
        self.cell_type = cell_type
        self.num_classes = num_classes
        self.encoder = self._CELLS[cell_type](
            input_dim, hidden_dim, seed=seed, return_sequences=False)
        rng = np.random.default_rng(seed + 10_000)
        self.W_head = _xavier(rng, hidden_dim, num_classes)
        self.b_head = np.zeros(num_classes)
        self._dW_head = np.zeros_like(self.W_head)
        self._db_head = np.zeros_like(self.b_head)
        self._adam_m: dict[str, np.ndarray] = {}
        self._adam_v: dict[str, np.ndarray] = {}
        self._step = 0
        self._last_h = None

    # parameter views ---------------------------------------------------
    @property
    def params(self) -> dict:
        merged = {f"enc.{k}": v for k, v in self.encoder.params.items()}
        merged["W_head"], merged["b_head"] = self.W_head, self.b_head
        return merged

    @property
    def grads(self) -> dict:
        merged = {f"enc.{k}": v for k, v in self.encoder.grads.items()}
        merged["W_head"], merged["b_head"] = self._dW_head, self._db_head
        return merged

    def zero_grad(self) -> None:
        self.encoder.zero_grad()
        self._dW_head[...] = 0.0
        self._db_head[...] = 0.0

    # forward / loss ----------------------------------------------------
    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (B, T, D) -> logits (B, num_classes)."""
        out = self.encoder.forward(X)
        h_last = out[0]
        self._last_h = h_last
        return h_last @ self.W_head + self.b_head

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss_and_backward(self, X: np.ndarray, y: np.ndarray):
        """Return (mean CE loss, accuracy); fill ``self.grads``."""
        y = np.asarray(y, dtype=int)
        logits = self.forward(X)
        B = X.shape[0]
        probs = self._softmax(logits)
        eps = 1e-12
        loss = -float(np.mean(np.log(probs[np.arange(B), y] + eps)))
        accuracy = float(np.mean(np.argmax(logits, axis=1) == y))
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        self.zero_grad()
        self._dW_head[...] = self._last_h.T @ dlogits
        self._db_head[...] = dlogits.sum(axis=0)
        dh_last = dlogits @ self.W_head.T
        # return_sequences=False, so d_outputs is exactly dh at last step
        self.encoder.backward(dh_last)
        return loss, accuracy

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    # training ----------------------------------------------------------
    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float = 0.01,
                   clip_norm: float = 5.0):
        """One Adam step; returns (loss, accuracy) *before* the update."""
        loss, accuracy = self.loss_and_backward(X, y)
        grads = self.grads
        clip_grad_norm(grads, clip_norm)
        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name, p in self.params.items():
            g = grads[name]
            if name not in self._adam_m:
                self._adam_m[name] = np.zeros_like(p)
                self._adam_v[name] = np.zeros_like(p)
            m, v = self._adam_m[name], self._adam_v[name]
            m[...] = beta1 * m + (1 - beta1) * g
            v[...] = beta2 * v + (1 - beta2) * g ** 2
            m_hat = m / (1 - beta1 ** self._step)
            v_hat = v / (1 - beta2 ** self._step)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return loss, accuracy
