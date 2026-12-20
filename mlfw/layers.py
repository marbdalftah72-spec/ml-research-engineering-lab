"""Neural-network layers implemented directly on NumPy arrays.

Interface contract (part 2 of the ML framework; no autograd tensor type is
assumed, because part 1 may not exist yet)
--------------------------------------------------------------------------------
* All activations are plain ``numpy.ndarray`` objects (converted to float64
  internally where a layer owns parameters; inputs are never mutated).
* Trainable state lives in :class:`Parameter` objects with two public
  attributes used by ``mlfw.optim``:

      ``param.data``  -- ndarray holding the current value (mutated in place
                         by optimizers)
      ``param.grad``  -- ndarray, same shape, holding the accumulated
                         gradient (``param.zero_grad()`` resets it to zero)

  Optimizers only rely on ``.data`` / ``.grad`` / ``.zero_grad()`` (and the
  optional ``.no_decay`` flag), so a future tensor type exposing the same
  attributes can be dropped in without changing ``optim.py``.
* Every layer follows the same stateful protocol::

      y = layer.forward(x)        # or layer(x); caches what backward needs
      dx = layer.backward(dy)     # gradient w.r.t. x; *accumulates* parameter
                                  # gradients into param.grad (``+=``), it does
                                  # not overwrite them

  Because ``backward`` accumulates, call ``zero_grad()`` (on the layer, the
  model, or the optimizer) once per optimisation step, before ``backward``.
  The cache holds exactly one forward pass: calling ``forward`` again
  overwrites it, so ``backward`` must be called for the most recent forward.
* ``layer.parameters()`` returns a flat ``list[Parameter]`` (recursive for
  containers), suitable for passing straight to an optimizer.
* ``layer.train()`` / ``layer.eval()`` toggle ``layer.training`` recursively
  (Dropout / BatchNorm behaviour) and return the layer for chaining.

Conventions
-----------
* ``Linear``: ``x @ W + b`` with ``W`` of shape ``(in_features, out_features)``
  and ``x`` of shape ``(..., in_features)``.
* ``Conv2D`` / pooling: NCHW input ``(N, C, H, W)``, weight
  ``(out_channels, in_channels, kh, kw)``.  Convolution is implemented with
  the im2col transformation (and col2im for the backward pass); it is a
  cross-correlation, matching PyTorch/TensorFlow, not a flipped convolution.
* ``Embedding``: integer index array of any shape -> ``(*shape, dim)``.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Parameter",
    "Layer",
    "Sequential",
    "Linear",
    "Conv2D",
    "MaxPool2D",
    "AvgPool2D",
    "Flatten",
    "Reshape",
    "Identity",
    "Dropout",
    "BatchNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "LayerNorm",
    "Embedding",
    "ReLU",
    "LeakyReLU",
    "ELU",
    "Sigmoid",
    "Tanh",
    "GELU",
    "Swish",
    "SiLU",
    "Softmax",
]

IntOrPair = Union[int, Tuple[int, int]]


def _pair(value: IntOrPair, name: str) -> Tuple[int, int]:
    """Normalise an int-or-pair argument (kernel/stride/padding) to a pair."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must be an int or a pair, got {value!r}")
        a, b = int(value[0]), int(value[1])
    else:
        a = b = int(value)
    if a < 0 or b < 0:
        raise ValueError(f"{name} entries must be >= 0, got {(a, b)}")
    return a, b


class Parameter:
    """A trainable array plus its accumulated gradient.

    Parameters
    ----------
    data:
        Initial value; copied and converted to float64 so optimizers can
        update it in place without aliasing the caller's array.
    name:
        Optional human-readable name (used in ``repr`` / debugging).
    requires_grad:
        If False, optimizers skip this parameter and layers still compute
        (but do not accumulate) its gradient.
    no_decay:
        Hint for optimizers: when an optimizer is created with
        ``respect_no_decay=True``, weight decay is not applied to parameters
        flagged here (biases and norm gains are flagged automatically).
    """

    __slots__ = ("data", "grad", "name", "requires_grad", "no_decay")

    def __init__(
        self,
        data,
        name: str = "",
        requires_grad: bool = True,
        no_decay: bool = False,
    ) -> None:
        self.data = np.array(data, dtype=np.float64, copy=True)
        self.grad = np.zeros_like(self.data)
        self.name = name
        self.requires_grad = bool(requires_grad)
        self.no_decay = bool(no_decay)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def size(self) -> int:
        return int(self.data.size)

    def zero_grad(self) -> None:
        """Reset the accumulated gradient to zero (in place)."""
        self.grad[...] = 0.0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        label = f" {self.name!r}" if self.name else ""
        return f"Parameter{label}(shape={self.shape})"


class Layer:
    """Base class implementing the forward/backward protocol described above."""

    def __init__(self) -> None:
        self.training = True
        self._params: List[Parameter] = []
        self._children: List["Layer"] = []
        self._cache = None

    # -- registration helpers -------------------------------------------------
    def _register(self, param: Parameter) -> Parameter:
        self._params.append(param)
        return param

    def _add_child(self, layer: "Layer") -> "Layer":
        self._children.append(layer)
        return layer

    # -- public API -----------------------------------------------------------
    def parameters(self) -> List[Parameter]:
        """All parameters of this layer and its children, de-duplicated."""
        seen, out = set(), []
        for p in list(self._params) + [
            q for child in self._children for q in child.parameters()
        ]:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> "Layer":
        self.training = bool(mode)
        for child in self._children:
            child.train(mode)
        return self

    def eval(self) -> "Layer":
        return self.train(False)

    def forward(self, x):  # pragma: no cover - overridden
        raise NotImplementedError

    def backward(self, grad_output):  # pragma: no cover - overridden
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    def _accumulate(self, param: Parameter, grad: np.ndarray) -> None:
        if param.requires_grad:
            param.grad += np.asarray(grad, dtype=np.float64).reshape(param.shape)

    def _check_cache(self):
        if self._cache is None:
            raise RuntimeError(
                f"{type(self).__name__}.backward called before forward"
            )
        return self._cache


class Sequential(Layer):
    """Run layers in order; backward runs them in reverse order.

    This is the minimal container needed to build e.g. an MLP::

        model = Sequential(Linear(2, 16), ReLU(), Linear(16, 1))
        loss_grad = ...            # d loss / d model output
        model.zero_grad(); y = model(x); model.backward(loss_grad)
    """

    def __init__(self, *layers: Layer) -> None:
        super().__init__()
        self.layers: List[Layer] = []
        for layer in layers:
            if not isinstance(layer, Layer):
                raise TypeError(f"Sequential expects Layer objects, got {layer!r}")
            self.layers.append(layer)
            self._add_child(layer)

    def append(self, layer: Layer) -> "Sequential":
        self.layers.append(layer)
        self._add_child(layer)
        layer.train(self.training)
        return self

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output):
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx):
        return self.layers[idx]

    def __iter__(self):
        return iter(self.layers)


# --------------------------------------------------------------------------- #
# Dense / structural layers
# --------------------------------------------------------------------------- #
class Linear(Layer):
    """Fully-connected layer ``y = x @ W + b`` over the last axis of ``x``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init: str = "xavier",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features, self.out_features = int(in_features), int(out_features)
        rng = np.random.default_rng(seed)
        if init == "xavier":
            limit = math.sqrt(6.0 / (in_features + out_features))
            w = rng.uniform(-limit, limit, size=(in_features, out_features))
        elif init == "he":
            w = rng.normal(0.0, math.sqrt(2.0 / in_features),
                           size=(in_features, out_features))
        elif init == "zeros":
            w = np.zeros((in_features, out_features))
        else:
            raise ValueError(f"unknown init {init!r}; use xavier/he/zeros")
        self.weight = self._register(Parameter(w, name="weight"))
        self.bias = (
            self._register(Parameter(np.zeros(out_features), name="bias",
                                     no_decay=True))
            if bias else None
        )

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected last dim {self.in_features}, got {x.shape}")
        self._cache = x
        y = x @ self.weight.data
        if self.bias is not None:
            y = y + self.bias.data
        return y

    def backward(self, grad_output):
        x = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        # Flatten leading dims so 1-D, 2-D and ND inputs share one code path.
        x2 = x.reshape(-1, self.in_features)
        dy2 = dy.reshape(-1, self.out_features)
        self._accumulate(self.weight, x2.T @ dy2)
        if self.bias is not None:
            self._accumulate(self.bias, dy2.sum(axis=0))
        return (dy2 @ self.weight.data.T).reshape(x.shape)


class Flatten(Layer):
    """Flatten all dims from ``start_dim`` onward (default: keep batch dim)."""

    def __init__(self, start_dim: int = 1) -> None:
        super().__init__()
        self.start_dim = int(start_dim)

    def forward(self, x):
        x = np.asarray(x)
        start = self.start_dim if self.start_dim >= 0 else x.ndim + self.start_dim
        if not 0 <= start <= x.ndim:
            raise ValueError(f"start_dim {self.start_dim} invalid for {x.shape}")
        self._cache = x.shape
        return x.reshape(x.shape[:start] + (-1,))

    def backward(self, grad_output):
        shape = self._check_cache()
        return np.asarray(grad_output, dtype=np.float64).reshape(shape)


class Reshape(Layer):
    """Reshape to ``shape`` (batch dim preserved if shape starts with -1/None)."""

    def __init__(self, shape: Sequence[int]) -> None:
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        x = np.asarray(x)
        self._cache = x.shape
        return x.reshape(self.shape)

    def backward(self, grad_output):
        return np.asarray(grad_output, dtype=np.float64).reshape(self._check_cache())


class Identity(Layer):
    def forward(self, x):
        self._cache = np.asarray(x).shape
        return np.array(x, dtype=np.float64, copy=True)

    def backward(self, grad_output):
        return np.array(grad_output, dtype=np.float64, copy=True)


class Dropout(Layer):
    """Inverted dropout: during training, zero each element with prob. ``p``
    and scale survivors by ``1/(1-p)`` so eval is the identity."""

    def __init__(self, p: float = 0.5, seed: Optional[int] = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout p must be in [0, 1), got {p}")
        self.p = float(p)
        self.rng = np.random.default_rng(seed)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not self.training or self.p == 0.0:
            self._cache = None
            return x.copy()
        keep = 1.0 - self.p
        mask = (self.rng.random(x.shape) < keep).astype(np.float64) / keep
        self._cache = mask
        return x * mask

    def backward(self, grad_output):
        dy = np.asarray(grad_output, dtype=np.float64)
        # _cache is None exactly when forward was the identity (eval / p=0);
        # that is a valid state, not "backward before forward".
        return dy.copy() if self._cache is None else dy * self._cache


class Embedding(Layer):
    """Lookup table: integer indices ``(...)`` -> vectors ``(..., dim)``.

    ``padding_idx`` (if given) is zero-initialised and receives no gradient.
    Backward is a scatter-add, so repeated indices accumulate correctly.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("num_embeddings and embedding_dim must be positive")
        if padding_idx is not None and not 0 <= padding_idx < num_embeddings:
            raise ValueError("padding_idx out of range")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        rng = np.random.default_rng(seed)
        w = rng.normal(0.0, 1.0, size=(num_embeddings, embedding_dim))
        if padding_idx is not None:
            w[padding_idx] = 0.0
        self.weight = self._register(Parameter(w, name="embedding"))

    def forward(self, indices):
        idx = np.asarray(indices)
        if not np.issubdtype(idx.dtype, np.integer):
            if not np.all(np.equal(idx, np.floor(idx))):
                raise ValueError("Embedding indices must be integers")
            idx = idx.astype(np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.num_embeddings):
            raise IndexError(
                f"embedding index out of range [0, {self.num_embeddings})")
        self._cache = idx
        out = self.weight.data[idx]          # fancy indexing already copies
        if self.padding_idx is not None:
            out[idx == self.padding_idx] = 0.0
        return out

    def backward(self, grad_output):
        idx = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        grad = np.zeros_like(self.weight.data)
        np.add.at(grad, idx.ravel(), dy.reshape(-1, self.embedding_dim))
        if self.padding_idx is not None:
            grad[self.padding_idx] = 0.0
        self._accumulate(self.weight, grad)
        return None  # no gradient w.r.t. discrete indices


# --------------------------------------------------------------------------- #
# Convolution (im2col) and pooling
# --------------------------------------------------------------------------- #
def _im2col(x_pad: np.ndarray, kh: int, kw: int, sh: int, sw: int,
            h_out: int, w_out: int) -> np.ndarray:
    """(N, C, H+2p, W+2p) -> (N, C*kh*kw, h_out*w_out) sliding windows."""
    n, c = x_pad.shape[0], x_pad.shape[1]
    cols = np.empty((n, c * kh * kw, h_out * w_out), dtype=x_pad.dtype)
    block = c
    pos = 0
    for i in range(kh):
        for j in range(kw):
            window = x_pad[:, :, i:i + sh * h_out:sh, j:j + sw * w_out:sw]
            cols[:, pos:pos + block, :] = window.reshape(n, c, h_out * w_out)
            pos += block
    return cols


def _col2im(dcols: np.ndarray, x_shape, kh: int, kw: int, sh: int, sw: int,
            ph: int, pw: int, h_out: int, w_out: int) -> np.ndarray:
    """Inverse of :func:`_im2col` (scatter-add overlapping windows)."""
    n, c, h, w = x_shape
    dx_pad = np.zeros((n, c, h + 2 * ph, w + 2 * pw), dtype=np.float64)
    pos = 0
    for i in range(kh):
        for j in range(kw):
            block = dcols[:, pos:pos + c, :].reshape(n, c, h_out, w_out)
            dx_pad[:, :, i:i + sh * h_out:sh, j:j + sw * w_out:sw] += block
            pos += c
    if ph or pw:
        return dx_pad[:, :, ph:ph + h, pw:pw + w]
    return dx_pad


def _out_size(size: int, kernel: int, stride: int, pad: int) -> int:
    out = (size + 2 * pad - kernel) // stride + 1
    if out <= 0:
        raise ValueError(
            f"kernel {kernel}/stride {stride}/pad {pad} does not fit size {size}")
    return out


class Conv2D(Layer):
    """2-D cross-correlation over NCHW input, via im2col.

    ``kernel_size``, ``stride`` and ``padding`` accept an int or an (h, w)
    pair.  Weight shape: ``(out_channels, in_channels, kh, kw)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntOrPair,
        stride: IntOrPair = 1,
        padding: IntOrPair = 0,
        bias: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")
        if min(self.kernel_size) <= 0 or min(self.stride) <= 0:
            raise ValueError("kernel_size and stride must be positive")
        rng = np.random.default_rng(seed)
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        w = rng.normal(0.0, math.sqrt(2.0 / fan_in),
                       size=(out_channels, in_channels, *self.kernel_size))
        self.weight = self._register(Parameter(w, name="weight"))
        self.bias = (
            self._register(Parameter(np.zeros(out_channels), name="bias",
                                     no_decay=True))
            if bias else None
        )

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Conv2D expected (N, {self.in_channels}, H, W), got {x.shape}")
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        n, _, h, w = x.shape
        h_out = _out_size(h, kh, sh, ph)
        w_out = _out_size(w, kw, sw, pw)
        x_pad = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw))) if (ph or pw) else x
        cols = _im2col(x_pad, kh, kw, sh, sw, h_out, w_out)
        # NOTE: _im2col lays windows out as (kh, kw, C); the weight must be
        # permuted to the same order before flattening.
        w_mat = self.weight.data.transpose(0, 2, 3, 1).reshape(self.out_channels, -1)
        out = w_mat @ cols  # (N, out_channels, h_out*w_out) via broadcasting
        if self.bias is not None:
            out = out + self.bias.data[None, :, None]
        self._cache = (x.shape, cols, h_out, w_out)
        return out.reshape(n, self.out_channels, h_out, w_out)

    def backward(self, grad_output):
        x_shape, cols, h_out, w_out = self._check_cache()
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dy = np.asarray(grad_output, dtype=np.float64)
        n = x_shape[0]
        dy2 = dy.reshape(n, self.out_channels, h_out * w_out)
        # dW: sum over batch of dy @ cols^T, then undo the (kh, kw, C) layout.
        dw_mat = np.einsum("nol,nkl->ok", dy2, cols)
        dw = dw_mat.reshape(self.out_channels, kh, kw, self.in_channels)
        self._accumulate(self.weight, dw.transpose(0, 3, 1, 2))
        if self.bias is not None:
            self._accumulate(self.bias, dy.sum(axis=(0, 2, 3)))
        w_mat = self.weight.data.transpose(0, 2, 3, 1).reshape(self.out_channels, -1)
        dcols = np.einsum("ok,nol->nkl", w_mat, dy2)
        return _col2im(dcols, x_shape, kh, kw, sh, sw, ph, pw, h_out, w_out)


class _Pool2D(Layer):
    """Shared im2col plumbing for MaxPool2D / AvgPool2D (per-channel)."""

    def __init__(self, kernel_size: IntOrPair, stride: Optional[IntOrPair] = None,
                 padding: IntOrPair = 0) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(kernel_size if stride is None else stride, "stride")
        self.padding = _pair(padding, "padding")
        if min(self.kernel_size) <= 0 or min(self.stride) <= 0:
            raise ValueError("kernel_size and stride must be positive")
        if self.padding[0] >= self.kernel_size[0] or \
                self.padding[1] >= self.kernel_size[1]:
            raise ValueError("pooling padding must be smaller than kernel size")

    def _windows(self, x, pad_value):
        """Return (windows (N,C,kh*kw,L), h_out, w_out) for NCHW ``x``."""
        if x.ndim != 4:
            raise ValueError(f"pooling expected NCHW input, got {x.shape}")
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        n, c, h, w = x.shape
        h_out = _out_size(h, kh, sh, ph)
        w_out = _out_size(w, kw, sw, pw)
        if ph or pw:
            x_pad = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                           constant_values=pad_value)
        else:
            x_pad = x
        # Reuse _im2col by folding channels into the batch axis.
        folded = x_pad.reshape(n * c, 1, x_pad.shape[2], x_pad.shape[3])
        cols = _im2col(folded, kh, kw, sh, sw, h_out, w_out)  # (N*C, kh*kw, L)
        return cols.reshape(n, c, kh * kw, h_out * w_out), h_out, w_out

    def _unwindows(self, dcols, x_shape, h_out, w_out):
        n, c, h, w = x_shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        folded = dcols.reshape(n * c, kh * kw, h_out * w_out)
        dx = _col2im(folded, (n * c, 1, h, w), kh, kw, sh, sw, ph, pw,
                     h_out, w_out)
        return dx.reshape(x_shape)


class MaxPool2D(_Pool2D):
    """Max pooling; gradient routes to the (first) argmax in each window."""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        windows, h_out, w_out = self._windows(x, pad_value=-np.inf)
        argmax = np.argmax(windows, axis=2)              # (N, C, L)
        out = np.max(windows, axis=2)
        self._cache = (x.shape, argmax, h_out, w_out)
        return out.reshape(x.shape[0], x.shape[1], h_out, w_out)

    def backward(self, grad_output):
        x_shape, argmax, h_out, w_out = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        n, c = x_shape[0], x_shape[1]
        kh, kw = self.kernel_size
        dwindows = np.zeros((n, c, kh * kw, h_out * w_out))
        np.put_along_axis(dwindows, argmax[:, :, None, :],
                          dy.reshape(n, c, 1, h_out * w_out), axis=2)
        return self._unwindows(dwindows, x_shape, h_out, w_out)


class AvgPool2D(_Pool2D):
    """Average pooling.

    ``count_include_pad=True`` (default, PyTorch behaviour) divides by the
    full ``kh*kw`` even for windows overlapping padding; with False it divides
    by the number of real elements in each window.
    """

    def __init__(self, kernel_size: IntOrPair,
                 stride: Optional[IntOrPair] = None,
                 padding: IntOrPair = 0,
                 count_include_pad: bool = True) -> None:
        super().__init__(kernel_size, stride, padding)
        self.count_include_pad = bool(count_include_pad)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        windows, h_out, w_out = self._windows(x, pad_value=0.0)
        kh, kw = self.kernel_size
        if self.count_include_pad:
            counts = np.full((1, 1, 1, h_out * w_out), float(kh * kw))
        else:
            ones, _, _ = self._windows(np.ones_like(x), pad_value=0.0)
            counts = ones.sum(axis=2, keepdims=True)     # (N, C, 1, L)
        out = windows.sum(axis=2) / counts[:, :, 0, :]
        self._cache = (x.shape, counts, h_out, w_out)
        return out.reshape(x.shape[0], x.shape[1], h_out, w_out)

    def backward(self, grad_output):
        x_shape, counts, h_out, w_out = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        n, c = x_shape[0], x_shape[1]
        kh, kw = self.kernel_size
        per_element = dy.reshape(n, c, 1, h_out * w_out) / counts
        dwindows = np.broadcast_to(per_element, (n, c, kh * kw, h_out * w_out))
        return self._unwindows(np.array(dwindows), x_shape, h_out, w_out)



# --------------------------------------------------------------------------- #
# Normalisation layers
# --------------------------------------------------------------------------- #
class BatchNorm(Layer):
    """Batch normalisation over the channel/feature axis.

    Accepts ``(N, D)`` (normalise each of the D features over the batch) or
    ``(N, C, H, W)`` (normalise each channel over batch *and* spatial dims).
    In training mode the batch mean / biased variance are used and the
    running statistics are updated with ``momentum`` (the running variance
    tracks the *unbiased* estimate, as in PyTorch); in eval mode the running
    statistics are used and nothing is updated.  ``gamma``/``beta`` are the
    learnable scale/shift (disable with ``affine=False``).
    """

    def __init__(self, num_features: int, eps: float = 1e-5,
                 momentum: float = 0.1, affine: bool = True) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must be in [0, 1]")
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.num_batches_tracked = 0
        self.gamma = self.beta = None
        if affine:
            self.gamma = self._register(
                Parameter(np.ones(num_features), name="gamma", no_decay=True))
            self.beta = self._register(
                Parameter(np.zeros(num_features), name="beta", no_decay=True))

    # -- shape plumbing: everything is computed on an (M, C) matrix ----------
    @staticmethod
    def _to_matrix(x):
        if x.ndim == 2:
            return x, (lambda m: m)
        if x.ndim == 4:
            n, c, h, w = x.shape
            mat = x.transpose(0, 2, 3, 1).reshape(-1, c)
            return mat, (lambda m: m.reshape(n, h, w, c).transpose(0, 3, 1, 2))
        raise ValueError(f"BatchNorm expects (N, D) or (N, C, H, W), got {x.shape}")

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        mat, restore = self._to_matrix(x)
        if mat.shape[1] != self.num_features:
            raise ValueError(
                f"BatchNorm expected {self.num_features} features, got {x.shape}")
        if self.training:
            if mat.shape[0] < 2:
                raise ValueError("BatchNorm training needs at least 2 samples "
                                 "per feature (batch*spatial)")
            mean = mat.mean(axis=0)
            var = mat.var(axis=0)                       # biased, for normalising
            unbiased = var * mat.shape[0] / (mat.shape[0] - 1)
            self.running_mean = (1 - self.momentum) * self.running_mean \
                + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var \
                + self.momentum * unbiased
            self.num_batches_tracked += 1
        else:
            mean, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = (mat - mean) * inv_std
        gamma = self.gamma.data if self.affine else 1.0
        beta = self.beta.data if self.affine else 0.0
        self._cache = (x.shape, xhat, inv_std, restore, self.training)
        return restore(xhat * gamma + beta)

    def backward(self, grad_output):
        shape, xhat, inv_std, restore, was_training = self._check_cache()
        dy_mat, _ = self._to_matrix(np.asarray(grad_output, dtype=np.float64))
        if self.affine:
            self._accumulate(self.gamma, (dy_mat * xhat).sum(axis=0))
            self._accumulate(self.beta, dy_mat.sum(axis=0))
            dxhat = dy_mat * self.gamma.data
        else:
            dxhat = dy_mat
        if was_training:
            m = dxhat.shape[0]
            # Standard batch-norm gradient (mean/var depend on every sample).
            dx = (inv_std / m) * (
                m * dxhat
                - dxhat.sum(axis=0)
                - xhat * (dxhat * xhat).sum(axis=0)
            )
        else:
            dx = dxhat * inv_std
        return restore(dx)


# Aliases matching the usual 1d/2d naming; the class itself handles both.
BatchNorm1d = BatchNorm
BatchNorm2d = BatchNorm


class LayerNorm(Layer):
    """Layer normalisation over the last ``len(normalized_shape)`` dims.

    Unlike BatchNorm the statistics are per-sample, so train and eval behave
    identically and a batch of one is fine.
    """

    def __init__(self, normalized_shape: Union[int, Sequence[int]],
                 eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        if isinstance(normalized_shape, (int, np.integer)):
            normalized_shape = (int(normalized_shape),)
        self.normalized_shape = tuple(int(s) for s in normalized_shape)
        if not self.normalized_shape or min(self.normalized_shape) <= 0:
            raise ValueError("normalized_shape must be positive")
        self.eps = float(eps)
        self.affine = bool(affine)
        self.gamma = self.beta = None
        if affine:
            self.gamma = self._register(Parameter(
                np.ones(self.normalized_shape), name="gamma", no_decay=True))
            self.beta = self._register(Parameter(
                np.zeros(self.normalized_shape), name="beta", no_decay=True))

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        k = len(self.normalized_shape)
        if x.shape[-k:] != self.normalized_shape:
            raise ValueError(
                f"LayerNorm expected trailing shape {self.normalized_shape}, "
                f"got {x.shape}")
        axes = tuple(range(x.ndim - k, x.ndim))
        mean = x.mean(axis=axes, keepdims=True)
        var = x.var(axis=axes, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = (x - mean) * inv_std
        gamma = self.gamma.data if self.affine else 1.0
        beta = self.beta.data if self.affine else 0.0
        self._cache = (xhat, inv_std, axes)
        return xhat * gamma + beta

    def backward(self, grad_output):
        xhat, inv_std, axes = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        if self.affine:
            reduce_axes = tuple(i for i in range(dy.ndim) if i not in axes)
            self._accumulate(self.gamma,
                             (dy * xhat).sum(axis=reduce_axes) if reduce_axes
                             else dy * xhat)
            self._accumulate(self.beta,
                             dy.sum(axis=reduce_axes) if reduce_axes else dy)
            dxhat = dy * self.gamma.data
        else:
            dxhat = dy
        m = int(np.prod(self.normalized_shape))
        dx = (inv_std / m) * (
            m * dxhat
            - dxhat.sum(axis=axes, keepdims=True)
            - xhat * (dxhat * xhat).sum(axis=axes, keepdims=True)
        )
        return dx


# --------------------------------------------------------------------------- #
# Activations (element-wise unless noted).  Each caches its input or output,
# whichever makes the derivative cheapest and most stable.
# --------------------------------------------------------------------------- #
class _Activation(Layer):
    def _forward_fn(self, x):  # pragma: no cover
        raise NotImplementedError

    def _derivative(self, cache):  # pragma: no cover
        raise NotImplementedError

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        y, cache = self._forward_fn(x)
        self._cache = cache
        return y

    def backward(self, grad_output):
        cache = self._check_cache()
        return np.asarray(grad_output, dtype=np.float64) * self._derivative(cache)


class ReLU(_Activation):
    """max(0, x); derivative at exactly 0 is taken as 0."""

    def _forward_fn(self, x):
        return np.maximum(x, 0.0), x

    def _derivative(self, x):
        return (x > 0).astype(np.float64)


class LeakyReLU(_Activation):
    """x if x > 0 else ``negative_slope * x``."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = float(negative_slope)

    def _forward_fn(self, x):
        return np.where(x > 0, x, self.negative_slope * x), x

    def _derivative(self, x):
        return np.where(x > 0, 1.0, self.negative_slope)


class ELU(_Activation):
    """x if x > 0 else ``alpha * (exp(x) - 1)``."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def _forward_fn(self, x):
        # expm1 on clipped input avoids overflow for large positive x.
        y = np.where(x > 0, x, self.alpha * np.expm1(np.minimum(x, 0.0)))
        return y, y

    def _derivative(self, y):
        return np.where(y > 0, 1.0, y + self.alpha)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class Sigmoid(_Activation):
    def _forward_fn(self, x):
        y = _sigmoid(x)
        return y, y

    def _derivative(self, y):
        return y * (1.0 - y)


class Tanh(_Activation):
    def _forward_fn(self, x):
        y = np.tanh(x)
        return y, y

    def _derivative(self, y):
        return 1.0 - y * y


class GELU(_Activation):
    """Gaussian-error linear unit, tanh approximation (as in GPT/BERT):

    ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`` with the exact
    derivative of that approximation (so gradient checks pass to ~1e-6).
    """

    _C = math.sqrt(2.0 / math.pi)

    def _forward_fn(self, x):
        u = self._C * (x + 0.044715 * x ** 3)
        return 0.5 * x * (1.0 + np.tanh(u)), x

    def _derivative(self, x):
        u = self._C * (x + 0.044715 * x ** 3)
        tanh_u = np.tanh(u)
        du = self._C * (1.0 + 3.0 * 0.044715 * x ** 2)
        return 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u ** 2) * du


class Swish(_Activation):
    """x * sigmoid(beta * x); beta=1 is SiLU."""

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = float(beta)

    def _forward_fn(self, x):
        s = _sigmoid(self.beta * x)
        return x * s, (x, s)

    def _derivative(self, cache):
        x, s = cache
        return s + self.beta * x * s * (1.0 - s)


SiLU = Swish


class Softmax(Layer):
    """Softmax along ``dim`` (default last axis), max-subtracted for stability.

    Backward uses the Jacobian-vector product
    ``dx = s * (dy - sum(dy * s, dim, keepdims))``.
    """

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        shifted = x - x.max(axis=self.dim, keepdims=True)
        exp = np.exp(shifted)
        y = exp / exp.sum(axis=self.dim, keepdims=True)
        self._cache = y
        return y

    def backward(self, grad_output):
        y = self._check_cache()
        dy = np.asarray(grad_output, dtype=np.float64)
        return y * (dy - (dy * y).sum(axis=self.dim, keepdims=True))
