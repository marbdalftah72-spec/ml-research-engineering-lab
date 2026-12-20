"""Convolutional networks from scratch in NumPy (NCHW layout).

Implements Conv2D via im2col/col2im, max/average/global pooling,
BatchNorm2D, ReLU, Dropout, Flatten, Linear, a ``Sequential``
container, a ``conv_block`` builder (conv -> BN -> ReLU -> pool), a
ResNet-style residual block, and a small ResNet classifier.  Every
layer has a hand-derived backward pass verified against finite
differences in ``tests/test_architectures.py``.

Conventions match ``mlfw.rnn`` / ``mlfw.transformer``: parameters in
``params``, accumulating gradients in ``grads``, in-place updates.
Images are NCHW float arrays.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "im2col",
    "col2im",
    "conv_output_shape",
    "Conv2D",
    "ReLU",
    "MaxPool2D",
    "AvgPool2D",
    "GlobalAvgPool2D",
    "BatchNorm2D",
    "Dropout",
    "Flatten",
    "Linear",
    "Sequential",
    "conv_block",
    "ResidualBlock",
    "SmallResNet",
]


# ----------------------------------------------------------------------
# im2col machinery
# ----------------------------------------------------------------------
def conv_output_shape(H: int, W: int, kernel, stride=1, padding=0,
                      dilation=1):
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
    h_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    w_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return h_out, w_out


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def im2col(X: np.ndarray, kernel, stride=1, padding=0, dilation=1) -> np.ndarray:
    """Expand sliding patches of X (N, C, H, W) into columns.

    Returns shape (N, C*KH*KW, H_out*W_out); column ordering is
    (channel, kh, kw) so it matches ``W.reshape(F, -1)`` for a weight
    tensor of shape (F, C, KH, KW).
    """
    N, C, H, W = X.shape
    kh, kw = _pair(kernel)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    h_out, w_out = conv_output_shape(H, W, kernel, stride, padding, dilation)
    if h_out <= 0 or w_out <= 0:
        raise ValueError("kernel/stride/padding produce empty output")
    X_pad = np.pad(X, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    cols = np.empty((N, C, kh, kw, h_out, w_out), dtype=X.dtype)
    for i in range(kh):
        i_end = i * dh + sh * h_out
        for j in range(kw):
            j_end = j * dw + sw * w_out
            cols[:, :, i, j] = X_pad[:, :, i * dh:i_end:sh, j * dw:j_end:sw]
    return cols.reshape(N, C * kh * kw, h_out * w_out)


def col2im(cols: np.ndarray, X_shape, kernel, stride=1, padding=0,
           dilation=1) -> np.ndarray:
    """Inverse of :func:`im2col` (scatter-add overlapping patches)."""
    N, C, H, W = X_shape
    kh, kw = _pair(kernel)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    h_out, w_out = conv_output_shape(H, W, kernel, stride, padding, dilation)
    cols6 = cols.reshape(N, C, kh, kw, h_out, w_out)
    X_pad = np.zeros((N, C, H + 2 * ph, W + 2 * pw), dtype=cols.dtype)
    for i in range(kh):
        i_end = i * dh + sh * h_out
        for j in range(kw):
            j_end = j * dw + sw * w_out
            X_pad[:, :, i * dh:i_end:sh, j * dw:j_end:sw] += cols6[:, :, i, j]
    if ph == 0 and pw == 0:
        return X_pad
    return X_pad[:, :, ph:ph + H, pw:pw + W]


# ----------------------------------------------------------------------
# module bookkeeping
# ----------------------------------------------------------------------
class _Module:
    def __init__(self) -> None:
        self._own_params: dict[str, np.ndarray] = {}
        self._own_grads: dict[str, np.ndarray] = {}
        self._children: dict[str, "_Module"] = {}
        self.training = True

    def _register(self, name, value):
        self._own_params[name] = value
        self._own_grads[name] = np.zeros_like(value)

    def _add_child(self, name, module):
        self._children[name] = module
        return module

    @property
    def params(self) -> dict:
        merged = dict(self._own_params)
        for name, child in self._children.items():
            for k, v in child.params.items():
                merged[f"{name}.{k}"] = v
        return merged

    @property
    def grads(self) -> dict:
        merged = dict(self._own_grads)
        for name, child in self._children.items():
            for k, v in child.grads.items():
                merged[f"{name}.{k}"] = v
        return merged

    def zero_grad(self) -> None:
        for g in self._own_grads.values():
            g[...] = 0.0
        for child in self._children.values():
            child.zero_grad()

    def train(self, mode: bool = True):
        self.training = mode
        for child in self._children.values():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))


# ----------------------------------------------------------------------
# layers
# ----------------------------------------------------------------------
class Conv2D(_Module):
    """2-D cross-correlation (the deep-learning "convolution").

    Weight shape (out_channels, in_channels, KH, KW), He initialised.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size=3,
                 stride=1, padding=0, dilation=1, bias: bool = True,
                 seed: int = 0):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride, self.padding, self.dilation = stride, padding, dilation
        kh, kw = self.kernel_size
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_channels * kh * kw))  # He init
        self._register("W", rng.standard_normal(
            (out_channels, in_channels, kh, kw)) * scale)
        if bias:
            self._register("b", np.zeros(out_channels))
        self._cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 4 or X.shape[1] != self.in_channels:
            raise ValueError(
                f"expected (N, {self.in_channels}, H, W), got {X.shape}")
        N, _, H, W = X.shape
        h_out, w_out = conv_output_shape(
            H, W, self.kernel_size, self.stride, self.padding, self.dilation)
        cols = im2col(X, self.kernel_size, self.stride, self.padding,
                      self.dilation)                       # (N, C*KH*KW, L)
        W2 = self._own_params["W"].reshape(self.out_channels, -1)
        out = W2 @ cols                                    # (N, F, L)
        if "b" in self._own_params:
            out = out + self._own_params["b"][None, :, None]
        self._cache = (X.shape, cols)
        return out.reshape(N, self.out_channels, h_out, w_out)

    def backward(self, dY: np.ndarray) -> np.ndarray:
        X_shape, cols = self._cache
        N = X_shape[0]
        dY2 = dY.reshape(N, self.out_channels, -1)         # (N, F, L)
        W2 = self._own_params["W"].reshape(self.out_channels, -1)
        dW2 = np.einsum("nfl,ncl->fc", dY2, cols)
        self._own_grads["W"] += dW2.reshape(self._own_params["W"].shape)
        if "b" in self._own_grads:
            self._own_grads["b"] += dY2.sum(axis=(0, 2))
        dcols = np.einsum("fc,nfl->ncl", W2, dY2)
        return col2im(dcols, X_shape, self.kernel_size, self.stride,
                      self.padding, self.dilation)


class ReLU(_Module):
    def forward(self, X):
        self._mask = np.asarray(X) > 0
        return np.maximum(X, 0.0)

    def backward(self, dY):
        return dY * self._mask


class MaxPool2D(_Module):
    """Max pooling; gradient routes to the argmax position only.

    Ties are broken toward the first position (NumPy argmax), so the
    backward is a valid subgradient.
    """

    def __init__(self, kernel_size=2, stride=None, padding=0):
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)
        self.padding = padding
        self._cache = None

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        N, C, H, W = X.shape
        kh, kw = self.kernel_size
        h_out, w_out = conv_output_shape(H, W, self.kernel_size,
                                         self.stride, self.padding)
        # Reuse im2col per-channel by folding C into the batch axis.
        cols = im2col(X.reshape(N * C, 1, H, W), self.kernel_size,
                      self.stride, self.padding)           # (N*C, KH*KW, L)
        if self.padding:
            # Padded cells must never win the max: im2col padded with
            # zeros, which would beat negative activations.  This
            # simple implementation therefore rejects padding.
            raise ValueError("MaxPool2D padding is not supported")
        argmax = np.argmax(cols, axis=1)                   # (N*C, L)
        out = np.max(cols, axis=1)
        self._cache = (X.shape, argmax, cols.shape)
        return out.reshape(N, C, h_out, w_out)

    def backward(self, dY):
        X_shape, argmax, cols_shape = self._cache
        N, C, H, W = X_shape
        dcols = np.zeros(cols_shape)
        np.put_along_axis(dcols, argmax[:, None, :],
                          dY.reshape(N * C, 1, -1), axis=1)
        return col2im(dcols, (N * C, 1, H, W), self.kernel_size,
                      self.stride, self.padding).reshape(X_shape)


class AvgPool2D(_Module):
    def __init__(self, kernel_size=2, stride=None, padding=0):
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)
        self.padding = padding
        self._cache = None

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        N, C, H, W = X.shape
        h_out, w_out = conv_output_shape(H, W, self.kernel_size,
                                         self.stride, self.padding)
        cols = im2col(X.reshape(N * C, 1, H, W), self.kernel_size,
                      self.stride, self.padding)
        self._cache = X.shape
        return cols.mean(axis=1).reshape(N, C, h_out, w_out)

    def backward(self, dY):
        N, C, H, W = self._cache
        kh, kw = self.kernel_size
        dcols = np.repeat((dY.reshape(N * C, 1, -1) / (kh * kw)),
                          kh * kw, axis=1)
        return col2im(dcols, (N * C, 1, H, W), self.kernel_size,
                      self.stride, self.padding).reshape(self._cache)


class GlobalAvgPool2D(_Module):
    """(N, C, H, W) -> (N, C): mean over spatial positions."""

    def forward(self, X):
        self._shape = X.shape
        return X.mean(axis=(2, 3))

    def backward(self, dY):
        N, C, H, W = self._shape
        return np.broadcast_to(dY[:, :, None, None] / (H * W),
                               self._shape).copy()


class BatchNorm2D(_Module):
    """Per-channel batch normalisation over (N, H, W).

    Train mode uses batch statistics and updates running estimates
    with ``momentum``; eval mode uses the running estimates.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5,
                 momentum: float = 0.1):
        super().__init__()
        self.num_channels, self.eps, self.momentum = num_channels, eps, momentum
        self._register("gamma", np.ones(num_channels))
        self._register("beta", np.zeros(num_channels))
        self.running_mean = np.zeros(num_channels)
        self.running_var = np.ones(num_channels)
        self._cache = None

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        if self.training:
            mean = X.mean(axis=(0, 2, 3))
            var = X.var(axis=(0, 2, 3))
            self.running_mean = ((1 - self.momentum) * self.running_mean
                                 + self.momentum * mean)
            self.running_var = ((1 - self.momentum) * self.running_var
                                + self.momentum * var)
        else:
            mean, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (X - mean[None, :, None, None]) * inv_std[None, :, None, None]
        self._cache = (x_hat, inv_std, self.training)
        return (x_hat * self._own_params["gamma"][None, :, None, None]
                + self._own_params["beta"][None, :, None, None])

    def backward(self, dY):
        x_hat, inv_std, was_training = self._cache
        gamma = self._own_params["gamma"]
        self._own_grads["gamma"] += np.sum(dY * x_hat, axis=(0, 2, 3))
        self._own_grads["beta"] += np.sum(dY, axis=(0, 2, 3))
        dx_hat = dY * gamma[None, :, None, None]
        if not was_training:
            return dx_hat * inv_std[None, :, None, None]
        # Full BN backward: m = number of elements per channel.
        m = dY.shape[0] * dY.shape[2] * dY.shape[3]
        sum_dx_hat = dx_hat.sum(axis=(0, 2, 3), keepdims=True)
        sum_dx_hat_xhat = np.sum(dx_hat * x_hat, axis=(0, 2, 3), keepdims=True)
        return (inv_std[None, :, None, None] / m) * (
            m * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_xhat)


class Dropout(_Module):
    """Inverted dropout; identity in eval mode."""

    def __init__(self, p: float = 0.5, seed: int = 0):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p = p
        self._rng = np.random.default_rng(seed)
        self._mask = None

    def forward(self, X):
        if not self.training or self.p == 0.0:
            self._mask = None
            return X
        keep = 1.0 - self.p
        self._mask = (self._rng.random(X.shape) < keep) / keep
        return X * self._mask

    def backward(self, dY):
        return dY if self._mask is None else dY * self._mask


class Flatten(_Module):
    """(N, C, H, W) -> (N, C*H*W)."""

    def forward(self, X):
        self._shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dY):
        return dY.reshape(self._shape)


class Linear(_Module):
    """y = x W + b for x of shape (N, in_features)."""

    def __init__(self, in_features: int, out_features: int, seed: int = 0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + out_features))
        self._register("W", rng.uniform(-limit, limit,
                                        size=(in_features, out_features)))
        self._register("b", np.zeros(out_features))
        self._x = None

    def forward(self, X):
        self._x = np.asarray(X, dtype=float)
        return self._x @ self._own_params["W"] + self._own_params["b"]

    def backward(self, dY):
        self._own_grads["W"] += self._x.T @ dY
        self._own_grads["b"] += dY.sum(axis=0)
        return dY @ self._own_params["W"].T


class Sequential(_Module):
    """Chain modules: forward left-to-right, backward right-to-left."""

    def __init__(self, *modules: _Module):
        super().__init__()
        self.modules = list(modules)
        for i, module in enumerate(self.modules):
            self._add_child(str(i), module)

    def forward(self, X):
        for module in self.modules:
            X = module.forward(X)
        return X

    def backward(self, dY):
        for module in reversed(self.modules):
            dY = module.backward(dY)
        return dY

    def __len__(self):
        return len(self.modules)


def conv_block(in_channels: int, out_channels: int, kernel_size: int = 3,
               padding: int | None = None, pool: bool = False,
               batchnorm: bool = True, seed: int = 0) -> Sequential:
    """Build Conv -> [BatchNorm] -> ReLU -> [MaxPool2x2].

    Default padding keeps spatial size for odd kernels
    (``kernel_size // 2``).
    """
    if padding is None:
        padding = kernel_size // 2
    layers: list[_Module] = [
        Conv2D(in_channels, out_channels, kernel_size,
               padding=padding, bias=not batchnorm, seed=seed)
    ]
    if batchnorm:
        layers.append(BatchNorm2D(out_channels))
    layers.append(ReLU())
    if pool:
        layers.append(MaxPool2D(2))
    return Sequential(*layers)


# ----------------------------------------------------------------------
# ResNet-style network
# ----------------------------------------------------------------------
class ResidualBlock(_Module):
    """Two 3x3 convs with a skip connection (He et al., 2015).

    A 1x1 projection shortcut is used when stride != 1 or the channel
    count changes; otherwise the shortcut is the identity.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 seed: int = 0):
        super().__init__()
        self.stride = stride
        self.conv1 = self._add_child("conv1", Conv2D(
            in_channels, out_channels, 3, stride=stride, padding=1,
            bias=False, seed=seed))
        self.bn1 = self._add_child("bn1", BatchNorm2D(out_channels))
        self.relu1 = self._add_child("relu1", ReLU())
        self.conv2 = self._add_child("conv2", Conv2D(
            out_channels, out_channels, 3, padding=1, bias=False,
            seed=seed + 1))
        self.bn2 = self._add_child("bn2", BatchNorm2D(out_channels))
        self.relu_out = self._add_child("relu_out", ReLU())
        if stride != 1 or in_channels != out_channels:
            self.shortcut = self._add_child("shortcut", Sequential(
                Conv2D(in_channels, out_channels, 1, stride=stride,
                       bias=False, seed=seed + 2),
                BatchNorm2D(out_channels),
            ))
        else:
            self.shortcut = None

    def forward(self, X):
        identity = X if self.shortcut is None else self.shortcut.forward(X)
        out = self.relu1.forward(self.bn1.forward(self.conv1.forward(X)))
        out = self.bn2.forward(self.conv2.forward(out))
        return self.relu_out.forward(out + identity)

    def backward(self, dY):
        # Gradient wrt (main_branch_out + identity).
        d_res = self.relu_out.backward(dY)
        # Main branch.
        d = self.bn2.backward(d_res)
        d = self.conv2.backward(d)
        d = self.relu1.backward(d)
        d = self.bn1.backward(d)
        d_main = self.conv1.backward(d)
        # Shortcut branch (identity passes d_res through unchanged).
        d_short = d_res if self.shortcut is None else self.shortcut.backward(d_res)
        return d_main + d_short


class SmallResNet(_Module):
    """Small ResNet classifier for tiny images.

    Stem 3x3 conv, then three stages of residual blocks with widths
    ``width, 2*width, 4*width`` (stages 2 and 3 downsample by 2),
    global average pooling and a linear head.  Works for inputs as
    small as 8x8.  Trainable end-to-end via :meth:`train_step` (Adam).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10,
                 width: int = 8, blocks_per_stage=(1, 1, 1), seed: int = 0):
        super().__init__()
        self.num_classes = num_classes
        self.stem = self._add_child("stem", Sequential(
            Conv2D(in_channels, width, 3, padding=1, bias=False, seed=seed),
            BatchNorm2D(width),
            ReLU(),
        ))
        stages, channels = [], width
        for stage_idx, n_blocks in enumerate(blocks_per_stage):
            out_ch = width * (2 ** stage_idx)
            blocks = []
            for block_idx in range(n_blocks):
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                blocks.append(ResidualBlock(
                    channels, out_ch, stride=stride,
                    seed=seed + 10 * stage_idx + block_idx))
                channels = out_ch
            stages.append(Sequential(*blocks))
        self.stages = [self._add_child(f"stage{i}", s)
                       for i, s in enumerate(stages)]
        self.pool = self._add_child("pool", GlobalAvgPool2D())
        self.head = self._add_child(
            "head", Linear(channels, num_classes, seed=seed + 99))
        self._adam_m, self._adam_v, self._step = {}, {}, 0

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (N, C, H, W) -> logits (N, num_classes)."""
        out = self.stem.forward(np.asarray(X, dtype=float))
        for stage in self.stages:
            out = stage.forward(out)
        return self.head.forward(self.pool.forward(out))

    def backward(self, dlogits: np.ndarray) -> np.ndarray:
        d = self.pool.backward(self.head.backward(dlogits))
        for stage in reversed(self.stages):
            d = stage.backward(d)
        return self.stem.backward(d)

    def loss_and_backward(self, X, y):
        y = np.asarray(y, dtype=int)
        logits = self.forward(X)
        N = X.shape[0]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -float(np.mean(np.log(probs[np.arange(N), y] + 1e-12)))
        accuracy = float(np.mean(np.argmax(logits, axis=1) == y))
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N
        self.zero_grad()
        self.backward(dlogits)
        return loss, accuracy

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def train_step(self, X, y, lr: float = 0.005):
        loss, accuracy = self.loss_and_backward(X, y)
        grads = self.grads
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
            p -= lr * (m / (1 - beta1 ** self._step)) / (
                np.sqrt(v / (1 - beta2 ** self._step)) + eps)
        return loss, accuracy
