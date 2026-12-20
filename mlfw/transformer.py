"""Transformer architecture from scratch in NumPy.

Implements scaled dot-product attention, multi-head attention
(self- and cross-), sinusoidal positional encoding, pre-norm encoder
and decoder blocks, a full encoder-decoder sequence-to-sequence model,
and a trainable encoder-only sequence classifier.  Every component has
a hand-derived backward pass; gradients are verified against finite
differences in ``tests/test_architectures.py``.

Conventions
-----------
* Activations are batch-first ``(batch, time, d_model)``.
* Masks are *additive* float arrays broadcastable to
  ``(batch, heads, T_query, T_key)`` with ``0`` for allowed positions
  and ``-inf`` (or a very negative number) for blocked ones.  Boolean
  masks (``True`` = blocked) are also accepted and converted.
* Parameters/gradients follow the same dict convention as
  ``mlfw.rnn``: ``params`` / ``grads`` with matching keys, gradients
  accumulate, updates are in-place.
* Blocks are *pre-norm* (LayerNorm inside each residual branch), which
  trains stably without learning-rate warmup at this scale, unlike the
  original post-norm layout.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "softmax",
    "scaled_dot_product_attention",
    "causal_mask",
    "padding_mask",
    "positional_encoding",
    "Linear",
    "LayerNorm",
    "FeedForward",
    "MultiHeadAttention",
    "EncoderBlock",
    "DecoderBlock",
    "TransformerEncoder",
    "TransformerDecoder",
    "Embedding",
    "TransformerSeq2Seq",
    "TransformerClassifier",
]


# ----------------------------------------------------------------------
# basic functions
# ----------------------------------------------------------------------
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=float)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _prepare_mask(mask, shape):
    """Return an additive float mask broadcastable to ``shape`` or None."""
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.dtype == bool:
        additive = np.where(mask, -1e9, 0.0)
    else:
        additive = np.where(np.isneginf(mask), -1e9, mask.astype(float))
    # Broadcasting check happens implicitly on addition; validate early.
    np.broadcast_shapes(additive.shape, shape)
    return additive


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V.

    Q: (..., T_q, d_k), K: (..., T_k, d_k), V: (..., T_k, d_v).
    Returns ``(output, weights)`` with output (..., T_q, d_v) and
    weights (..., T_q, T_k).  Rows of ``weights`` sum to 1; masked
    positions receive (numerically) zero weight.
    """
    Q, K, V = (np.asarray(a, dtype=float) for a in (Q, K, V))
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)
    additive = _prepare_mask(mask, scores.shape)
    if additive is not None:
        scores = scores + additive
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def causal_mask(seq_len: int) -> np.ndarray:
    """Additive (T, T) mask blocking attention to future positions."""
    blocked = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    return np.where(blocked, -np.inf, 0.0)


def padding_mask(lengths, max_len: int | None = None) -> np.ndarray:
    """Additive (B, 1, 1, T) mask blocking padded key positions.

    ``lengths[b]`` is the number of real tokens in row ``b``; keys at
    positions ``>= lengths[b]`` are blocked for every query/head.
    """
    lengths = np.asarray(lengths, dtype=int)
    T = int(max_len if max_len is not None else lengths.max())
    positions = np.arange(T)[None, :]
    blocked = positions >= lengths[:, None]          # (B, T)
    mask = np.where(blocked, -np.inf, 0.0)
    return mask[:, None, None, :]


def positional_encoding(max_len: int, d_model: int) -> np.ndarray:
    """Sinusoidal positional encoding table, shape (max_len, d_model).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    positions = np.arange(max_len)[:, None].astype(float)
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe = np.zeros((max_len, d_model))
    pe[:, 0::2] = np.sin(positions * div)
    pe[:, 1::2] = np.cos(positions * div[: pe[:, 1::2].shape[1]])
    return pe


# ----------------------------------------------------------------------
# module bookkeeping (composite modules aggregate sub-module params)
# ----------------------------------------------------------------------
class _Module:
    def __init__(self) -> None:
        self._own_params: dict[str, np.ndarray] = {}
        self._own_grads: dict[str, np.ndarray] = {}
        self._children: dict[str, "_Module"] = {}

    def _register(self, name: str, value: np.ndarray) -> None:
        self._own_params[name] = value
        self._own_grads[name] = np.zeros_like(value)

    def _add_child(self, name: str, module: "_Module") -> "_Module":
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

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))


def _xavier(rng, fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


# ----------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------
class Linear(_Module):
    """y = x W + b over the last axis; x may be (..., in_features)."""

    def __init__(self, in_features: int, out_features: int, seed: int = 0,
                 bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        rng = np.random.default_rng(seed)
        self._register("W", _xavier(rng, in_features, out_features))
        if bias:
            self._register("b", np.zeros(out_features))
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        self._cache = x
        y = x @ self._own_params["W"]
        if "b" in self._own_params:
            y = y + self._own_params["b"]
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x = self._cache
        x2 = x.reshape(-1, self.in_features)
        dy2 = dy.reshape(-1, self.out_features)
        self._own_grads["W"] += x2.T @ dy2
        if "b" in self._own_grads:
            self._own_grads["b"] += dy2.sum(axis=0)
        return dy @ self._own_params["W"].T


class LayerNorm(_Module):
    """Layer normalisation over the last axis with learnable gain/bias."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model, self.eps = d_model, eps
        self._register("gamma", np.ones(d_model))
        self._register("beta", np.zeros(d_model))
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * inv_std
        self._cache = (x_hat, inv_std)
        return x_hat * self._own_params["gamma"] + self._own_params["beta"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x_hat, inv_std = self._cache
        gamma = self._own_params["gamma"]
        # Sum over every axis except the feature axis.
        reduce_axes = tuple(range(dy.ndim - 1))
        self._own_grads["gamma"] += np.sum(dy * x_hat, axis=reduce_axes)
        self._own_grads["beta"] += np.sum(dy, axis=reduce_axes)
        dx_hat = dy * gamma
        d = self.d_model
        # Standard LayerNorm backward (per-row, over feature axis).
        sum_dx_hat = dx_hat.sum(axis=-1, keepdims=True)
        sum_dx_hat_xhat = np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        dx = (inv_std / d) * (d * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_xhat)
        return dx


class FeedForward(_Module):
    """Position-wise FFN: Linear -> activation -> Linear.

    Activation is ReLU by default; ``"silu"`` (Swish) is also
    supported.  Both have exact hand-coded derivatives.
    """

    def __init__(self, d_model: int, d_ff: int, seed: int = 0,
                 activation: str = "relu"):
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError("activation must be 'relu' or 'silu'")
        self.activation = activation
        self.lin1 = self._add_child("lin1", Linear(d_model, d_ff, seed=seed))
        self.lin2 = self._add_child("lin2", Linear(d_ff, d_model, seed=seed + 1))
        self._pre_act = None

    def _act(self, x):
        if self.activation == "relu":
            return np.maximum(x, 0.0)
        return x / (1.0 + np.exp(-x))  # silu; |x| here stays moderate

    def _act_grad(self, x):
        if self.activation == "relu":
            return (x > 0).astype(float)
        s = 1.0 / (1.0 + np.exp(-x))
        return s + x * s * (1.0 - s)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._pre_act = self.lin1.forward(x)
        return self.lin2.forward(self._act(self._pre_act))

    def backward(self, dy: np.ndarray) -> np.ndarray:
        d_act = self.lin2.backward(dy)
        d_pre = d_act * self._act_grad(self._pre_act)
        return self.lin1.backward(d_pre)


class MultiHeadAttention(_Module):
    """Multi-head attention with manual backward.

    ``forward(x, mask=None, context=None)``: queries come from ``x``
    (B, T_q, D); keys/values come from ``context`` (B, T_k, D), which
    defaults to ``x`` (self-attention).  ``backward(dy)`` returns
    ``(dx, dcontext)``; for self-attention ``dcontext`` is ``None``
    and all three paths are summed into ``dx``.
    """

    def __init__(self, d_model: int, num_heads: int, seed: int = 0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.Wq = self._add_child("Wq", Linear(d_model, d_model, seed=seed))
        self.Wk = self._add_child("Wk", Linear(d_model, d_model, seed=seed + 1))
        self.Wv = self._add_child("Wv", Linear(d_model, d_model, seed=seed + 2))
        self.Wo = self._add_child("Wo", Linear(d_model, d_model, seed=seed + 3))
        self._cache = None
        self.last_weights = None  # exposed for inspection/tests

    def _split_heads(self, x):
        B, T, _ = x.shape
        return x.reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, x):
        B, _, T, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

    def forward(self, x, mask=None, context=None):
        x = np.asarray(x, dtype=float)
        self_attn = context is None
        context = x if self_attn else np.asarray(context, dtype=float)
        Q = self._split_heads(self.Wq.forward(x))
        K = self._split_heads(self.Wk.forward(context))
        V = self._split_heads(self.Wv.forward(context))
        attn_out, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
        self.last_weights = weights
        merged = self._merge_heads(attn_out)
        out = self.Wo.forward(merged)
        self._cache = (Q, K, V, weights, self_attn)
        return out

    def backward(self, dy):
        Q, K, V, weights, self_attn = self._cache
        d_merged = self.Wo.backward(dy)
        d_attn = self._split_heads(d_merged)                 # (B,H,Tq,dh)
        # attn_out = weights @ V
        dV = np.swapaxes(weights, -1, -2) @ d_attn
        d_weights = d_attn @ np.swapaxes(V, -1, -2)
        # softmax Jacobian: dS = W * (dW - sum(dW * W))
        d_scores = weights * (d_weights
                              - np.sum(d_weights * weights, axis=-1, keepdims=True))
        d_scores = d_scores / np.sqrt(self.head_dim)
        dQ = d_scores @ K
        dK = np.swapaxes(d_scores, -1, -2) @ Q
        dx = self.Wq.backward(self._merge_heads(dQ))
        d_context = (self.Wk.backward(self._merge_heads(dK))
                     + self.Wv.backward(self._merge_heads(dV)))
        if self_attn:
            return dx + d_context, None
        return dx, d_context


# ----------------------------------------------------------------------
# encoder / decoder blocks (pre-norm)
# ----------------------------------------------------------------------
class EncoderBlock(_Module):
    """x += Attn(LN(x));  x += FFN(LN(x))."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, seed: int = 0):
        super().__init__()
        self.ln1 = self._add_child("ln1", LayerNorm(d_model))
        self.attn = self._add_child(
            "attn", MultiHeadAttention(d_model, num_heads, seed=seed))
        self.ln2 = self._add_child("ln2", LayerNorm(d_model))
        self.ffn = self._add_child(
            "ffn", FeedForward(d_model, d_ff, seed=seed + 10))

    def forward(self, x, mask=None):
        x = x + self.attn.forward(self.ln1.forward(x), mask=mask)
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, dy):
        # Second residual branch.
        dx = dy + self.ln2.backward(self.ffn.backward(dy))
        # First residual branch.
        d_attn_in, _ = self.attn.backward(dx)
        dx = dx + self.ln1.backward(d_attn_in)
        return dx


class DecoderBlock(_Module):
    """Masked self-attention, cross-attention to encoder output, FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, seed: int = 0):
        super().__init__()
        self.ln1 = self._add_child("ln1", LayerNorm(d_model))
        self.self_attn = self._add_child(
            "self_attn", MultiHeadAttention(d_model, num_heads, seed=seed))
        self.ln2 = self._add_child("ln2", LayerNorm(d_model))
        self.cross_attn = self._add_child(
            "cross_attn", MultiHeadAttention(d_model, num_heads, seed=seed + 10))
        self.ln3 = self._add_child("ln3", LayerNorm(d_model))
        self.ffn = self._add_child(
            "ffn", FeedForward(d_model, d_ff, seed=seed + 20))

    def forward(self, x, enc_out, self_mask=None, cross_mask=None):
        x = x + self.self_attn.forward(self.ln1.forward(x), mask=self_mask)
        x = x + self.cross_attn.forward(
            self.ln2.forward(x), mask=cross_mask, context=enc_out)
        x = x + self.ffn.forward(self.ln3.forward(x))
        return x

    def backward(self, dy):
        """Returns (dx, d_enc_out)."""
        dx = dy + self.ln3.backward(self.ffn.backward(dy))
        d_cross_in, d_enc = self.cross_attn.backward(dx)
        dx = dx + self.ln2.backward(d_cross_in)
        d_self_in, _ = self.self_attn.backward(dx)
        dx = dx + self.ln1.backward(d_self_in)
        return dx, d_enc


class TransformerEncoder(_Module):
    """Stack of encoder blocks + final LayerNorm (pre-norm style)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int = 2, seed: int = 0):
        super().__init__()
        self.blocks = [
            self._add_child(f"block{i}",
                            EncoderBlock(d_model, num_heads, d_ff,
                                         seed=seed + 100 * i))
            for i in range(num_layers)
        ]
        self.final_ln = self._add_child("final_ln", LayerNorm(d_model))

    def forward(self, x, mask=None):
        for block in self.blocks:
            x = block.forward(x, mask=mask)
        return self.final_ln.forward(x)

    def backward(self, dy):
        dx = self.final_ln.backward(dy)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        return dx


class TransformerDecoder(_Module):
    """Stack of decoder blocks + final LayerNorm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int = 2, seed: int = 0):
        super().__init__()
        self.blocks = [
            self._add_child(f"block{i}",
                            DecoderBlock(d_model, num_heads, d_ff,
                                         seed=seed + 100 * i))
            for i in range(num_layers)
        ]
        self.final_ln = self._add_child("final_ln", LayerNorm(d_model))

    def forward(self, x, enc_out, self_mask=None, cross_mask=None):
        for block in self.blocks:
            x = block.forward(x, enc_out, self_mask=self_mask,
                              cross_mask=cross_mask)
        return self.final_ln.forward(x)

    def backward(self, dy):
        dx = self.final_ln.backward(dy)
        d_enc_total = None
        for block in reversed(self.blocks):
            dx, d_enc = block.backward(dx)
            d_enc_total = d_enc if d_enc_total is None else d_enc_total + d_enc
        return dx, d_enc_total


class Embedding(_Module):
    """Token embedding lookup with scatter-add backward."""

    def __init__(self, vocab_size: int, d_model: int, seed: int = 0):
        super().__init__()
        self.vocab_size, self.d_model = vocab_size, d_model
        rng = np.random.default_rng(seed)
        self._register("W", rng.standard_normal((vocab_size, d_model))
                       * (1.0 / np.sqrt(d_model)))
        self._ids = None

    def forward(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=int)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab_size):
            raise ValueError("token id out of vocabulary range")
        self._ids = ids
        # Scale by sqrt(d_model) as in the original paper.
        return self._own_params["W"][ids] * np.sqrt(self.d_model)

    def backward(self, dy: np.ndarray) -> None:
        np.add.at(self._own_grads["W"], self._ids.ravel(),
                  (dy * np.sqrt(self.d_model)).reshape(-1, self.d_model))


# ----------------------------------------------------------------------
# full models
# ----------------------------------------------------------------------
class TransformerSeq2Seq(_Module):
    """Encoder-decoder transformer over token ids.

    ``forward(src_ids, tgt_ids)`` returns vocabulary logits for every
    target position; the causal mask is applied internally, so target
    position t can only attend to targets <= t (teacher forcing with
    inputs shifted by the caller, as usual).
    """

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 32,
                 num_heads: int = 4, d_ff: int = 64, num_layers: int = 2,
                 max_len: int = 128, seed: int = 0):
        super().__init__()
        self.d_model, self.max_len = d_model, max_len
        self.src_emb = self._add_child("src_emb", Embedding(src_vocab, d_model, seed))
        self.tgt_emb = self._add_child(
            "tgt_emb", Embedding(tgt_vocab, d_model, seed + 1))
        self.encoder = self._add_child(
            "encoder", TransformerEncoder(d_model, num_heads, d_ff,
                                          num_layers, seed=seed + 10))
        self.decoder = self._add_child(
            "decoder", TransformerDecoder(d_model, num_heads, d_ff,
                                          num_layers, seed=seed + 1000))
        self.out = self._add_child("out", Linear(d_model, tgt_vocab, seed=seed + 2))
        self._pe = positional_encoding(max_len, d_model)

    def _embed(self, emb: Embedding, ids: np.ndarray) -> np.ndarray:
        T = ids.shape[1]
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        return emb.forward(ids) + self._pe[None, :T]

    def encode(self, src_ids, src_mask=None):
        return self.encoder.forward(self._embed(self.src_emb, src_ids),
                                    mask=src_mask)

    def forward(self, src_ids, tgt_ids, src_mask=None):
        enc_out = self.encode(src_ids, src_mask=src_mask)
        tgt = self._embed(self.tgt_emb, tgt_ids)
        mask = causal_mask(tgt_ids.shape[1])
        dec_out = self.decoder.forward(tgt, enc_out, self_mask=mask,
                                       cross_mask=src_mask)
        return self.out.forward(dec_out)

    def backward(self, dlogits):
        """Full backward from d loss / d logits; fills ``self.grads``."""
        d_dec = self.out.backward(dlogits)
        d_tgt, d_enc = self.decoder.backward(d_dec)
        self.tgt_emb.backward(d_tgt)
        d_src = self.encoder.backward(d_enc)
        self.src_emb.backward(d_src)


class TransformerClassifier(_Module):
    """Encoder-only transformer + mean pooling + linear head.

    Trainable end-to-end with Adam; used on the synthetic sequence
    task in the tests.  Loss is mean softmax cross-entropy.
    """

    def __init__(self, vocab_size: int, num_classes: int, d_model: int = 32,
                 num_heads: int = 4, d_ff: int = 64, num_layers: int = 2,
                 max_len: int = 128, seed: int = 0):
        super().__init__()
        self.d_model, self.max_len = d_model, max_len
        self.num_classes = num_classes
        self.emb = self._add_child("emb", Embedding(vocab_size, d_model, seed))
        self.encoder = self._add_child(
            "encoder", TransformerEncoder(d_model, num_heads, d_ff,
                                          num_layers, seed=seed + 10))
        self.head = self._add_child(
            "head", Linear(d_model, num_classes, seed=seed + 2))
        self._pe = positional_encoding(max_len, d_model)
        self._adam_m, self._adam_v, self._step = {}, {}, 0
        self._seq_len = None

    def forward(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=int)
        T = ids.shape[1]
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        self._seq_len = T
        x = self.emb.forward(ids) + self._pe[None, :T]
        enc = self.encoder.forward(x)
        pooled = enc.mean(axis=1)
        return self.head.forward(pooled)

    def loss_and_backward(self, ids: np.ndarray, y: np.ndarray):
        y = np.asarray(y, dtype=int)
        logits = self.forward(ids)
        B = ids.shape[0]
        probs = softmax(logits, axis=1)
        loss = -float(np.mean(np.log(probs[np.arange(B), y] + 1e-12)))
        accuracy = float(np.mean(np.argmax(logits, axis=1) == y))
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        self.zero_grad()
        d_pooled = self.head.backward(dlogits)
        # Mean pooling: distribute equally over time.
        d_enc = np.repeat((d_pooled / self._seq_len)[:, None, :],
                          self._seq_len, axis=1)
        d_x = self.encoder.backward(d_enc)
        self.emb.backward(d_x)
        return loss, accuracy

    def predict(self, ids: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(ids), axis=1)

    def train_step(self, ids: np.ndarray, y: np.ndarray, lr: float = 0.005,
                   clip_norm: float = 5.0):
        loss, accuracy = self.loss_and_backward(ids, y)
        grads = self.grads
        norm = float(np.sqrt(sum(np.sum(g ** 2) for g in grads.values())))
        if norm > clip_norm:
            for g in grads.values():
                g *= clip_norm / norm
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
