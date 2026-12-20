"""Tests for mlfw.rnn, mlfw.transformer and mlfw.cnn.

Run with either:
    python -m unittest tests.test_architectures   (from 03_ml_framework/)
    python tests/test_architectures.py

Gradient checks use central finite differences on randomly sampled
entries of each parameter/input array, comparing against the manual
backward passes with an absolute tolerance of 1e-5 (observed errors
are typically < 1e-8).
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlfw import cnn, rnn, transformer  # noqa: E402
from mlfw.cnn import (  # noqa: E402
    AvgPool2D, BatchNorm2D, Conv2D, Dropout, Flatten, GlobalAvgPool2D,
    Linear as CNNLinear, MaxPool2D, ReLU, ResidualBlock, Sequential,
    SmallResNet, col2im, conv_block, conv_output_shape, im2col,
)
from mlfw.rnn import (  # noqa: E402
    GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell, SequenceClassifier,
    clip_grad_norm, global_grad_norm, sigmoid,
)
from mlfw.transformer import (  # noqa: E402
    DecoderBlock, Embedding, EncoderBlock, FeedForward, LayerNorm,
    MultiHeadAttention, TransformerClassifier, TransformerDecoder,
    TransformerEncoder, TransformerSeq2Seq, causal_mask, padding_mask,
    positional_encoding, scaled_dot_product_attention, softmax,
)


def assert_gradcheck(testcase, loss_fn, pairs, samples=6, eps=1e-6,
                     atol=1e-5, seed=123):
    """pairs: list of (array, analytic_grad) with identical shapes."""
    rng = np.random.default_rng(seed)
    for arr, grad in pairs:
        testcase.assertEqual(arr.shape, grad.shape)
        flat_idx = rng.choice(arr.size, size=min(samples, arr.size),
                               replace=False)
        for flat in flat_idx:
            idx = np.unravel_index(flat, arr.shape)
            orig = arr[idx]
            arr[idx] = orig + eps
            loss_plus = loss_fn()
            arr[idx] = orig - eps
            loss_minus = loss_fn()
            arr[idx] = orig
            numeric = (loss_plus - loss_minus) / (2 * eps)
            testcase.assertAlmostEqual(
                numeric, grad[idx], delta=atol,
                msg=f"gradcheck failed at {idx}: numeric={numeric}, "
                    f"analytic={grad[idx]}")


def param_pairs(module):
    grads = module.grads
    return [(p, grads[k]) for k, p in module.params.items()]


# ======================================================================
# RNN / LSTM / GRU
# ======================================================================
class TestRNNCells(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_sigmoid_values_and_stability(self):
        self.assertAlmostEqual(sigmoid(np.array([0.0]))[0], 0.5)
        out = sigmoid(np.array([-1000.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(out[0], 0.0, places=12)
        self.assertAlmostEqual(out[1], 1.0, places=12)
        x = self.rng.standard_normal(50)
        np.testing.assert_allclose(sigmoid(x) + sigmoid(-x), 1.0, atol=1e-12)

    def test_rnn_cell_matches_manual_equation(self):
        cell = RNNCell(3, 4, seed=1)
        x = self.rng.standard_normal((2, 3))
        h = self.rng.standard_normal((2, 4))
        expected = np.tanh(x @ cell.params["Wxh"] + h @ cell.params["Whh"]
                           + cell.params["b"])
        np.testing.assert_allclose(cell.forward(x, h), expected, atol=1e-12)

    def test_lstm_cell_shapes_and_forget_bias(self):
        cell = LSTMCell(3, 5, seed=1)
        # Forget-gate bias (second block) initialised to 1, others 0.
        b = cell.params["b"]
        np.testing.assert_allclose(b[5:10], 1.0)
        np.testing.assert_allclose(b[:5], 0.0)
        x = self.rng.standard_normal((2, 3))
        h, c = cell.forward(x, np.zeros((2, 5)), np.zeros((2, 5)))
        self.assertEqual(h.shape, (2, 5))
        self.assertEqual(c.shape, (2, 5))
        self.assertTrue(np.all(np.abs(h) < 1.0))  # o * tanh(c)

    def test_gru_cell_shape_and_bounds(self):
        cell = GRUCell(3, 4, seed=1)
        x = self.rng.standard_normal((3, 3))
        h = np.tanh(self.rng.standard_normal((3, 4)))  # in (-1, 1)
        for _ in range(10):
            h = cell.forward(x, h)
            self.assertEqual(h.shape, (3, 4))
            # Convex combination of n in (-1,1) and previous h.
            self.assertTrue(np.all(np.abs(h) < 1.0))

    def test_seed_determinism(self):
        a, b, c = LSTMCell(3, 4, seed=7), LSTMCell(3, 4, seed=7), \
            LSTMCell(3, 4, seed=8)
        np.testing.assert_array_equal(a.params["Wx"], b.params["Wx"])
        self.assertFalse(np.allclose(a.params["Wx"], c.params["Wx"]))


class TestRNNSequences(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.X = self.rng.standard_normal((2, 6, 3))

    def test_rnn_sequence_shapes(self):
        out, h_t = RNN(3, 4, seed=0).forward(self.X)
        self.assertEqual(out.shape, (2, 6, 4))
        self.assertEqual(h_t.shape, (2, 4))
        np.testing.assert_allclose(out[:, -1], h_t)
        out_last, _ = RNN(3, 4, seed=0, return_sequences=False).forward(self.X)
        self.assertEqual(out_last.shape, (2, 4))

    def test_lstm_sequence_shapes(self):
        out, h_t, c_t = LSTM(3, 4, seed=0).forward(self.X)
        self.assertEqual(out.shape, (2, 6, 4))
        self.assertEqual(h_t.shape, (2, 4))
        self.assertEqual(c_t.shape, (2, 4))

    def test_gru_sequence_shapes_and_initial_state(self):
        model = GRU(3, 4, seed=0)
        h0 = self.rng.standard_normal((2, 4))
        out, h_t = model.forward(self.X, h0=h0)
        self.assertEqual(out.shape, (2, 6, 4))
        # Zero-length sequence returns the initial state untouched.
        out0, h0_out = model.forward(np.zeros((2, 0, 3)), h0=h0)
        self.assertEqual(out0.shape, (2, 0, 4))
        np.testing.assert_allclose(h0_out, h0)

    def test_invalid_input_shape_raises(self):
        with self.assertRaises(ValueError):
            RNN(3, 4).forward(np.zeros((2, 6, 5)))   # wrong feature dim
        with self.assertRaises(ValueError):
            LSTM(3, 4).forward(np.zeros((6, 3)))     # not 3-D

    def _bptt_gradcheck(self, model):
        W = self.rng.standard_normal((2, 6, 4))
        model.zero_grad()
        model.forward(self.X)
        dX = model.backward(W)
        pairs = param_pairs(model) + [(self.X, dX)]
        assert_gradcheck(
            self, lambda: float(np.sum(model.forward(self.X)[0] * W)), pairs)

    def test_rnn_bptt_gradcheck(self):
        self._bptt_gradcheck(RNN(3, 4, seed=2))

    def test_lstm_bptt_gradcheck(self):
        self._bptt_gradcheck(LSTM(3, 4, seed=2))

    def test_gru_bptt_gradcheck(self):
        self._bptt_gradcheck(GRU(3, 4, seed=2))

    def test_clip_grad_norm(self):
        grads = {"a": np.array([3.0, 4.0]), "b": np.array([0.0])}
        self.assertAlmostEqual(global_grad_norm(grads), 5.0)
        pre = clip_grad_norm(grads, max_norm=2.5)
        self.assertAlmostEqual(pre, 5.0)
        self.assertAlmostEqual(global_grad_norm(grads), 2.5)
        # Below the cap: untouched.
        grads2 = {"a": np.array([0.3, 0.4])}
        clip_grad_norm(grads2, max_norm=2.5)
        np.testing.assert_allclose(grads2["a"], [0.3, 0.4])
        with self.assertRaises(ValueError):
            clip_grad_norm(grads2, max_norm=0.0)


class TestSequenceClassifier(unittest.TestCase):
    def test_forward_predict_and_invalid_cell(self):
        clf = SequenceClassifier(3, 8, 4, cell_type="gru", seed=0)
        X = np.random.default_rng(0).standard_normal((5, 7, 3))
        self.assertEqual(clf.forward(X).shape, (5, 4))
        self.assertEqual(clf.predict(X).shape, (5,))
        with self.assertRaises(ValueError):
            SequenceClassifier(3, 8, 4, cell_type="transformer")

    def test_lstm_training_reduces_loss(self):
        """Synthetic task: label = sign of the sum of +/-1 inputs.

        The model must accumulate evidence over 16 steps.  Measured
        (seed 42 data / seed 0 model): loss 0.645 -> 0.006 and
        train accuracy -> 1.000 within 60 full-batch steps, with
        0.973 accuracy on 256 held-out sequences;
        the assertions below keep a wide margin under that.
        """
        rng = np.random.default_rng(42)
        X = rng.choice([-1.0, 1.0], size=(128, 16, 1))
        y = (X.sum(axis=1)[:, 0] > 0).astype(int)
        clf = SequenceClassifier(1, 16, 2, cell_type="lstm", seed=0)
        first_loss, _ = clf.train_step(X, y, lr=0.01)
        for _ in range(59):
            clf.train_step(X, y, lr=0.01)
        final_loss, final_acc = clf.loss_and_backward(X, y)
        self.assertLess(final_loss, 0.25 * first_loss)
        self.assertGreaterEqual(final_acc, 0.95)
        # Held-out sequences from the same distribution.
        X_test = rng.choice([-1.0, 1.0], size=(256, 16, 1))
        y_test = (X_test.sum(axis=1)[:, 0] > 0).astype(int)
        held_out_acc = float(np.mean(clf.predict(X_test) == y_test))
        self.assertGreaterEqual(held_out_acc, 0.85)

    def test_gru_training_reduces_loss(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((64, 8, 2))
        y = (X[:, :, 0].sum(axis=1) > 0).astype(int)
        clf = SequenceClassifier(2, 12, 2, cell_type="gru", seed=0)
        first_loss, _ = clf.train_step(X, y, lr=0.01)
        for _ in range(39):
            clf.train_step(X, y, lr=0.01)
        final_loss, final_acc = clf.loss_and_backward(X, y)
        self.assertLess(final_loss, first_loss)
        self.assertGreater(final_acc, 0.8)


# ======================================================================
# Transformer
# ======================================================================
class TestAttentionPrimitives(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_softmax_rows_and_shift_invariance(self):
        x = self.rng.standard_normal((4, 7))
        p = softmax(x, axis=1)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(p > 0))
        np.testing.assert_allclose(softmax(x + 100.0, axis=1), p, atol=1e-12)

    def test_sdpa_shapes_and_weight_rows(self):
        Q = self.rng.standard_normal((2, 3, 5, 8))
        K = self.rng.standard_normal((2, 3, 6, 8))
        V = self.rng.standard_normal((2, 3, 6, 4))
        out, weights = scaled_dot_product_attention(Q, K, V)
        self.assertEqual(out.shape, (2, 3, 5, 4))
        self.assertEqual(weights.shape, (2, 3, 5, 6))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-12)

    def test_sdpa_mask_zeroes_weights(self):
        Q = self.rng.standard_normal((1, 4, 8))
        K = self.rng.standard_normal((1, 4, 8))
        V = self.rng.standard_normal((1, 4, 8))
        _, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask(4))
        # Strictly-upper-triangular weights are (numerically) zero.
        upper = np.triu(np.ones((4, 4), dtype=bool), k=1)
        self.assertTrue(np.all(weights[0][upper] < 1e-12))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-12)

    def test_sdpa_single_key_returns_that_value(self):
        Q = self.rng.standard_normal((2, 3, 8))
        K = self.rng.standard_normal((2, 1, 8))
        V = self.rng.standard_normal((2, 1, 5))
        out, weights = scaled_dot_product_attention(Q, K, V)
        np.testing.assert_allclose(weights, 1.0, atol=1e-12)
        np.testing.assert_allclose(
            out, np.repeat(V, 3, axis=1), atol=1e-12)

    def test_causal_mask_structure(self):
        mask = causal_mask(4)
        self.assertEqual(mask.shape, (4, 4))
        self.assertTrue(np.all(np.diag(mask) == 0.0))
        self.assertTrue(np.all(np.isneginf(mask[np.triu_indices(4, k=1)])))
        self.assertTrue(np.all(mask[np.tril_indices(4, k=-1)] == 0.0))

    def test_padding_mask_structure_and_effect(self):
        mask = padding_mask([3, 1], max_len=4)
        self.assertEqual(mask.shape, (2, 1, 1, 4))
        self.assertTrue(np.all(mask[0, 0, 0, :3] == 0.0))
        self.assertTrue(np.isneginf(mask[0, 0, 0, 3]))
        self.assertTrue(np.all(np.isneginf(mask[1, 0, 0, 1:])))
        Q = self.rng.standard_normal((2, 2, 4, 8))
        K = self.rng.standard_normal((2, 2, 4, 8))
        V = self.rng.standard_normal((2, 2, 4, 8))
        _, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
        self.assertTrue(np.all(weights[0, :, :, 3] < 1e-12))
        self.assertTrue(np.all(weights[1, :, :, 1:] < 1e-12))

    def test_positional_encoding_values(self):
        pe = positional_encoding(10, 8)
        self.assertEqual(pe.shape, (10, 8))
        # Position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims.
        np.testing.assert_allclose(pe[0], [0, 1, 0, 1, 0, 1, 0, 1], atol=1e-12)
        # Position 1, dim 0: sin(1); dim 2: sin(1 / 10000^(2/8)).
        self.assertAlmostEqual(pe[1, 0], np.sin(1.0), places=12)
        self.assertAlmostEqual(pe[1, 2], np.sin(10000 ** (-2 / 8)), places=12)
        self.assertTrue(np.all(np.abs(pe) <= 1.0))
        # Odd d_model must not crash.
        self.assertEqual(positional_encoding(5, 7).shape, (5, 7))


class TestTransformerBlocks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.x = self.rng.standard_normal((2, 4, 8))

    def test_mha_shapes_and_weights(self):
        mha = MultiHeadAttention(8, 2, seed=0)
        out = mha.forward(self.x)
        self.assertEqual(out.shape, (2, 4, 8))
        self.assertEqual(mha.last_weights.shape, (2, 2, 4, 4))
        np.testing.assert_allclose(
            mha.last_weights.sum(axis=-1), 1.0, atol=1e-12)

    def test_mha_invalid_heads_raises(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(10, 3)

    def test_mha_causal_invariance(self):
        """Changing future tokens must not change past outputs."""
        mha = MultiHeadAttention(8, 2, seed=0)
        mask = causal_mask(4)
        out1 = mha.forward(self.x, mask=mask)
        x_changed = self.x.copy()
        x_changed[:, 2:] += 5.0
        out2 = mha.forward(x_changed, mask=mask)
        np.testing.assert_allclose(out1[:, :2], out2[:, :2], atol=1e-10)
        self.assertFalse(np.allclose(out1[:, 2:], out2[:, 2:]))

    def test_mha_self_attention_gradcheck(self):
        mha = MultiHeadAttention(8, 2, seed=1)
        W = self.rng.standard_normal((2, 4, 8))
        mask = causal_mask(4)
        mha.zero_grad()
        mha.forward(self.x, mask=mask)
        dx, dctx = mha.backward(W)
        self.assertIsNone(dctx)
        assert_gradcheck(
            self,
            lambda: float(np.sum(mha.forward(self.x, mask=mask) * W)),
            param_pairs(mha) + [(self.x, dx)])

    def test_mha_cross_attention_shapes_and_gradcheck(self):
        mha = MultiHeadAttention(8, 2, seed=1)
        context = self.rng.standard_normal((2, 6, 8))  # T_k != T_q
        W = self.rng.standard_normal((2, 4, 8))
        mha.zero_grad()
        out = mha.forward(self.x, context=context)
        self.assertEqual(out.shape, (2, 4, 8))
        self.assertEqual(mha.last_weights.shape, (2, 2, 4, 6))
        dx, dctx = mha.backward(W)
        self.assertEqual(dctx.shape, context.shape)
        assert_gradcheck(
            self,
            lambda: float(np.sum(mha.forward(self.x, context=context) * W)),
            param_pairs(mha) + [(self.x, dx), (context, dctx)])

    def test_layernorm_statistics_and_gradcheck(self):
        ln = LayerNorm(8)
        out = ln.forward(self.x)
        np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-10)
        np.testing.assert_allclose(out.var(axis=-1), 1.0, atol=1e-4)
        W = self.rng.standard_normal(self.x.shape)
        ln.zero_grad()
        ln.forward(self.x)
        dx = ln.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(ln.forward(self.x) * W)),
            param_pairs(ln) + [(self.x, dx)])

    def test_feedforward_shape_and_gradcheck(self):
        for activation in ("relu", "silu"):
            ffn = FeedForward(8, 16, seed=0, activation=activation)
            W = self.rng.standard_normal(self.x.shape)
            ffn.zero_grad()
            out = ffn.forward(self.x)
            self.assertEqual(out.shape, self.x.shape)
            dx = ffn.backward(W)
            assert_gradcheck(
                self, lambda ffn=ffn: float(np.sum(ffn.forward(self.x) * W)),
                param_pairs(ffn) + [(self.x, dx)], samples=4)
        with self.assertRaises(ValueError):
            FeedForward(8, 16, activation="tanh")

    def test_encoder_block_shape_and_gradcheck(self):
        block = EncoderBlock(8, 2, 16, seed=0)
        W = self.rng.standard_normal(self.x.shape)
        block.zero_grad()
        out = block.forward(self.x)
        self.assertEqual(out.shape, self.x.shape)
        dx = block.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(block.forward(self.x) * W)),
            param_pairs(block) + [(self.x, dx)], samples=3)

    def test_decoder_block_shape_causality_and_gradcheck(self):
        block = DecoderBlock(8, 2, 16, seed=0)
        enc = self.rng.standard_normal((2, 5, 8))
        mask = causal_mask(4)
        out1 = block.forward(self.x, enc, self_mask=mask)
        self.assertEqual(out1.shape, self.x.shape)
        x_changed = self.x.copy()
        x_changed[:, 3] += 5.0
        out2 = block.forward(x_changed, enc, self_mask=mask)
        np.testing.assert_allclose(out1[:, :3], out2[:, :3], atol=1e-10)
        W = self.rng.standard_normal(self.x.shape)
        block.zero_grad()
        block.forward(self.x, enc, self_mask=mask)
        dx, d_enc = block.backward(W)
        self.assertEqual(d_enc.shape, enc.shape)
        assert_gradcheck(
            self,
            lambda: float(np.sum(
                block.forward(self.x, enc, self_mask=mask) * W)),
            param_pairs(block) + [(self.x, dx), (enc, d_enc)], samples=3)

    def test_encoder_decoder_stacks(self):
        encoder = TransformerEncoder(8, 2, 16, num_layers=2, seed=0)
        decoder = TransformerDecoder(8, 2, 16, num_layers=2, seed=0)
        enc_out = encoder.forward(self.x)
        self.assertEqual(enc_out.shape, self.x.shape)
        dec_out = decoder.forward(self.x, enc_out, self_mask=causal_mask(4))
        self.assertEqual(dec_out.shape, self.x.shape)
        # Final LayerNorm: rows have ~zero mean.
        np.testing.assert_allclose(enc_out.mean(axis=-1), 0.0, atol=1e-10)

    def test_embedding_lookup_and_scatter_backward(self):
        emb = Embedding(10, 4, seed=0)
        ids = np.array([[1, 2, 1]])
        out = emb.forward(ids)
        self.assertEqual(out.shape, (1, 3, 4))
        np.testing.assert_allclose(out[0, 0], out[0, 2])  # same token
        np.testing.assert_allclose(
            out[0, 0], emb.params["W"][1] * 2.0)  # sqrt(d_model) scale
        emb.zero_grad()
        emb.forward(ids)
        emb.backward(np.ones((1, 3, 4)))
        # Token 1 appears twice: gradient accumulates (2 * sqrt(4)).
        np.testing.assert_allclose(emb.grads["W"][1], 4.0)
        np.testing.assert_allclose(emb.grads["W"][2], 2.0)
        np.testing.assert_allclose(emb.grads["W"][0], 0.0)
        with self.assertRaises(ValueError):
            emb.forward(np.array([[10]]))


class TestTransformerModels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_seq2seq_forward_backward_shapes(self):
        model = TransformerSeq2Seq(11, 13, d_model=8, num_heads=2, d_ff=16,
                                   num_layers=1, seed=0)
        src = self.rng.integers(0, 11, size=(2, 5))
        tgt = self.rng.integers(0, 13, size=(2, 4))
        logits = model.forward(src, tgt)
        self.assertEqual(logits.shape, (2, 4, 13))
        model.zero_grad()
        model.forward(src, tgt)
        model.backward(self.rng.standard_normal(logits.shape))
        for name, p in model.params.items():
            self.assertEqual(model.grads[name].shape, p.shape, name)
        self.assertGreater(model.num_parameters(), 0)

    def test_seq2seq_gradcheck_sampled(self):
        model = TransformerSeq2Seq(11, 13, d_model=8, num_heads=2, d_ff=16,
                                   num_layers=1, seed=0)
        src = self.rng.integers(0, 11, size=(2, 4))
        tgt = self.rng.integers(0, 13, size=(2, 3))
        W = self.rng.standard_normal((2, 3, 13))
        model.zero_grad()
        model.forward(src, tgt)
        model.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(model.forward(src, tgt) * W)),
            param_pairs(model), samples=2)

    def test_seq2seq_causal_invariance(self):
        model = TransformerSeq2Seq(11, 13, d_model=8, num_heads=2, d_ff=16,
                                   num_layers=1, seed=0)
        src = self.rng.integers(0, 11, size=(2, 5))
        tgt = self.rng.integers(0, 13, size=(2, 4))
        logits1 = model.forward(src, tgt)
        tgt_changed = tgt.copy()
        tgt_changed[:, -1] = (tgt_changed[:, -1] + 1) % 13
        logits2 = model.forward(src, tgt_changed)
        # Earlier positions cannot see the changed future token.
        np.testing.assert_allclose(logits1[:, :-1], logits2[:, :-1],
                                   atol=1e-10)

    def test_transformer_classifier_training_reduces_loss(self):
        """Synthetic task: label = (first token > last token).

        Requires positional information + attention to both ends.
        Measured (seed 42 data / seed 0 model, 64 sequences of length
        8, vocab 8): loss 0.794 -> 0.0003 and train accuracy
        0.438 -> 1.000 within 50 full-batch steps; assertions keep a
        wide margin.  This is a training-set fit on a tiny synthetic
        rule task, not a generalisation claim.
        """
        rng = np.random.default_rng(42)
        ids = rng.integers(0, 8, size=(64, 8))
        y = (ids[:, 0] > ids[:, -1]).astype(int)
        clf = TransformerClassifier(8, 2, d_model=32, num_heads=4, d_ff=64,
                                    num_layers=2, seed=0)
        first_loss, _ = clf.train_step(ids, y, lr=0.01)
        for _ in range(49):
            clf.train_step(ids, y, lr=0.01)
        final_loss, final_acc = clf.loss_and_backward(ids, y)
        self.assertLess(final_loss, 0.3 * first_loss)
        self.assertGreaterEqual(final_acc, 0.9)


# ======================================================================
# CNN
# ======================================================================
class TestConvPrimitives(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_conv_output_shape_formula(self):
        self.assertEqual(conv_output_shape(8, 8, 3, padding=1), (8, 8))
        self.assertEqual(conv_output_shape(8, 8, 3), (6, 6))
        self.assertEqual(conv_output_shape(8, 8, 3, stride=2, padding=1),
                         (4, 4))
        self.assertEqual(conv_output_shape(10, 7, (3, 5), stride=(2, 1),
                                           padding=(1, 2)), (5, 7))
        self.assertEqual(conv_output_shape(9, 9, 3, dilation=2), (5, 5))

    def test_im2col_known_values(self):
        X = np.arange(9.0).reshape(1, 1, 3, 3)
        cols = im2col(X, kernel=2)
        self.assertEqual(cols.shape, (1, 4, 4))
        # First patch is [[0,1],[3,4]] flattened channel-major.
        np.testing.assert_array_equal(cols[0, :, 0], [0, 1, 3, 4])
        np.testing.assert_array_equal(cols[0, :, 3], [4, 5, 7, 8])

    def test_im2col_col2im_adjoint(self):
        """<im2col(X), Y> == <X, col2im(Y)>: col2im is the adjoint."""
        X = self.rng.standard_normal((2, 3, 6, 5))
        cols = im2col(X, kernel=3, stride=2, padding=1)
        Y = self.rng.standard_normal(cols.shape)
        lhs = float(np.sum(cols * Y))
        rhs = float(np.sum(X * col2im(Y, X.shape, kernel=3, stride=2,
                                      padding=1)))
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_conv2d_identity_kernel(self):
        conv = Conv2D(1, 1, kernel_size=3, padding=1, bias=False, seed=0)
        conv.params["W"][...] = 0.0
        conv.params["W"][0, 0, 1, 1] = 1.0  # delta kernel = identity
        X = self.rng.standard_normal((2, 1, 5, 5))
        np.testing.assert_allclose(conv.forward(X), X, atol=1e-12)

    def test_conv2d_known_sum_kernel(self):
        conv = Conv2D(1, 1, kernel_size=2, bias=True, seed=0)
        conv.params["W"][...] = 1.0
        conv.params["b"][...] = 0.5
        X = np.arange(9.0).reshape(1, 1, 3, 3)
        out = conv.forward(X)
        # Patch sums: 0+1+3+4=8, 1+2+4+5=12, 3+4+6+7=20, 4+5+7+8=24.
        np.testing.assert_allclose(
            out[0, 0], [[8.5, 12.5], [20.5, 24.5]], atol=1e-12)

    def test_conv2d_gradcheck_stride_padding(self):
        conv = Conv2D(2, 3, kernel_size=3, stride=2, padding=1, seed=0)
        X = self.rng.standard_normal((2, 2, 6, 6))
        out = conv.forward(X)
        self.assertEqual(out.shape, (2, 3, 3, 3))
        W = self.rng.standard_normal(out.shape)
        conv.zero_grad()
        conv.forward(X)
        dX = conv.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(conv.forward(X) * W)),
            param_pairs(conv) + [(X, dX)])

    def test_conv2d_dilation_shape(self):
        conv = Conv2D(2, 4, kernel_size=3, dilation=2, padding=2, seed=0)
        X = self.rng.standard_normal((1, 2, 9, 9))
        self.assertEqual(conv.forward(X).shape, (1, 4, 9, 9))
        with self.assertRaises(ValueError):
            Conv2D(3, 4).forward(np.zeros((1, 2, 8, 8)))


class TestCNNLayers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)
        self.X = self.rng.standard_normal((2, 3, 4, 4))

    def test_relu_forward_backward(self):
        relu = ReLU()
        X = np.array([[-1.0, 2.0], [0.0, -3.0]])
        np.testing.assert_array_equal(relu.forward(X),
                                      [[0.0, 2.0], [0.0, 0.0]])
        np.testing.assert_array_equal(relu.backward(np.ones_like(X)),
                                      [[0.0, 1.0], [0.0, 0.0]])

    def test_maxpool_known_values_and_backward(self):
        pool = MaxPool2D(2)
        X = np.arange(16.0).reshape(1, 1, 4, 4)
        out = pool.forward(X)
        np.testing.assert_array_equal(out[0, 0], [[5, 7], [13, 15]])
        dX = pool.backward(np.ones_like(out))
        expected = np.zeros((4, 4))
        expected[1, 1] = expected[1, 3] = expected[3, 1] = expected[3, 3] = 1
        np.testing.assert_array_equal(dX[0, 0], expected)
        # Gradient mass is conserved (each output routes to one input).
        self.assertAlmostEqual(dX.sum(), out.size)

    def test_avgpool_known_values_and_backward(self):
        pool = AvgPool2D(2)
        X = np.arange(16.0).reshape(1, 1, 4, 4)
        out = pool.forward(X)
        np.testing.assert_allclose(out[0, 0],
                                   [[2.5, 4.5], [10.5, 12.5]])
        dX = pool.backward(np.ones_like(out))
        np.testing.assert_allclose(dX, 0.25)

    def test_global_avg_pool(self):
        pool = GlobalAvgPool2D()
        out = pool.forward(self.X)
        self.assertEqual(out.shape, (2, 3))
        np.testing.assert_allclose(out, self.X.mean(axis=(2, 3)))
        dX = pool.backward(np.ones_like(out))
        self.assertEqual(dX.shape, self.X.shape)
        np.testing.assert_allclose(dX.sum(axis=(2, 3)), 1.0)

    def test_batchnorm_train_statistics_and_gradcheck(self):
        bn = BatchNorm2D(3)
        bn.train()
        out = bn.forward(self.X)
        # Per-channel mean = beta (0), variance ~= gamma^2 (1).
        np.testing.assert_allclose(out.mean(axis=(0, 2, 3)), 0.0, atol=1e-10)
        np.testing.assert_allclose(out.var(axis=(0, 2, 3)), 1.0, atol=1e-4)
        W = self.rng.standard_normal(self.X.shape)
        bn.zero_grad()
        bn.forward(self.X)
        dX = bn.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(bn.forward(self.X) * W)),
            param_pairs(bn) + [(self.X, dX)], samples=4)

    def test_batchnorm_eval_uses_running_stats(self):
        bn = BatchNorm2D(3)
        bn.train()
        for _ in range(20):
            bn.forward(self.X + 5.0)  # running mean -> ~5
        bn.eval()
        out_eval = bn.forward(self.X + 5.0)
        # Same input in eval mode is deterministic (no batch dependence):
        single = bn.forward((self.X + 5.0)[:1])
        np.testing.assert_allclose(out_eval[:1], single, atol=1e-12)

    def test_dropout_eval_identity_and_train_mask(self):
        drop = Dropout(p=0.5, seed=0)
        drop.eval()
        np.testing.assert_array_equal(drop.forward(self.X), self.X)
        drop.train()
        out = drop.forward(np.ones((200, 200)))
        values = set(np.unique(out).tolist())
        self.assertEqual(values, {0.0, 2.0})  # inverted scaling 1/(1-p)
        self.assertAlmostEqual(out.mean(), 1.0, delta=0.05)
        with self.assertRaises(ValueError):
            Dropout(p=1.0)

    def test_flatten_and_linear(self):
        flat = Flatten()
        out = flat.forward(self.X)
        self.assertEqual(out.shape, (2, 48))
        np.testing.assert_array_equal(flat.backward(out), self.X)
        linear = CNNLinear(48, 5, seed=0)
        logits = linear.forward(out)
        self.assertEqual(logits.shape, (2, 5))
        W = self.rng.standard_normal(logits.shape)
        linear.zero_grad()
        linear.forward(out)
        d_in = linear.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(linear.forward(out) * W)),
            param_pairs(linear) + [(out, d_in)], samples=4)


class TestCNNNetworks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_sequential_and_conv_block(self):
        block = conv_block(3, 8, pool=True, seed=0)
        X = self.rng.standard_normal((2, 3, 8, 8))
        out = block.forward(X)
        self.assertEqual(out.shape, (2, 8, 4, 4))  # pool halves spatial
        self.assertTrue(np.all(out >= 0))           # ends conv->BN->ReLU->pool
        dX = block.backward(self.rng.standard_normal(out.shape))
        self.assertEqual(dX.shape, X.shape)
        plain = conv_block(3, 8, pool=False, batchnorm=False, seed=0)
        self.assertEqual(plain.forward(X).shape, (2, 8, 8, 8))

    def test_residual_block_identity_gradcheck(self):
        block = ResidualBlock(4, 4, seed=0)
        X = self.rng.standard_normal((2, 4, 5, 5))
        out = block.forward(X)
        self.assertEqual(out.shape, X.shape)
        self.assertTrue(np.all(out >= 0))  # final ReLU
        W = self.rng.standard_normal(out.shape)
        block.zero_grad()
        block.forward(X)
        dX = block.backward(W)
        assert_gradcheck(
            self, lambda: float(np.sum(block.forward(X) * W)),
            param_pairs(block) + [(X, dX)], samples=3)

    def test_residual_block_projection_stride(self):
        block = ResidualBlock(4, 8, stride=2, seed=0)
        X = self.rng.standard_normal((2, 4, 8, 8))
        out = block.forward(X)
        self.assertEqual(out.shape, (2, 8, 4, 4))
        dX = block.backward(self.rng.standard_normal(out.shape))
        self.assertEqual(dX.shape, X.shape)

    def test_small_resnet_forward_backward(self):
        net = SmallResNet(in_channels=3, num_classes=10, width=8, seed=0)
        X = self.rng.standard_normal((2, 3, 16, 16))
        logits = net.forward(X)
        self.assertEqual(logits.shape, (2, 10))
        net.zero_grad()
        net.forward(X)
        dX = net.backward(self.rng.standard_normal(logits.shape))
        self.assertEqual(dX.shape, X.shape)
        for name, p in net.params.items():
            self.assertEqual(net.grads[name].shape, p.shape, name)
        net.eval()
        self.assertEqual(net.predict(X).shape, (2,))

    def test_small_resnet_tiny_input(self):
        net = SmallResNet(in_channels=1, num_classes=2, width=4, seed=0)
        X = self.rng.standard_normal((3, 1, 8, 8))
        self.assertEqual(net.forward(X).shape, (3, 2))

    def test_small_resnet_training_reduces_loss(self):
        """Synthetic task: bright blob on the left (0) vs right (1)."""
        rng = np.random.default_rng(11)
        X = 0.1 * rng.standard_normal((32, 1, 8, 8))
        y = rng.integers(0, 2, size=32)
        for i, label in enumerate(y):
            cols = slice(0, 4) if label == 0 else slice(4, 8)
            X[i, 0, :, cols] += 1.0
        net = SmallResNet(in_channels=1, num_classes=2, width=4, seed=0)
        net.train()
        first_loss, _ = net.train_step(X, y, lr=0.01)
        for _ in range(39):
            net.train_step(X, y, lr=0.01)
        final_loss, final_acc = net.loss_and_backward(X, y)
        self.assertLess(final_loss, first_loss)
        self.assertGreaterEqual(final_acc, 0.9)


class TestModuleBookkeeping(unittest.TestCase):
    def test_params_grads_keys_match_everywhere(self):
        modules = [
            RNN(3, 4), LSTM(3, 4), GRU(3, 4),
            MultiHeadAttention(8, 2), EncoderBlock(8, 2, 16),
            DecoderBlock(8, 2, 16), Conv2D(2, 3), ResidualBlock(4, 8, 2),
            SmallResNet(1, 2, width=4),
            TransformerSeq2Seq(5, 6, d_model=8, num_heads=2, d_ff=16,
                               num_layers=1),
        ]
        for module in modules:
            self.assertEqual(set(module.params), set(module.grads),
                             type(module).__name__)
            module.zero_grad()
            for g in module.grads.values():
                self.assertTrue(np.all(g == 0.0))

    def test_package_exports(self):
        for name in ("RNN", "LSTM", "GRU"):
            self.assertTrue(hasattr(rnn, name))
        for name in ("MultiHeadAttention", "TransformerSeq2Seq",
                     "causal_mask", "positional_encoding"):
            self.assertTrue(hasattr(transformer, name))
        for name in ("Conv2D", "conv_block", "SmallResNet"):
            self.assertTrue(hasattr(cnn, name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
