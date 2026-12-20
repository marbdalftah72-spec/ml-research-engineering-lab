"""Tests for mlfw.layers / optim / schedulers / losses (part 2).

Run with either:
    python -m pytest tests/test_layers_optim.py
    python -m unittest tests.test_layers_optim     (from the project root)
    python tests/test_layers_optim.py

Gradient checks use central finite differences on the scalar
``sum(layer(x) * dy)`` for a fixed random ``dy`` -- this validates the input
gradient and every parameter gradient against the forward pass itself.
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlfw.layers import (  # noqa: E402
    AvgPool2D, BatchNorm, Conv2D, Dropout, ELU, Embedding, Flatten, GELU,
    LayerNorm, LeakyReLU, Linear, MaxPool2D, Parameter, ReLU, Sequential,
    Sigmoid, Softmax, Swish, Tanh,
)
from mlfw.losses import (  # noqa: E402
    BCELoss, BCEWithLogitsLoss, CrossEntropyLoss, HingeLoss, HuberLoss,
    MAELoss, MSELoss, cross_entropy_loss, mse_loss,
)
from mlfw.optim import (  # noqa: E402
    AdaGrad, Adam, AdamW, RMSProp, SGD, clip_grad_norm_, clip_grad_value_,
)
from mlfw.schedulers import (  # noqa: E402
    CosineAnnealingLR, CosineAnnealingWarmRestarts, ExponentialLR,
    LambdaLR, LinearWarmupLR, MultiStepLR, ReduceLROnPlateau, StepLR,
    WarmupCosineLR,
)

RNG = np.random.default_rng(1234)


def numeric_grad(scalar_fn, array, eps=1e-6):
    """Central-difference gradient of scalar_fn() w.r.t. ``array`` in place."""
    grad = np.zeros_like(array, dtype=np.float64)
    it = np.nditer(array, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = array[idx]
        array[idx] = old + eps
        f_plus = scalar_fn()
        array[idx] = old - eps
        f_minus = scalar_fn()
        array[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * eps)
        it.iternext()
    return grad


class GradientCheckMixin:
    def assert_layer_gradients(self, layer, x, tol=1e-5):
        x = np.array(x, dtype=np.float64)
        dy = RNG.normal(size=layer.forward(x).shape)
        layer.zero_grad()
        layer.forward(x)
        dx = layer.backward(dy)
        analytic_params = [p.grad.copy() for p in layer.parameters()]
        scalar = lambda: float(np.sum(layer.forward(x) * dy))  # noqa: E731
        if dx is not None:
            np.testing.assert_allclose(dx, numeric_grad(scalar, x),
                                       rtol=tol, atol=tol)
        for param, analytic in zip(layer.parameters(), analytic_params):
            np.testing.assert_allclose(
                analytic, numeric_grad(scalar, param.data), rtol=tol, atol=tol)

    def assert_loss_gradient(self, loss, pred, target, tol=1e-5):
        pred = np.array(pred, dtype=np.float64)
        loss.forward(pred, target)
        analytic = loss.backward()
        numeric = numeric_grad(lambda: float(loss.forward(pred, target)), pred)
        np.testing.assert_allclose(analytic, numeric, rtol=tol, atol=tol)


# --------------------------------------------------------------------------- #
# Layers: shapes, known values, gradients
# --------------------------------------------------------------------------- #
class TestLayers(GradientCheckMixin, unittest.TestCase):
    def test_linear_shape_and_value(self):
        layer = Linear(3, 2, seed=0)
        layer.weight.data[:] = [[1, 0], [0, 1], [1, 1]]
        layer.bias.data[:] = [0.5, -0.5]
        y = layer(np.array([[1.0, 2, 3]]))
        np.testing.assert_allclose(y, [[4.5, 4.5]])
        self.assertEqual(layer(np.zeros((2, 4, 3))).shape, (2, 4, 2))

    def test_linear_gradient(self):
        self.assert_layer_gradients(Linear(3, 4, seed=1), RNG.normal(size=(2, 3)))

    def test_linear_no_bias_and_bad_shape(self):
        layer = Linear(3, 2, bias=False)
        self.assertEqual(len(layer.parameters()), 1)
        with self.assertRaises(ValueError):
            layer(np.zeros((2, 5)))

    def test_conv_output_shape_stride_padding(self):
        conv = Conv2D(3, 8, kernel_size=3, stride=2, padding=1, seed=0)
        self.assertEqual(conv(np.zeros((2, 3, 7, 9))).shape, (2, 8, 4, 5))
        conv = Conv2D(1, 4, kernel_size=(2, 3), stride=(1, 2), padding=(0, 1))
        self.assertEqual(conv(np.zeros((1, 1, 5, 6))).shape, (1, 4, 4, 3))

    def test_conv_known_value(self):
        # Single channel, identity-ish kernel picks the centre pixel.
        conv = Conv2D(1, 1, 3, padding=1, bias=False, seed=0)
        conv.weight.data[:] = 0
        conv.weight.data[0, 0, 1, 1] = 1.0
        x = RNG.normal(size=(1, 1, 4, 4))
        np.testing.assert_allclose(conv(x), x)
        # All-ones 2x2 kernel sums each window.
        conv2 = Conv2D(1, 1, 2, bias=False, seed=0)
        conv2.weight.data[:] = 1.0
        out = conv2(np.arange(9.0).reshape(1, 1, 3, 3))
        np.testing.assert_allclose(out[0, 0], [[8, 12], [20, 24]])

    def test_conv_gradient(self):
        self.assert_layer_gradients(
            Conv2D(2, 3, 3, stride=2, padding=1, seed=1),
            RNG.normal(size=(2, 2, 5, 4)))

    def test_conv_gradient_rectangular_kernel(self):
        self.assert_layer_gradients(
            Conv2D(2, 2, (2, 3), stride=(1, 2), padding=(0, 1), seed=1),
            RNG.normal(size=(1, 2, 4, 5)))

    def test_maxpool_value_and_gradient(self):
        pool = MaxPool2D(2)
        x = np.arange(16.0).reshape(1, 1, 4, 4)
        np.testing.assert_allclose(pool(x)[0, 0], [[5, 7], [13, 15]])
        self.assert_layer_gradients(MaxPool2D(3, stride=1, padding=1),
                                    RNG.normal(size=(1, 2, 3, 3)))

    def test_avgpool_value_and_gradient(self):
        pool = AvgPool2D(2)
        x = np.arange(16.0).reshape(1, 1, 4, 4)
        np.testing.assert_allclose(pool(x)[0, 0], [[2.5, 4.5], [10.5, 12.5]])
        self.assert_layer_gradients(AvgPool2D(2), RNG.normal(size=(2, 2, 4, 4)))

    def test_avgpool_count_include_pad_false_gradient(self):
        self.assert_layer_gradients(
            AvgPool2D(3, stride=1, padding=1, count_include_pad=False),
            RNG.normal(size=(1, 1, 3, 3)))

    def test_flatten_roundtrip(self):
        flat = Flatten()
        x = RNG.normal(size=(2, 3, 4))
        self.assertEqual(flat(x).shape, (2, 12))
        dy = RNG.normal(size=(2, 12))
        np.testing.assert_allclose(flat.backward(dy), dy.reshape(2, 3, 4))

    def test_dropout_eval_identity_and_train_mask(self):
        drop = Dropout(0.5, seed=3)
        x = np.ones((200, 200))
        drop.eval()
        np.testing.assert_allclose(drop(x), x)
        np.testing.assert_allclose(drop.backward(x), x)
        drop.train()
        y = drop(x)
        # Inverted dropout: survivors are exactly 2, mean stays ~1.
        self.assertTrue(set(np.unique(y)) <= {0.0, 2.0})
        self.assertAlmostEqual(y.mean(), 1.0, delta=0.02)
        np.testing.assert_allclose(drop.backward(np.ones_like(x)), y)

    def test_dropout_rejects_bad_p(self):
        with self.assertRaises(ValueError):
            Dropout(1.0)

    def test_batchnorm_normalises_and_gradient(self):
        bn = BatchNorm(4)
        x = RNG.normal(loc=5.0, scale=3.0, size=(64, 4))
        y = bn(x)
        np.testing.assert_allclose(y.mean(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(y.var(axis=0), 1, atol=1e-4)
        self.assert_layer_gradients(BatchNorm(4), RNG.normal(size=(5, 4)))

    def test_batchnorm_4d_gradient(self):
        self.assert_layer_gradients(BatchNorm(3), RNG.normal(size=(2, 3, 2, 2)))

    def test_batchnorm_running_stats_and_eval(self):
        bn = BatchNorm(2, momentum=0.1)
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        bn(x)
        np.testing.assert_allclose(bn.running_mean, 0.1 * x.mean(axis=0))
        # running var tracks the unbiased estimate
        np.testing.assert_allclose(bn.running_var,
                                   0.9 * 1.0 + 0.1 * x.var(axis=0, ddof=1))
        bn.eval()
        y1, y2 = bn(x), bn(x)          # eval is deterministic, no updates
        np.testing.assert_allclose(y1, y2)
        self.assert_layer_gradients(bn, RNG.normal(size=(3, 2)))

    def test_layernorm_normalises_and_gradient(self):
        ln = LayerNorm(4)
        y = ln(RNG.normal(loc=2.0, scale=5.0, size=(8, 4)))
        np.testing.assert_allclose(y.mean(axis=-1), 0, atol=1e-10)
        np.testing.assert_allclose(y.var(axis=-1), 1, atol=1e-4)
        self.assert_layer_gradients(LayerNorm(4), RNG.normal(size=(3, 4)))
        self.assert_layer_gradients(LayerNorm((2, 3)), RNG.normal(size=(2, 2, 3)))

    def test_embedding_lookup_padding_and_gradient(self):
        emb = Embedding(6, 3, padding_idx=0, seed=2)
        idx = np.array([[1, 2, 2], [0, 3, 1]])
        out = emb(idx)
        self.assertEqual(out.shape, (2, 3, 3))
        np.testing.assert_allclose(out[1, 0], 0)       # padding row is zero
        np.testing.assert_allclose(out[0, 1], out[0, 2])  # repeated index
        dy = RNG.normal(size=out.shape)
        emb.zero_grad()
        emb(idx)
        self.assertIsNone(emb.backward(dy))
        numeric = numeric_grad(lambda: float(np.sum(emb(idx) * dy)),
                               emb.weight.data)
        np.testing.assert_allclose(emb.weight.grad, numeric, atol=1e-5)
        np.testing.assert_allclose(emb.weight.grad[0], 0)  # no padding grad
        with self.assertRaises(IndexError):
            emb(np.array([6]))

    def test_sequential_parameters_and_mode_toggle(self):
        model = Sequential(Linear(2, 8, seed=0), ReLU(), Dropout(0.2),
                           Linear(8, 1, seed=0))
        self.assertEqual(len(model.parameters()), 4)
        self.assertEqual(model(np.zeros((3, 2))).shape, (3, 1))
        model.eval()
        self.assertTrue(all(not layer.training for layer in model.layers))
        model.train()
        self.assertTrue(all(layer.training for layer in model.layers))
        model.zero_grad()
        model(np.ones((2, 2)))
        dx = model.backward(np.ones((2, 1)))
        self.assertEqual(dx.shape, (2, 2))
        self.assertTrue(any(np.any(p.grad != 0) for p in model.parameters()))

    def test_backward_before_forward_raises(self):
        with self.assertRaises(RuntimeError):
            Linear(2, 2).backward(np.ones((1, 2)))

    def test_parameter_zero_grad(self):
        p = Parameter([1.0, 2.0], name="w")
        p.grad[:] = 3.0
        p.zero_grad()
        np.testing.assert_allclose(p.grad, 0)
        self.assertEqual(p.shape, (2,))


class TestActivations(GradientCheckMixin, unittest.TestCase):
    def test_activation_gradients(self):
        for act in [ReLU(), LeakyReLU(0.1), ELU(), ELU(0.5), Sigmoid(),
                    Tanh(), GELU(), Swish(), Swish(beta=1.5), Softmax(),
                    Softmax(dim=0)]:
            with self.subTest(act=type(act).__name__):
                self.assert_layer_gradients(act, RNG.normal(size=(3, 4)))

    def test_activation_known_values(self):
        x = np.array([-1.0, 0.0, 2.0])
        np.testing.assert_allclose(ReLU()(x), [0, 0, 2])
        np.testing.assert_allclose(LeakyReLU(0.1)(x), [-0.1, 0, 2])
        np.testing.assert_allclose(Sigmoid()(np.array([0.0])), [0.5])
        np.testing.assert_allclose(Tanh()(np.array([0.0])), [0.0])
        np.testing.assert_allclose(GELU()(np.array([0.0])), [0.0], atol=1e-12)
        np.testing.assert_allclose(ELU()(x), [math.expm1(-1), 0, 2])

    def test_softmax_rows_sum_to_one_and_stable(self):
        y = Softmax()(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertAlmostEqual(float(y.sum()), 1.0, places=12)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(int(np.argmax(y)), 1)

    def test_sigmoid_extremes_are_finite(self):
        y = Sigmoid()(np.array([-1000.0, 1000.0]))
        np.testing.assert_allclose(y, [0.0, 1.0])


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
class TestLosses(GradientCheckMixin, unittest.TestCase):
    def test_mse_value_and_gradient(self):
        pred, target = np.array([[1.0, 2.0]]), np.array([[0.0, 0.0]])
        self.assertAlmostEqual(MSELoss()(pred, target), 2.5)
        self.assertAlmostEqual(mse_loss(pred, target, "sum"), 5.0)
        np.testing.assert_allclose(MSELoss("none")(pred, target), [[1, 4]])
        self.assert_loss_gradient(MSELoss(), RNG.normal(size=(3, 2)),
                                  RNG.normal(size=(3, 2)))

    def test_mae_and_huber_gradients(self):
        self.assert_loss_gradient(MAELoss(), RNG.normal(size=(3, 2)),
                                  RNG.normal(size=(3, 2)))
        self.assert_loss_gradient(HuberLoss(0.7), RNG.normal(size=(3, 2)),
                                  RNG.normal(size=(3, 2)))
        # Huber: quadratic inside delta, linear outside.
        loss = HuberLoss(delta=1.0, reduction="none")
        np.testing.assert_allclose(
            loss(np.array([0.5, 2.0]), np.zeros(2)), [0.125, 1.5])

    def test_bce_value_and_gradient(self):
        p = np.array([[0.5, 0.5]])
        self.assertAlmostEqual(BCELoss()(p, np.array([[1.0, 0.0]])),
                               math.log(2))
        self.assert_loss_gradient(BCELoss(), RNG.uniform(0.1, 0.9, (3, 2)),
                                  RNG.uniform(0, 1, (3, 2)))

    def test_bce_with_logits_matches_bce_and_is_stable(self):
        logits = RNG.normal(size=(4, 3))
        target = RNG.uniform(0, 1, (4, 3))
        probs = 1 / (1 + np.exp(-logits))
        self.assertAlmostEqual(BCEWithLogitsLoss()(logits, target),
                               BCELoss()(probs, target), places=10)
        self.assert_loss_gradient(BCEWithLogitsLoss(), logits, target)
        big = BCEWithLogitsLoss()(np.array([[1000.0, -1000.0]]),
                                  np.array([[1.0, 0.0]]))
        self.assertAlmostEqual(big, 0.0, places=10)

    def test_bce_pos_weight_gradient(self):
        self.assert_loss_gradient(
            BCEWithLogitsLoss(pos_weight=2.5), RNG.normal(size=(3, 2)),
            RNG.uniform(0, 1, (3, 2)))

    def test_cross_entropy_uniform_and_gradient(self):
        logits = np.zeros((5, 4))
        self.assertAlmostEqual(
            CrossEntropyLoss()(logits, np.array([0, 1, 2, 3, 0])),
            math.log(4))
        self.assert_loss_gradient(CrossEntropyLoss(), RNG.normal(size=(4, 5)),
                                  np.array([0, 2, 4, 1]))
        self.assert_loss_gradient(
            CrossEntropyLoss(label_smoothing=0.1), RNG.normal(size=(4, 5)),
            np.array([0, 2, 4, 1]))

    def test_cross_entropy_distribution_targets_and_stability(self):
        logits = RNG.normal(size=(3, 4))
        one_hot = np.eye(4)[[1, 0, 3]]
        self.assertAlmostEqual(CrossEntropyLoss()(logits, one_hot),
                               CrossEntropyLoss()(logits, np.array([1, 0, 3])))
        self.assert_loss_gradient(CrossEntropyLoss(), logits, one_hot)
        value = cross_entropy_loss(np.array([[1000.0, 0.0]]), np.array([0]))
        self.assertAlmostEqual(value, 0.0, places=10)

    def test_cross_entropy_reductions(self):
        logits, target = RNG.normal(size=(4, 3)), np.array([0, 1, 2, 1])
        per_sample = CrossEntropyLoss("none")(logits, target)
        self.assertEqual(per_sample.shape, (4,))
        self.assertAlmostEqual(CrossEntropyLoss("sum")(logits, target),
                               float(per_sample.sum()))
        self.assertAlmostEqual(CrossEntropyLoss()(logits, target),
                               float(per_sample.mean()))

    def test_hinge_value_and_gradient(self):
        pred = np.array([2.0, 0.5, -1.0])
        target = np.array([1.0, 1.0, 1.0])
        np.testing.assert_allclose(
            HingeLoss(reduction="none")(pred, target), [0.0, 0.5, 2.0])
        self.assert_loss_gradient(
            HingeLoss(), RNG.normal(size=(3, 2)),
            np.sign(RNG.normal(size=(3, 2))))
        with self.assertRaises(ValueError):
            HingeLoss()(pred, np.array([1.0, 0.0, 1.0]))


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #
def make_param(values, grad):
    p = Parameter(values)
    p.grad[:] = grad
    return p


class TestOptimizers(unittest.TestCase):
    def test_sgd_plain_step(self):
        p = make_param([1.0, 2.0], [0.5, -1.0])
        SGD([p], lr=0.1).step()
        np.testing.assert_allclose(p.data, [0.95, 2.1])

    def test_sgd_momentum_accumulates(self):
        p = make_param([0.0], [1.0])
        opt = SGD([p], lr=0.1, momentum=0.9)
        opt.step()                       # v=1,    x=-0.1
        p.grad[:] = 1.0
        opt.step()                       # v=1.9,  x=-0.29
        np.testing.assert_allclose(p.data, [-0.29])

    def test_sgd_nesterov_step(self):
        p = make_param([0.0], [1.0])
        opt = SGD([p], lr=0.1, momentum=0.9, nesterov=True)
        opt.step()                       # update = 1 + 0.9*1 = 1.9
        np.testing.assert_allclose(p.data, [-0.19])

    def test_sgd_weight_decay_is_l2(self):
        p = make_param([2.0], [0.0])
        SGD([p], lr=0.1, weight_decay=0.5).step()   # grad becomes 1.0
        np.testing.assert_allclose(p.data, [1.9])

    def test_adam_first_step_is_lr_times_sign(self):
        # With bias correction, step 1 moves each coordinate by ~lr * sign(g).
        p = make_param([1.0, 1.0], [0.3, -2.0])
        Adam([p], lr=0.01).step()
        np.testing.assert_allclose(p.data, [0.99, 1.01], atol=1e-6)

    def test_adam_minimises_quadratic(self):
        p = make_param([5.0, -3.0], [0, 0])
        opt = Adam([p], lr=0.1)
        for _ in range(300):
            p.grad[:] = 2 * p.data       # d/dx sum(x^2)
            opt.step()
        np.testing.assert_allclose(p.data, [0, 0], atol=0.05)

    def test_adamw_decoupled_decay_with_zero_grad(self):
        p = make_param([2.0], [0.0])
        AdamW([p], lr=0.1, weight_decay=0.1).step()
        np.testing.assert_allclose(p.data, [2.0 * (1 - 0.01)])
        # Plain Adam with zero data-gradient but L2 decay moves differently:
        q = make_param([2.0], [0.0])
        Adam([q], lr=0.1, weight_decay=0.1).step()
        self.assertNotAlmostEqual(float(q.data[0]), float(p.data[0]), places=3)

    def test_rmsprop_first_step(self):
        p = make_param([1.0, 1.0], [0.5, -0.25])
        RMSProp([p], lr=0.01, alpha=0.99).step()
        # avg_sq = 0.01 g^2 -> update = lr * g / (0.1|g|) = 10*lr*sign(g)
        np.testing.assert_allclose(p.data, [0.9, 1.1], atol=1e-6)

    def test_adagrad_first_step_and_shrinking_updates(self):
        p = make_param([1.0], [2.0])
        opt = AdaGrad([p], lr=0.1)
        opt.step()
        np.testing.assert_allclose(p.data, [0.9], atol=1e-6)
        before = float(p.data[0])
        p.grad[:] = 2.0
        opt.step()                       # accumulator grew -> smaller step
        self.assertLess(before - float(p.data[0]), 0.1)

    def test_param_groups_have_independent_lr(self):
        a, b = make_param([0.0], [1.0]), make_param([0.0], [1.0])
        opt = SGD([{"params": [a], "lr": 0.1}, {"params": [b], "lr": 0.01}])
        opt.step()
        np.testing.assert_allclose([a.data[0], b.data[0]], [-0.1, -0.01])
        with self.assertRaises(ValueError):
            SGD([{"params": [a], "bogus": 1}])
        with self.assertRaises(ValueError):
            SGD([a, a])                  # duplicate parameter

    def test_zero_grad_and_requires_grad(self):
        p, q = make_param([1.0], [1.0]), make_param([1.0], [1.0])
        q.requires_grad = False
        opt = SGD([p, q], lr=0.5)
        opt.step()
        np.testing.assert_allclose([p.data[0], q.data[0]], [0.5, 1.0])
        opt.zero_grad()
        np.testing.assert_allclose(p.grad, 0)

    def test_respect_no_decay(self):
        bias = make_param([2.0], [0.0])
        bias.no_decay = True
        SGD([bias], lr=0.1, weight_decay=0.5, respect_no_decay=True).step()
        np.testing.assert_allclose(bias.data, [2.0])

    def test_clip_grad_norm_scales_to_max(self):
        a, b = make_param([0.0], [3.0]), make_param([0.0], [4.0])
        total = clip_grad_norm_([a, b], max_norm=1.0)
        self.assertAlmostEqual(total, 5.0)
        self.assertAlmostEqual(
            math.hypot(float(a.grad[0]), float(b.grad[0])), 1.0, places=6)
        # Below the cap: untouched, still returns the norm.
        total = clip_grad_norm_([a, b], max_norm=10.0)
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_clip_grad_norm_other_norms_and_value(self):
        a = make_param([0.0, 0.0], [3.0, -4.0])
        self.assertAlmostEqual(clip_grad_norm_([a], 100.0, norm_type=1), 7.0)
        self.assertAlmostEqual(
            clip_grad_norm_([a], 100.0, norm_type=float("inf")), 4.0)
        clip_grad_value_([a], 1.5)
        np.testing.assert_allclose(a.grad, [1.5, -1.5])

    def test_optimizer_state_dict_roundtrip(self):
        p = make_param([1.0, -1.0], [0.2, 0.3])
        opt = Adam([p], lr=0.05)
        for _ in range(5):
            p.grad[:] = [0.2, 0.3]
            opt.step()
        saved = opt.state_dict()
        q = Parameter(p.data.copy())
        opt2 = Adam([q], lr=0.5)        # wrong lr on purpose; load fixes it
        opt2.load_state_dict(saved)
        self.assertEqual(opt2.param_groups[0]["lr"], 0.05)
        p.grad[:] = q.grad[:] = [0.2, 0.3]
        opt.step()
        opt2.step()
        np.testing.assert_allclose(p.data, q.data)


# --------------------------------------------------------------------------- #
# Schedulers
# --------------------------------------------------------------------------- #
def fresh_opt(lr=1.0):
    return SGD([Parameter([0.0])], lr=lr)


class TestSchedulers(unittest.TestCase):
    def test_step_lr(self):
        opt = fresh_opt(1.0)
        sched = StepLR(opt, step_size=2, gamma=0.1)
        lrs = []
        for _ in range(5):
            sched.step()
            lrs.append(sched.get_lr()[0])
        np.testing.assert_allclose(lrs, [1.0, 0.1, 0.1, 0.01, 0.01])

    def test_multistep_and_exponential_lr(self):
        opt = fresh_opt(1.0)
        sched = MultiStepLR(opt, milestones=[2, 4], gamma=0.5)
        got = [sched.get_lr()[0]]
        for _ in range(4):
            sched.step()
            got.append(sched.get_lr()[0])
        np.testing.assert_allclose(got, [1, 1, 0.5, 0.5, 0.25])
        opt = fresh_opt(1.0)
        sched = ExponentialLR(opt, gamma=0.5)
        sched.step(); sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 0.25)

    def test_cosine_annealing_endpoints(self):
        opt = fresh_opt(1.0)
        sched = CosineAnnealingLR(opt, T_max=10, eta_min=0.1)
        for _ in range(5):
            sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 0.55)   # midpoint
        for _ in range(5):
            sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 0.1)    # eta_min at T_max

    def test_cosine_warm_restarts(self):
        opt = fresh_opt(1.0)
        sched = CosineAnnealingWarmRestarts(opt, T_0=4, T_mult=2)
        seen = []
        for _ in range(5):
            sched.step()
            seen.append(round(sched.get_lr()[0], 6))
        self.assertEqual(seen[3], 1.0)    # restart at step 4
        self.assertLess(seen[2], 0.2)      # near eta_min before restart

    def test_linear_warmup(self):
        opt = fresh_opt(1.0)
        sched = LinearWarmupLR(opt, warmup_steps=4, start_factor=0.1)
        self.assertAlmostEqual(sched.get_lr()[0], 0.1)    # on ramp at once
        for _ in range(2):
            sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 0.55)
        for _ in range(3):
            sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 1.0)    # capped at base

    def test_warmup_cosine(self):
        opt = fresh_opt(1.0)
        sched = WarmupCosineLR(opt, warmup_steps=2, total_steps=10,
                               eta_min=0.0, start_factor=0.1)
        self.assertAlmostEqual(sched.get_lr()[0], 0.1)
        sched.step(); sched.step()                          # end of warmup
        self.assertAlmostEqual(sched.get_lr()[0], 1.0)
        for _ in range(8):
            sched.step()
        self.assertAlmostEqual(sched.get_lr()[0], 0.0, places=10)

    def test_lambda_lr_per_group(self):
        a, b = Parameter([0.0]), Parameter([0.0])
        opt = SGD([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.1}])
        sched = LambdaLR(opt, [lambda s: 0.5 ** s, lambda s: 1.0])
        sched.step(); sched.step()
        np.testing.assert_allclose(sched.get_lr(), [0.25, 0.1])

    def test_reduce_on_plateau(self):
        opt = fresh_opt(1.0)
        sched = ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=2,
                                  threshold=0.0, threshold_mode="abs")
        for metric in [1.0, 0.9, 0.9, 0.9]:   # 2 bad epochs: not yet
            sched.step(metric)
        self.assertAlmostEqual(sched.get_lr()[0], 1.0)
        sched.step(0.9)                        # 3rd bad epoch > patience
        self.assertAlmostEqual(sched.get_lr()[0], 0.1)
        sched.step(0.5)                        # improvement resets counter
        self.assertEqual(sched.num_bad_epochs, 0)
        with self.assertRaises(ValueError):
            sched.step()                       # metric is required

    def test_reduce_on_plateau_min_lr_and_max_mode(self):
        opt = fresh_opt(0.05)
        sched = ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=0,
                                  threshold=0.0, threshold_mode="abs",
                                  min_lr=0.01)
        sched.step(0.5)
        sched.step(0.5)                        # no improvement -> reduce
        self.assertAlmostEqual(sched.get_lr()[0], 0.01)   # floored at min_lr

    def test_scheduler_state_dict_roundtrip(self):
        opt = fresh_opt(1.0)
        sched = CosineAnnealingLR(opt, T_max=20)
        for _ in range(7):
            sched.step()
        saved, expected = sched.state_dict(), sched.get_lr()
        opt2 = fresh_opt(1.0)
        sched2 = CosineAnnealingLR(opt2, T_max=20)
        sched2.load_state_dict(saved)
        np.testing.assert_allclose(sched2.get_lr(), expected)
        sched.step(); sched2.step()
        np.testing.assert_allclose(sched2.get_lr(), sched.get_lr())


# --------------------------------------------------------------------------- #
# End-to-end training
# --------------------------------------------------------------------------- #
def make_moons(n=200, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n_half = n // 2
    theta = rng.uniform(0, math.pi, n_half)
    upper = np.c_[np.cos(theta), np.sin(theta)]
    theta = rng.uniform(0, math.pi, n - n_half)
    lower = np.c_[1 - np.cos(theta), 1 - np.sin(theta) - 0.5]
    x = np.vstack([upper, lower]) + rng.normal(0, noise, (n, 2))
    y = np.array([0.0] * n_half + [1.0] * (n - n_half)).reshape(-1, 1)
    return x, y


class TestTraining(unittest.TestCase):
    def test_mlp_learns_xor(self):
        x = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0.0], [1], [1], [0]])
        model = Sequential(Linear(2, 16, init="he", seed=0), Tanh(),
                           Linear(16, 1, seed=1))
        opt = Adam(model.parameters(), lr=0.05)
        criterion = BCEWithLogitsLoss()
        first_loss = None
        for epoch in range(600):
            opt.zero_grad()
            loss = criterion(model(x), y)
            if first_loss is None:
                first_loss = loss
            model.backward(criterion.backward())
            opt.step()
        self.assertLess(loss, 0.05)
        self.assertLess(loss, first_loss)
        predictions = (model(x) > 0).astype(float)
        np.testing.assert_allclose(predictions, y)

    def test_mlp_learns_moons_with_scheduler_and_clipping(self):
        x, y = make_moons()
        model = Sequential(Linear(2, 32, init="he", seed=0), ReLU(),
                           Linear(32, 32, init="he", seed=1), ReLU(),
                           Linear(32, 1, seed=2))
        opt = AdamW(model.parameters(), lr=0.02, weight_decay=1e-4)
        sched = WarmupCosineLR(opt, warmup_steps=10, total_steps=300)
        criterion = BCEWithLogitsLoss()
        for epoch in range(300):
            opt.zero_grad()
            loss = criterion(model(x), y)
            model.backward(criterion.backward())
            clip_grad_norm_(model, max_norm=5.0)
            opt.step()
            sched.step()
        accuracy = np.mean((model(x) > 0).astype(float) == y)
        self.assertGreaterEqual(accuracy, 0.92)
        self.assertLess(loss, 0.25)

    def test_conv_net_learns_bright_pixel_position(self):
        # 4x4 images, label = whether the bright pixel is in the left half.
        rng = np.random.default_rng(0)
        n = 128
        x = rng.normal(0, 0.1, (n, 1, 4, 4))
        y = np.zeros((n, 1))
        for i in range(n):
            row, col = rng.integers(0, 4, 2)
            x[i, 0, row, col] += 2.0
            y[i, 0] = 1.0 if col < 2 else 0.0
        model = Sequential(Conv2D(1, 8, 3, padding=1, seed=0), ReLU(),
                           MaxPool2D(2), Flatten(), Linear(8 * 2 * 2, 1, seed=1))
        opt = Adam(model.parameters(), lr=0.01)
        criterion = BCEWithLogitsLoss()
        for epoch in range(200):
            opt.zero_grad()
            loss = criterion(model(x), y)
            model.backward(criterion.backward())
            opt.step()
        accuracy = np.mean((model(x) > 0).astype(float) == y)
        self.assertGreaterEqual(accuracy, 0.95)

    def test_linear_regression_with_sgd_momentum(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(100, 3))
        true_w = np.array([[2.0], [-1.0], [0.5]])
        y = x @ true_w + 0.7
        model = Sequential(Linear(3, 1, seed=0))
        opt = SGD(model.parameters(), lr=0.05, momentum=0.9)
        sched = StepLR(opt, step_size=100, gamma=0.5)
        criterion = MSELoss()
        for epoch in range(300):
            opt.zero_grad()
            criterion(model(x), y)
            model.backward(criterion.backward())
            opt.step()
            sched.step()
        np.testing.assert_allclose(model.layers[0].weight.data, true_w, atol=0.05)
        np.testing.assert_allclose(model.layers[0].bias.data, [0.7], atol=0.05)

    def test_multiclass_mlp_with_cross_entropy_and_batchnorm(self):
        # Three Gaussian blobs -> 3-class problem through BN + dropout (eval
        # mode must be used for the final accuracy measurement).
        rng = np.random.default_rng(0)
        centres = np.array([[2.0, 0], [-1, 2], [-1, -2]])
        x = np.vstack([c + rng.normal(0, 0.5, (60, 2)) for c in centres])
        y = np.repeat([0, 1, 2], 60)
        model = Sequential(Linear(2, 32, init="he", seed=0), BatchNorm(32),
                           ReLU(), Dropout(0.1, seed=0), Linear(32, 3, seed=1))
        opt = Adam(model.parameters(), lr=0.01)
        criterion = CrossEntropyLoss(label_smoothing=0.05)
        model.train()
        for epoch in range(200):
            opt.zero_grad()
            loss = criterion(model(x), y)
            model.backward(criterion.backward())
            opt.step()
        model.eval()
        accuracy = np.mean(np.argmax(model(x), axis=1) == y)
        self.assertGreaterEqual(accuracy, 0.95)


if __name__ == "__main__":
    unittest.main(verbosity=2)
