"""
Tests for mlfw.tensor (CORE part 1/8).

Run from the project root (~/workspace/mega5/03_ml_framework):

    python3 -m unittest tests.test_tensor -v
    python3 tests/test_tensor.py          # also works standalone

No pytest required (not installed in this environment); stdlib unittest
only.  The centrepiece is ``gradcheck``: central finite differences of a
scalar-valued function are compared against autograd gradients, which
catches sign errors, missing broadcast reduction, transposed matmul
adjoints, etc. far more reliably than hand-derived expectations alone.
Hand-derived cases are included too, for exactness where finite
differences are weak (ties, kinks, accumulation semantics).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from mlfw.tensor import (
    Tensor,
    arange,
    enable_grad,
    eye,
    full,
    is_grad_enabled,
    linspace,
    no_grad,
    ones,
    rand,
    randn,
    randint,
    tensor,
    zeros,
)

RNG = np.random.default_rng(1234)


def gradcheck(fn, inputs, eps=1e-6, tol=1e-5):
    """Check autograd vs central finite differences.

    ``fn`` maps a list of Tensors to a scalar Tensor.  ``inputs`` is a
    list of ndarrays.  Raises AssertionError on mismatch; returns the
    autograd gradients for optional further assertions.
    """
    tensors = [Tensor(np.array(x, dtype=np.float64), requires_grad=True) for x in inputs]
    out = fn(tensors)
    assert out.size == 1, f"gradcheck fn must return a scalar, got {out.shape}"
    out.backward()
    analytic = [t.grad.data.copy() for t in tensors]

    for idx, arr in enumerate(inputs):
        numeric = np.zeros_like(arr, dtype=np.float64)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            pos = it.multi_index
            orig = arr[pos]
            plus = [np.array(x, dtype=np.float64) for x in inputs]
            minus = [np.array(x, dtype=np.float64) for x in inputs]
            plus[idx][pos] = orig + eps
            minus[idx][pos] = orig - eps
            f_plus = fn([Tensor(x) for x in plus]).item()
            f_minus = fn([Tensor(x) for x in minus]).item()
            numeric[pos] = (f_plus - f_minus) / (2.0 * eps)
            it.iternext()
        if not np.allclose(analytic[idx], numeric, rtol=1e-4, atol=tol):
            raise AssertionError(
                f"gradcheck failed for input {idx}\n"
                f"analytic:\n{analytic[idx]}\nnumeric:\n{numeric}\n"
                f"max abs diff: {np.max(np.abs(analytic[idx] - numeric))}"
            )
    return analytic


def rand_array(*shape, scale=1.0):
    return RNG.standard_normal(shape) * scale


class TestConstruction(unittest.TestCase):
    def test_from_list(self):
        t = tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(t.shape, (2, 2))
        self.assertEqual(t.ndim, 2)
        self.assertEqual(t.size, 4)
        self.assertEqual(t.dtype, np.float64)
        np.testing.assert_array_equal(t.data, [[1, 2], [3, 4]])

    def test_scalar(self):
        t = tensor(3.5, requires_grad=True)
        self.assertEqual(t.shape, ())
        self.assertEqual(t.item(), 3.5)
        with self.assertRaises(TypeError):
            len(t)

    def test_int_dtype_kept_and_no_grad(self):
        t = tensor([1, 2, 3])
        self.assertTrue(np.issubdtype(t.dtype, np.integer))
        with self.assertRaises(ValueError):
            tensor([1, 2], requires_grad=True)

    def test_float32_normalised_to_float64(self):
        t = Tensor(np.array([1.0], dtype=np.float32))
        self.assertEqual(t.dtype, np.float64)
        t32 = Tensor(np.array([1.0], dtype=np.float32), dtype=np.float32)
        self.assertEqual(t32.dtype, np.float32)

    def test_factories(self):
        np.testing.assert_array_equal(zeros((2, 3)).data, np.zeros((2, 3)))
        np.testing.assert_array_equal(ones(4).data, np.ones(4))
        np.testing.assert_array_equal(full((2,), 7.0).data, [7.0, 7.0])
        np.testing.assert_array_equal(eye(3).data, np.eye(3))
        np.testing.assert_array_equal(eye(2, 3).data, np.eye(2, 3))
        np.testing.assert_array_equal(arange(5).data, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(arange(1, 7, 2).data, [1, 3, 5])
        np.testing.assert_allclose(linspace(0, 1, 5).data, [0, 0.25, 0.5, 0.75, 1])
        rng = np.random.default_rng(0)
        r = rand((1000,), rng=rng)
        self.assertTrue(np.all((r.data >= 0) & (r.data < 1)))
        n = randn((10000,), rng=np.random.default_rng(0))
        self.assertAlmostEqual(float(n.data.mean()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(n.data.std()), 1.0, delta=0.05)
        ints = randint(0, 10, (1000,), rng=np.random.default_rng(0))
        self.assertTrue(np.all((ints.data >= 0) & (ints.data < 10)))

    def test_repr_and_tolist(self):
        t = tensor([1.0, 2.0], requires_grad=True)
        self.assertIn("requires_grad=True", repr(t))
        self.assertEqual(t.tolist(), [1.0, 2.0])
        self.assertEqual(len(t), 2)

    def test_bool(self):
        self.assertTrue(bool(tensor([1.0])))
        with self.assertRaises(ValueError):
            bool(tensor([1.0, 2.0]))

    def test_requires_grad_underscore(self):
        t = tensor([1.0, 2.0])
        self.assertIs(t.requires_grad_(True), t)
        self.assertTrue(t.requires_grad)
        y = (t * t).sum()
        with self.assertRaises(RuntimeError):
            y.requires_grad_(False)


class TestElementwiseGradcheck(unittest.TestCase):
    def test_add_broadcast(self):
        a, b = rand_array(3, 4), rand_array(4)
        gradcheck(lambda ts: (ts[0] + ts[1]).sum(), [a, b])
        gradcheck(lambda ts: ((ts[0] + ts[1]) ** 2).sum(), [a, b])

    def test_add_broadcast_both_sides(self):
        a, b = rand_array(3, 1), rand_array(1, 4)
        gradcheck(lambda ts: ((ts[0] + ts[1]) ** 2).sum(), [a, b])

    def test_sub_and_rsub(self):
        a, b = rand_array(3, 3), rand_array(3)
        gradcheck(lambda ts: ((ts[0] - ts[1]) ** 2).sum(), [a, b])
        gradcheck(lambda ts: ((1.5 - ts[0]) ** 2).sum(), [a])

    def test_mul_broadcast(self):
        a, b = rand_array(4, 1), rand_array(5)
        gradcheck(lambda ts: (ts[0] * ts[1]).sum(), [a, b])
        gradcheck(lambda ts: (2.5 * ts[0]).sum(), [a])

    def test_div_and_rdiv(self):
        a = rand_array(3, 3)
        b = rand_array(3) + 2.0  # keep away from 0
        gradcheck(lambda ts: (ts[0] / ts[1]).sum(), [a, b])
        gradcheck(lambda ts: (3.0 / (ts[0] + 2.0)).sum(), [a])

    def test_pow_scalar_exponent(self):
        a = np.abs(rand_array(3, 3)) + 0.5  # positive: fractional powers
        gradcheck(lambda ts: (ts[0] ** 3).sum(), [a])
        gradcheck(lambda ts: (ts[0] ** 0.5).sum(), [a])
        gradcheck(lambda ts: (ts[0] ** -1).sum(), [a])
        # Integer powers of negative bases are fine and must not be
        # poisoned by the (unused) log(x) exponent gradient.
        neg = rand_array(3, 3) - 1.0
        gradcheck(lambda ts: (ts[0] ** 3).sum(), [neg])

    def test_pow_tensor_exponent(self):
        a = np.abs(rand_array(3, 3)) + 0.5
        b = rand_array(3) * 0.5
        gradcheck(lambda ts: (ts[0] ** ts[1]).sum(), [a, b])
        gradcheck(lambda ts: (2.0 ** ts[0]).sum(), [b])

    def test_neg_abs(self):
        a = rand_array(4, 4)
        a[np.abs(a) < 0.2] += 0.5  # avoid the kink at 0
        gradcheck(lambda ts: (-ts[0]).sum(), [a])
        gradcheck(lambda ts: (abs(ts[0]) ** 2).sum(), [a])
        gradcheck(lambda ts: ts[0].abs().sum(), [a])

    def test_scalar_operands_both_sides(self):
        x = tensor(2.0, requires_grad=True)
        y = 1 + x + 3 * x - x / 2 + 10 - x
        y.backward()
        # d/dx (1 + x + 3x - x/2 + 10 - x) = 1 + 3 - 0.5 - 1 = 2.5
        self.assertAlmostEqual(x.grad.item(), 2.5)

    def test_shared_subexpression_accumulates(self):
        # y = x*x + x  ->  dy/dx = 2x + 1 ; both paths must contribute.
        x = tensor(3.0, requires_grad=True)
        y = x * x + x
        y.backward()
        self.assertAlmostEqual(x.grad.item(), 7.0)

    def test_diamond_graph(self):
        a = rand_array(3, 3)
        gradcheck(
            lambda ts: (ts[0] * ts[0]).sum() + ts[0].sum() ** 2,
            [a],
        )


class TestMatmul(unittest.TestCase):
    def test_matmul_2d_values(self):
        a = tensor([[1.0, 2.0], [3.0, 4.0]])
        b = tensor([[5.0, 6.0], [7.0, 8.0]])
        np.testing.assert_array_equal((a @ b).data, [[19, 22], [43, 50]])

    def test_matmul_2d_gradcheck(self):
        a, b = rand_array(3, 4), rand_array(4, 2)
        gradcheck(lambda ts: (ts[0] @ ts[1]).sum(), [a, b])
        gradcheck(lambda ts: ((ts[0] @ ts[1]) ** 2).sum(), [a, b])

    def test_matvec_and_vecmat_gradcheck(self):
        a, v, w = rand_array(3, 4), rand_array(4), rand_array(3)
        gradcheck(lambda ts: (ts[0] @ ts[1]).sum(), [a, v])
        gradcheck(lambda ts: (ts[0] @ ts[1]).sum(), [w, a])

    def test_dot_product_gradcheck(self):
        a, b = rand_array(5), rand_array(5)
        gradcheck(lambda ts: ts[0] @ ts[1], [a, b])
        gradcheck(lambda ts: (ts[0] @ ts[1]) ** 2, [a, b])

    def test_batched_matmul_gradcheck(self):
        a, b = rand_array(2, 3, 4), rand_array(2, 4, 5)
        gradcheck(lambda ts: ((ts[0] @ ts[1]) ** 2).sum(), [a, b])

    def test_broadcast_batch_matmul_gradcheck(self):
        a, b = rand_array(1, 3, 4), rand_array(2, 4, 2)
        gradcheck(lambda ts: (ts[0] @ ts[1]).sum(), [a, b])
        a2, b2 = rand_array(3, 4), rand_array(2, 4, 2)
        gradcheck(lambda ts: (ts[0] @ ts[1]).sum(), [a2, b2])

    def test_linear_layer_gradcheck(self):
        # y = x W + b with broadcasting bias -- the canonical layer.
        x, w, b = rand_array(4, 3), rand_array(3, 5), rand_array(5)
        gradcheck(
            lambda ts: (((ts[0] @ ts[1] + ts[2]).tanh()) ** 2).sum(),
            [x, w, b],
        )

    def test_rmatmul(self):
        a = rand_array(2, 3)
        x = tensor(rand_array(3, 2), requires_grad=True)
        (a @ x).sum().backward()
        np.testing.assert_allclose(x.grad.data, a.T @ np.ones((2, 2)))


class TestShapeOps(unittest.TestCase):
    def test_reshape_gradcheck(self):
        a = rand_array(2, 6)
        gradcheck(lambda ts: (ts[0].reshape(3, 4) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].reshape(-1) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].reshape(12) ** 2).sum(), [a])
        self.assertEqual(tensor(a).reshape((4, 3)).shape, (4, 3))

    def test_transpose_gradcheck(self):
        a = rand_array(3, 5)
        gradcheck(lambda ts: (ts[0].T ** 2).sum(), [a])
        b = rand_array(2, 3, 4)
        gradcheck(lambda ts: (ts[0].transpose(2, 0, 1) ** 2).sum(), [b])
        gradcheck(lambda ts: (ts[0].permute(1, 2, 0) ** 2).sum(), [b])
        # Two-arg swap on 3-D (PyTorch convention).
        gradcheck(lambda ts: (ts[0].transpose(0, 2) ** 2).sum(), [b])
        gradcheck(lambda ts: (ts[0].swapaxes(0, 1) ** 2).sum(), [b])
        with self.assertRaises(ValueError):
            tensor(b).transpose(0, 0, 1)

    def test_flatten_squeeze_unsqueeze(self):
        a = rand_array(2, 3, 4)
        gradcheck(lambda ts: (ts[0].flatten() ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].flatten(1) ** 2).sum(), [a])
        b = rand_array(1, 3, 1)
        gradcheck(lambda ts: (ts[0].squeeze() ** 2).sum(), [b])
        gradcheck(lambda ts: (ts[0].squeeze(0) ** 2).sum(), [b])
        gradcheck(lambda ts: (ts[0].unsqueeze(0) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].unsqueeze(-1) ** 2).sum(), [a])
        self.assertEqual(tensor(a).unsqueeze(1).shape, (2, 1, 3, 4))

    def test_slice_gradcheck(self):
        a = rand_array(4, 5)
        gradcheck(lambda ts: (ts[0][1:3, ::2] ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0][:, -1] ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0][0] ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0][..., 1:3] ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0][None, :, :] ** 2).sum(), [a])

    def test_slice_backward_scatters_zeros_elsewhere(self):
        x = tensor(np.ones((3, 3)), requires_grad=True)
        x[1, 1].backward()
        expected = np.zeros((3, 3)); expected[1, 1] = 1.0
        np.testing.assert_array_equal(x.grad.data, expected)

    def test_fancy_index_gradcheck_repeated_indices(self):
        a = rand_array(5, 3)
        idx = np.array([0, 2, 2, 4, 2])  # repeats must accumulate
        gradcheck(lambda ts: (ts[0][idx] ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0][[1, 1, 3]] ** 2).sum(), [a])

    def test_cat_stack_split_gradcheck(self):
        a, b = rand_array(2, 3), rand_array(4, 3)
        gradcheck(lambda ts: (Tensor.cat([ts[0], ts[1]], axis=0) ** 2).sum(), [a, b])
        c, d = rand_array(2, 3), rand_array(2, 5)
        gradcheck(lambda ts: (Tensor.cat([ts[0], ts[1]], axis=1) ** 2).sum(), [c, d])
        e, f = rand_array(3, 3), rand_array(3, 3)
        gradcheck(lambda ts: (Tensor.stack([ts[0], ts[1]], axis=0) ** 2).sum(), [e, f])
        gradcheck(lambda ts: (Tensor.stack([ts[0], ts[1]], axis=-1) ** 2).sum(), [e, f])
        g = rand_array(6, 2)
        def split_fn(ts):
            p, q = ts[0].split([2, 4], axis=0)
            return (p ** 2).sum() + (q * 3).sum()
        gradcheck(split_fn, [g])
        with self.assertRaises(ValueError):
            tensor(g).split([1, 1])


class TestReductions(unittest.TestCase):
    def test_sum_gradcheck(self):
        a = rand_array(3, 4)
        gradcheck(lambda ts: ts[0].sum(), [a])
        gradcheck(lambda ts: (ts[0].sum(axis=0) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].sum(axis=1, keepdims=True) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].sum(axis=(0, 1)) ** 2), [a])
        gradcheck(lambda ts: (ts[0].sum(axis=-1) ** 2).sum(), [a])

    def test_mean_gradcheck(self):
        a = rand_array(3, 4)
        gradcheck(lambda ts: ts[0].mean(), [a])
        gradcheck(lambda ts: (ts[0].mean(axis=0) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].mean(axis=(0, 1), keepdims=True) ** 2).sum(), [a])

    def test_max_min_gradcheck(self):
        a = rand_array(3, 4)
        gradcheck(lambda ts: ts[0].max(), [a])
        gradcheck(lambda ts: ts[0].min(), [a])
        gradcheck(lambda ts: (ts[0].max(axis=1) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].min(axis=0, keepdims=True) ** 2).sum(), [a])

    def test_max_ties_split_gradient(self):
        x = tensor([2.0, 2.0, 1.0], requires_grad=True)
        x.max().backward()
        np.testing.assert_allclose(x.grad.data, [0.5, 0.5, 0.0])
        y = tensor([1.0, 1.0, 3.0], requires_grad=True)
        y.min().backward()
        np.testing.assert_allclose(y.grad.data, [0.5, 0.5, 0.0])

    def test_var_std_norm_gradcheck(self):
        a = rand_array(4, 5)
        gradcheck(lambda ts: ts[0].var(), [a])
        gradcheck(lambda ts: ts[0].var(axis=1).sum(), [a])
        gradcheck(lambda ts: ts[0].var(unbiased=True), [a])
        gradcheck(lambda ts: ts[0].std(), [a])
        gradcheck(lambda ts: ts[0].norm(), [a])
        self.assertAlmostEqual(
            tensor(a).var().item(), float(np.var(a)), places=12)

    def test_reduction_values(self):
        t = tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(t.sum().item(), 10.0)
        np.testing.assert_array_equal(t.sum(axis=0).data, [4, 6])
        np.testing.assert_array_equal(t.mean(axis=1).data, [1.5, 3.5])
        self.assertEqual(t.max().item(), 4.0)
        self.assertEqual(t.min().item(), 1.0)
        self.assertEqual(t.sum(axis=1, keepdims=True).shape, (2, 1))


class TestActivations(unittest.TestCase):
    def test_exp_log_sqrt_gradcheck(self):
        a = rand_array(3, 3)
        gradcheck(lambda ts: ts[0].exp().sum(), [a])
        positive = np.abs(a) + 0.5
        gradcheck(lambda ts: ts[0].log().sum(), [positive])
        gradcheck(lambda ts: ts[0].sqrt().sum(), [positive])
        gradcheck(lambda ts: (ts[0].exp().log() ** 2).sum(), [a])

    def test_tanh_sigmoid_gradcheck(self):
        a = rand_array(3, 4)
        gradcheck(lambda ts: ts[0].tanh().sum(), [a])
        gradcheck(lambda ts: ts[0].sigmoid().sum(), [a])
        gradcheck(lambda ts: (ts[0].tanh() * ts[0].sigmoid()).sum(), [a])

    def test_sigmoid_extremes_no_overflow(self):
        t = tensor([-1000.0, 0.0, 1000.0])
        np.testing.assert_allclose(t.sigmoid().data, [0.0, 0.5, 1.0], atol=1e-12)

    def test_relu_gradcheck_and_kink(self):
        a = rand_array(4, 4)
        a[np.abs(a) < 0.2] += 0.5
        gradcheck(lambda ts: ts[0].relu().sum(), [a])
        gradcheck(lambda ts: ts[0].leaky_relu(0.1).sum(), [a])
        x = tensor([-1.0, 0.0, 2.0], requires_grad=True)
        x.relu().sum().backward()
        np.testing.assert_array_equal(x.grad.data, [0.0, 0.0, 1.0])

    def test_gelu_silu_gradcheck(self):
        a = rand_array(3, 3)
        gradcheck(lambda ts: ts[0].gelu().sum(), [a])
        gradcheck(lambda ts: ts[0].silu().sum(), [a])
        self.assertAlmostEqual(tensor([0.0]).gelu().item(), 0.0, places=12)

    def test_softmax_values_and_gradcheck(self):
        a = rand_array(3, 5)
        s = tensor(a).softmax(axis=-1)
        np.testing.assert_allclose(s.data.sum(axis=-1), np.ones(3), atol=1e-12)
        self.assertTrue(np.all(s.data > 0))
        gradcheck(lambda ts: (ts[0].softmax(axis=-1) ** 2).sum(), [a])
        gradcheck(lambda ts: (ts[0].softmax(axis=0) ** 2).sum(), [a])
        # Weighted sum: exercises the full Jacobian-vector product.
        w = rand_array(3, 5)
        gradcheck(lambda ts: (ts[0].softmax(axis=-1) * tensor(w)).sum(), [a])

    def test_softmax_shift_invariance_and_stability(self):
        a = rand_array(2, 4)
        s1 = tensor(a).softmax().data
        s2 = tensor(a + 1000.0).softmax().data  # would overflow naively
        np.testing.assert_allclose(s1, s2, atol=1e-12)

    def test_log_softmax_gradcheck(self):
        a = rand_array(3, 5)
        gradcheck(lambda ts: (ts[0].log_softmax(axis=-1) ** 2).sum(), [a])
        np.testing.assert_allclose(
            tensor(a).log_softmax().data,
            np.log(tensor(a).softmax().data), atol=1e-12)

    def test_clip_gradcheck(self):
        a = rand_array(4, 4)
        a[np.abs(np.abs(a) - 0.5) < 0.1] += 0.3  # avoid kink points
        gradcheck(lambda ts: ts[0].clip(-0.5, 0.5).sum(), [a])
        x = tensor([-2.0, 0.0, 2.0], requires_grad=True)
        x.clip(-1.0, 1.0).sum().backward()
        np.testing.assert_array_equal(x.grad.data, [0.0, 1.0, 0.0])


class TestBackwardSemantics(unittest.TestCase):
    def test_grad_accumulation_and_zero_grad(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        (x * x).sum().backward()
        np.testing.assert_array_equal(x.grad.data, [2.0, 4.0])
        (x * x).sum().backward()  # accumulates, does not overwrite
        np.testing.assert_array_equal(x.grad.data, [4.0, 8.0])
        x.zero_grad()
        self.assertIsNone(x.grad)
        (x * x).sum().backward()
        np.testing.assert_array_equal(x.grad.data, [2.0, 4.0])

    def test_backward_twice_same_graph_accumulates(self):
        x = tensor(3.0, requires_grad=True)
        y = x * x
        y.backward()
        y.backward()  # graph retained (documented behaviour)
        self.assertAlmostEqual(x.grad.item(), 12.0)

    def test_non_scalar_backward_needs_gradient(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        y = x * 2
        with self.assertRaises(RuntimeError):
            y.backward()
        y.backward(gradient=tensor([1.0, 10.0]))
        np.testing.assert_array_equal(x.grad.data, [2.0, 20.0])
        with self.assertRaises(RuntimeError):
            y.backward(gradient=tensor([1.0]))

    def test_no_grad_context(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        with no_grad():
            self.assertFalse(is_grad_enabled())
            y = (x * x).sum()
            self.assertFalse(y.requires_grad)
            with self.assertRaises(RuntimeError):
                y.backward()
            with enable_grad():
                self.assertTrue(is_grad_enabled())
                z = (x * x).sum()
                self.assertTrue(z.requires_grad)
            self.assertFalse(is_grad_enabled())
        self.assertTrue(is_grad_enabled())
        z.backward()
        np.testing.assert_array_equal(x.grad.data, [2.0, 4.0])

    def test_no_grad_restores_on_exception(self):
        with self.assertRaises(ValueError):
            with no_grad():
                raise ValueError("boom")
        self.assertTrue(is_grad_enabled())

    def test_detach_cuts_graph(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        y = x.detach() * 3
        self.assertFalse(y.requires_grad)
        np.testing.assert_array_equal(y.data, [3.0, 6.0])
        self.assertIsNone(x.grad)

    def test_clone_flows_gradient_and_copies(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        c = x.clone()
        c.data[0] = 99.0
        self.assertEqual(x.data[0], 1.0)  # independent storage
        x2 = tensor([1.0, 2.0], requires_grad=True)
        (x2.clone() ** 2).sum().backward()
        np.testing.assert_array_equal(x2.grad.data, [2.0, 4.0])

    def test_no_grad_input_gets_no_grad(self):
        x = tensor([1.0, 2.0], requires_grad=True)
        w = tensor([3.0, 4.0])  # constant
        (x * w).sum().backward()
        np.testing.assert_array_equal(x.grad.data, [3.0, 4.0])
        self.assertIsNone(w.grad)

    def test_intermediate_grad_populated(self):
        x = tensor(2.0, requires_grad=True)
        h = x * 3
        y = h * h
        y.backward()
        self.assertAlmostEqual(h.grad.item(), 12.0)  # 2h = 12
        self.assertAlmostEqual(x.grad.item(), 36.0)

    def test_deep_chain_no_recursion_limit(self):
        x = tensor(1.0, requires_grad=True)
        y = x
        for _ in range(5000):
            y = y * 1.0001 + 0.0
        y.backward()
        self.assertAlmostEqual(x.grad.item(), 1.0001 ** 5000, delta=1e-6)

    def test_comparisons(self):
        a = tensor([1.0, 2.0, 3.0])
        np.testing.assert_array_equal((a > 1.5).data, [False, True, True])
        np.testing.assert_array_equal((a == 2.0).data, [False, True, False])
        np.testing.assert_array_equal((a <= 2.0).data, [True, True, False])
        self.assertFalse((a > 1.5).requires_grad)


class TestCompositeModels(unittest.TestCase):
    def test_mlp_gradcheck(self):
        # Two-layer MLP with tanh + MSE loss: end-to-end sanity.
        x = rand_array(5, 4)
        w1, b1 = rand_array(4, 6), rand_array(6)
        w2, b2 = rand_array(6, 3), rand_array(3)
        target = rand_array(5, 3)

        def mlp(ts):
            h = (tensor(x) @ ts[0] + ts[1]).tanh()
            out = h @ ts[2] + ts[3]
            diff = out - tensor(target)
            return (diff * diff).mean()

        gradcheck(mlp, [w1, b1, w2, b2])

    def test_cross_entropy_gradcheck(self):
        logits = rand_array(4, 5)
        targets = np.array([0, 2, 4, 1])

        def ce(ts):
            logp = ts[0].log_softmax(axis=-1)
            picked = logp[np.arange(4), targets]
            return -picked.mean()

        gradcheck(ce, [logits])
        # Closed form: (softmax - one_hot) / N
        x = tensor(logits, requires_grad=True)
        ce([x]).backward()
        probs = tensor(logits).softmax(axis=-1).data
        probs[np.arange(4), targets] -= 1.0
        np.testing.assert_allclose(x.grad.data, probs / 4.0, atol=1e-12)

    def test_gradient_descent_reduces_loss(self):
        # Fit y = 2x + 1 with plain SGD through the autograd engine.
        rng = np.random.default_rng(7)
        xs = rng.standard_normal((64, 1))
        ys = 2.0 * xs + 1.0 + 0.01 * rng.standard_normal((64, 1))
        w = tensor([[0.0]], requires_grad=True)
        b = tensor([0.0], requires_grad=True)
        losses = []
        for _ in range(200):
            pred = tensor(xs) @ w + b
            diff = pred - tensor(ys)
            loss = (diff * diff).mean()
            losses.append(loss.item())
            w.zero_grad(); b.zero_grad()
            loss.backward()
            with no_grad():
                w.data -= 0.1 * w.grad.data
                b.data -= 0.1 * b.grad.data
        self.assertLess(losses[-1], losses[0] * 0.01)
        self.assertAlmostEqual(w.item(), 2.0, delta=0.05)
        self.assertAlmostEqual(b.item(), 1.0, delta=0.05)

    def test_broadcast_bias_gradient_is_column_sum(self):
        x = tensor(rand_array(4, 3))
        b = tensor(np.zeros(3), requires_grad=True)
        (x + b).sum().backward()
        np.testing.assert_array_equal(b.grad.data, [4.0, 4.0, 4.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
