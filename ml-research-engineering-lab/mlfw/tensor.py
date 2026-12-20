"""
mlfw.tensor -- a small reverse-mode automatic differentiation engine.

Part 1/8 (CORE) of the mega5 ML-framework-from-scratch project.

Design notes
------------
* Storage is a NumPy ``ndarray`` (float64 by default).  NumPy gives us
  fast, correct broadcasting / matmul / reductions; everything that makes
  this an *autograd* engine -- graph construction, topological ordering,
  vector-Jacobian products, gradient accumulation, ``no_grad`` -- is
  implemented here from scratch.
* Every differentiable operation returns a new :class:`Tensor` that
  remembers its parents (``_prev``) and a closure (``_backward``) which,
  given the gradient w.r.t. the operation's output, accumulates
  gradients into its parents.
* ``Tensor.backward()`` topologically sorts the graph reachable from the
  tensor and walks it in reverse, so each node's ``_backward`` runs only
  after *all* of its consumers have contributed to its gradient.  This
  is what makes shared sub-expressions (``y = x*x + x``) accumulate
  correctly instead of overwriting.
* Gradients accumulate into ``.grad`` (itself a ``Tensor`` or ``None``)
  and are never implicitly cleared -- call ``zero_grad()`` (or assign
  ``grad = None``) between optimisation steps, exactly like PyTorch.
* Broadcasting is handled in the backward pass by ``_unbroadcast``,
  which sums a broadcast gradient back down to the operand's shape.
* The graph is retained after ``backward()`` (like
  ``retain_graph=True``), so calling ``backward()`` twice accumulates
  twice.  This is deliberate: it is simple, predictable, and documented;
  the tests pin the behaviour down.

Only NumPy + the standard library are used.
"""

from __future__ import annotations

import contextlib
import math
import threading
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Tensor",
    "tensor",
    "zeros",
    "ones",
    "full",
    "empty",
    "eye",
    "arange",
    "linspace",
    "rand",
    "randn",
    "randint",
    "no_grad",
    "enable_grad",
    "is_grad_enabled",
    "set_grad_enabled",
]

ArrayLike = Union["Tensor", np.ndarray, float, int, Sequence[Any]]
Shape = Union[int, Sequence[int]]

# ---------------------------------------------------------------------------
# Global grad-mode state
# ---------------------------------------------------------------------------
# A thread-local flag so that ``with no_grad():`` in one thread cannot
# silently disable graph construction in another.

_state = threading.local()


def is_grad_enabled() -> bool:
    """Return True when operations record a computation graph."""
    return getattr(_state, "grad_enabled", True)


def set_grad_enabled(enabled: bool) -> None:
    """Globally (per-thread) enable or disable graph construction."""
    _state.grad_enabled = bool(enabled)


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Context manager: operations inside build no graph.

    Tensors created inside still carry data; they simply have no parents
    and ``requires_grad`` is effectively ignored for graph purposes.
    Nested ``no_grad`` / ``enable_grad`` blocks restore the previous
    state on exit, even when an exception propagates.
    """
    prev = is_grad_enabled()
    set_grad_enabled(False)
    try:
        yield
    finally:
        set_grad_enabled(prev)


@contextlib.contextmanager
def enable_grad() -> Iterator[None]:
    """Context manager: force graph construction (inverse of no_grad)."""
    prev = is_grad_enabled()
    set_grad_enabled(True)
    try:
        yield
    finally:
        set_grad_enabled(prev)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_array(data: Any, dtype: Optional[Any] = None) -> np.ndarray:
    """Convert array-like input to an ndarray, defaulting floats to f64."""
    if isinstance(data, Tensor):
        arr = data.data
    else:
        arr = np.asarray(data)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    elif arr.dtype == object:
        raise TypeError("Tensor data must be numeric, got dtype=object")
    elif np.issubdtype(arr.dtype, np.floating):
        # Normalise float32 -> float64 so finite-difference gradient
        # checks (and users' expectations) are not limited by f32 eps.
        # An explicit dtype= argument still wins.
        arr = arr.astype(np.float64, copy=False)
    return arr


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape`` (inverse of NumPy broadcasting).

    Broadcasting stretches size-1 axes and prepends new leading axes;
    the adjoint operation sums over exactly those axes.
    """
    if grad.shape == shape:
        return grad
    # Sum away prepended leading axes.
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = grad.sum(axis=tuple(range(extra)))
    # Sum (keeping dims) over axes that were stretched from size 1.
    axes = tuple(i for i, dim in enumerate(shape) if dim == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad.reshape(shape)


def _ensure_tensor(value: ArrayLike) -> "Tensor":
    if isinstance(value, Tensor):
        return value
    return Tensor(value)


def _normalise_axis(axis: Union[int, Tuple[int, ...], None], ndim: int) -> Optional[Tuple[int, ...]]:
    """Normalise an axis argument to a tuple of non-negative axes."""
    if axis is None:
        return None
    if isinstance(axis, (tuple, list)):
        axes = tuple(a + ndim if a < 0 else a for a in axis)
    else:
        axes = (axis + ndim if axis < 0 else axis,)
    for a in axes:
        if not 0 <= a < ndim:
            raise IndexError(f"axis {a} is out of bounds for tensor with {ndim} dims")
    if len(set(axes)) != len(axes):
        raise ValueError(f"duplicate value in axis {axis!r}")
    return axes


# ---------------------------------------------------------------------------
# Tensor
# ---------------------------------------------------------------------------

class Tensor:
    """An n-dimensional array with reverse-mode automatic differentiation.

    Parameters
    ----------
    data:
        Array-like (list, tuple, ndarray, scalar, or another Tensor).
        Floating point data is stored as float64 unless ``dtype`` says
        otherwise; integer / boolean data keeps its dtype and is not
        differentiable.
    requires_grad:
        If True (and grad mode is on), operations on this tensor record
        a graph and ``backward()`` populates ``.grad``.  Only floating
        point tensors may require grad.
    """

    __slots__ = ("data", "requires_grad", "grad", "_backward", "_prev", "_op")
    # Tell NumPy to defer to our operators for ndarray <op> Tensor.
    __array_priority__ = 1000

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        dtype: Optional[Any] = None,
    ) -> None:
        self.data: np.ndarray = _as_array(data, dtype=dtype)
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            raise ValueError(
                "only floating point tensors can require grad, "
                f"got dtype {self.data.dtype}"
            )
        self.requires_grad: bool = bool(requires_grad)
        self.grad: Optional["Tensor"] = None
        self._backward: Callable[[np.ndarray], None] = lambda grad: None
        self._prev: Tuple["Tensor", ...] = ()
        self._op: str = ""

    # -- basic properties ---------------------------------------------------

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        """Total number of elements (``numel`` alias)."""
        return int(self.data.size)

    def numel(self) -> int:
        return int(self.data.size)

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    def __repr__(self) -> str:
        grad = ", requires_grad=True" if self.requires_grad else ""
        body = np.array2string(self.data, prefix="Tensor(")
        return f"Tensor({body}{grad})"

    def __bool__(self) -> bool:
        if self.size != 1:
            raise ValueError(
                "the truth value of a tensor with more than one element "
                "is ambiguous"
            )
        return bool(self.data)

    def item(self) -> Any:
        """Return the single element as a Python scalar."""
        return self.data.item()

    def tolist(self) -> Any:
        return self.data.tolist()

    def numpy(self) -> np.ndarray:
        """Return the underlying ndarray (shared storage -- be careful)."""
        return self.data

    def __array__(self, dtype: Optional[Any] = None, copy: Optional[bool] = None) -> np.ndarray:
        arr = self.data
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy:
            arr = arr.copy()
        return arr

    # -- grad bookkeeping ---------------------------------------------------

    def _accumulate(self, grad: np.ndarray) -> None:
        """Add ``grad`` (ndarray, same shape as self) into ``.grad``."""
        if not self.requires_grad:
            return
        grad = np.asarray(grad, dtype=self.data.dtype)
        if grad.shape != self.shape:
            raise RuntimeError(
                f"gradient shape {grad.shape} does not match tensor shape {self.shape}"
            )
        if self.grad is None:
            # Copy: callers may reuse/mutate the buffer they passed.
            self.grad = Tensor(grad.copy())
        else:
            self.grad.data = self.grad.data + grad

    def zero_grad(self) -> None:
        """Reset ``.grad`` to None (next backward starts from scratch)."""
        self.grad = None

    def detach(self) -> "Tensor":
        """Return a tensor sharing storage but cut off from the graph."""
        out = Tensor(self.data, requires_grad=False)
        return out

    def clone(self) -> "Tensor":
        """Return a differentiable copy (gradient flows through)."""
        return self * 1.0 if self._tracks() else Tensor(self.data.copy())

    def requires_grad_(self, requires_grad: bool = True) -> "Tensor":
        if requires_grad and not np.issubdtype(self.data.dtype, np.floating):
            raise ValueError("only floating point tensors can require grad")
        if self._prev:
            raise RuntimeError(
                "you can only change requires_grad of leaf tensors"
            )
        self.requires_grad = bool(requires_grad)
        return self

    @property
    def is_leaf(self) -> bool:
        return len(self._prev) == 0

    def _tracks(self) -> bool:
        """True if operations on self should record a graph."""
        return is_grad_enabled() and (
            self.requires_grad or len(self._prev) > 0
        )

    # -- backward -----------------------------------------------------------

    def backward(self, gradient: Optional[ArrayLike] = None) -> None:
        """Backpropagate gradients from this tensor through its graph.

        For a scalar tensor ``gradient`` may be omitted (defaults to 1).
        For a non-scalar tensor an explicit ``gradient`` of the same
        shape is required -- it is the vector in the vector-Jacobian
        product.  Gradients accumulate into every reachable leaf (and
        intermediate) tensor that has ``requires_grad=True``; note that
        intermediate results of operations have ``requires_grad=True``
        whenever any input did, so their ``.grad`` is populated too,
        which is handy for debugging.

        The graph is retained: calling ``backward()`` again accumulates
        a second time.  Use ``zero_grad()`` to reset.
        """
        if not is_grad_enabled():
            raise RuntimeError("backward() called inside no_grad()")
        if gradient is None:
            if self.size != 1:
                raise RuntimeError(
                    "grad can be implicitly created only for scalar outputs; "
                    f"got shape {self.shape} -- pass an explicit gradient"
                )
            grad = np.ones_like(self.data, dtype=np.float64)
        else:
            grad = _as_array(gradient, dtype=np.float64)
            if grad.shape != self.shape:
                raise RuntimeError(
                    f"gradient shape {grad.shape} does not match tensor "
                    f"shape {self.shape}"
                )

        # Topological order via iterative DFS (recursion would blow the
        # Python stack on deep graphs, e.g. unrolled RNNs / long chains).
        topo: list[Tensor] = []
        visited: set[int] = set()
        stack: list[Tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._prev:
                if id(parent) not in visited:
                    stack.append((parent, False))

        # Seed and walk in reverse topological order.  We keep a local
        # dict of gradients so that (a) shared nodes receive the sum of
        # all consumers before their own _backward runs, and (b) the
        # persistent .grad accumulation is a separate, final step.
        grads: dict[int, np.ndarray] = {id(self): grad}
        nodes: dict[int, Tensor] = {id(n): n for n in topo}
        for node in reversed(topo):
            node_grad = grads.get(id(node))
            if node_grad is None:
                continue
            node._accumulate(node_grad)
            if node._prev:
                # _backward closures write into parents via _emit, which
                # we route into `grads`.  To do that without changing
                # every closure's signature, closures call
                # parent._receive(g) -- see _make_output.
                node._backward(node_grad, grads)  # type: ignore[arg-type]
        _ = nodes  # (kept for clarity / future debugging hooks)

    # -- output construction -------------------------------------------------

    @staticmethod
    def _make_output(
        data: np.ndarray,
        parents: Sequence["Tensor"],
        backward_fn: Callable[[np.ndarray, Callable[["Tensor", np.ndarray], None]], None],
        op: str,
    ) -> "Tensor":
        """Build an operation result, wiring the graph if needed.

        ``backward_fn(grad_output, emit)`` must call ``emit(parent, g)``
        for each parent it contributes gradient to.  Routing through
        ``emit`` (instead of touching ``parent.grad`` directly) is what
        lets :meth:`backward` sum contributions from multiple consumers
        before propagating further.
        """
        tracks = is_grad_enabled() and any(p._tracks() for p in parents)
        out = Tensor(data, requires_grad=tracks)
        if tracks:
            out._prev = tuple(parents)
            out._op = op

            def _backward(grad_out: np.ndarray, grads: dict) -> None:
                def emit(parent: "Tensor", g: np.ndarray) -> None:
                    if not parent._tracks():
                        return
                    g = np.asarray(g, dtype=np.float64)
                    key = id(parent)
                    if key in grads:
                        grads[key] = grads[key] + g
                    else:
                        grads[key] = g

                backward_fn(grad_out, emit)

            out._backward = _backward  # type: ignore[assignment]
        return out

    # =======================================================================
    # Elementwise binary ops (all broadcasting-aware)
    # =======================================================================

    def __add__(self, other: ArrayLike) -> "Tensor":
        other_t = _ensure_tensor(other)

        def bw(g, emit):
            emit(self, _unbroadcast(g, self.shape))
            emit(other_t, _unbroadcast(g, other_t.shape))

        return Tensor._make_output(self.data + other_t.data, (self, other_t), bw, "add")

    __radd__ = __add__

    def __sub__(self, other: ArrayLike) -> "Tensor":
        other_t = _ensure_tensor(other)

        def bw(g, emit):
            emit(self, _unbroadcast(g, self.shape))
            emit(other_t, _unbroadcast(-g, other_t.shape))

        return Tensor._make_output(self.data - other_t.data, (self, other_t), bw, "sub")

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return _ensure_tensor(other).__sub__(self)

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other_t = _ensure_tensor(other)

        def bw(g, emit):
            emit(self, _unbroadcast(g * other_t.data, self.shape))
            emit(other_t, _unbroadcast(g * self.data, other_t.shape))

        return Tensor._make_output(self.data * other_t.data, (self, other_t), bw, "mul")

    __rmul__ = __mul__

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other_t = _ensure_tensor(other)

        def bw(g, emit):
            emit(self, _unbroadcast(g / other_t.data, self.shape))
            emit(
                other_t,
                _unbroadcast(-g * self.data / (other_t.data ** 2), other_t.shape),
            )

        return Tensor._make_output(self.data / other_t.data, (self, other_t), bw, "div")

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return _ensure_tensor(other).__truediv__(self)

    def __pow__(self, power: ArrayLike) -> "Tensor":
        power_t = _ensure_tensor(power)
        out_data = self.data ** power_t.data

        def bw(g, emit):
            # d/dx x^p = p * x^(p-1);  d/dp x^p = x^p * log(x).
            # Compute each side only if that parent tracks gradients:
            # log(x) is NaN for negative x, and that NaN must not leak
            # into a graph where the exponent is a plain constant
            # (e.g. (-2.0) ** 3 is perfectly well defined).
            if self._tracks():
                emit(
                    self,
                    _unbroadcast(
                        g * power_t.data * (self.data ** (power_t.data - 1)),
                        self.shape,
                    ),
                )
            if power_t._tracks():
                emit(
                    power_t,
                    _unbroadcast(g * out_data * np.log(self.data), power_t.shape),
                )

        return Tensor._make_output(out_data, (self, power_t), bw, "pow")

    def __rpow__(self, base: ArrayLike) -> "Tensor":
        return _ensure_tensor(base).__pow__(self)

    def __neg__(self) -> "Tensor":
        def bw(g, emit):
            emit(self, -g)

        return Tensor._make_output(-self.data, (self,), bw, "neg")

    def __pos__(self) -> "Tensor":
        return self.clone()

    def abs(self) -> "Tensor":
        def bw(g, emit):
            # Subgradient at 0 is taken as 0 (NumPy sign convention).
            emit(self, g * np.sign(self.data))

        return Tensor._make_output(np.abs(self.data), (self,), bw, "abs")

    __abs__ = abs

    # =======================================================================
    # Matmul
    # =======================================================================

    def matmul(self, other: ArrayLike) -> "Tensor":
        """Matrix multiplication with NumPy/PyTorch semantics.

        Supports 1-D @ 1-D (dot), 2-D @ 2-D, batched N-D, and the
        1-D promotion rules: a 1-D left operand is treated as a row
        vector and a 1-D right operand as a column vector, with the
        promoted axis removed from the result.
        """
        other_t = _ensure_tensor(other)
        a, b = self.data, other_t.data
        out_data = np.matmul(a, b)

        def bw(g, emit):
            # Promote to at least 2-D exactly as np.matmul does, compute
            # the batched adjoints, then squeeze the promoted axes back.
            a_promoted = a.ndim == 1
            b_promoted = b.ndim == 1
            a2 = a[np.newaxis, :] if a_promoted else a
            b2 = b[:, np.newaxis] if b_promoted else b
            g2 = g
            if a_promoted and b_promoted:
                g2 = g.reshape(1, 1)
            elif a_promoted:
                g2 = g[np.newaxis, :]
            elif b_promoted:
                g2 = g[:, np.newaxis]
            grad_a = np.matmul(g2, np.swapaxes(b2, -1, -2))
            grad_b = np.matmul(np.swapaxes(a2, -1, -2), g2)
            if a_promoted:
                grad_a = grad_a.reshape(a.shape)
            else:
                grad_a = _unbroadcast(grad_a, a.shape)
            if b_promoted:
                grad_b = grad_b.reshape(b.shape)
            else:
                grad_b = _unbroadcast(grad_b, b.shape)
            emit(self, grad_a)
            emit(other_t, grad_b)

        return Tensor._make_output(out_data, (self, other_t), bw, "matmul")

    __matmul__ = matmul

    def __rmatmul__(self, other: ArrayLike) -> "Tensor":
        return _ensure_tensor(other).matmul(self)

    def dot(self, other: ArrayLike) -> "Tensor":
        """Dot product; alias of matmul (1-D/2-D use is the common case)."""
        return self.matmul(other)

    # =======================================================================
    # Shape manipulation
    # =======================================================================

    def reshape(self, *shape: Union[int, Tuple[int, ...]]) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])  # type: ignore[assignment]
        new_shape = tuple(int(s) for s in shape)  # type: ignore[arg-type]
        out_data = self.data.reshape(new_shape)  # NumPy validates / -1

        def bw(g, emit):
            emit(self, g.reshape(self.shape))

        return Tensor._make_output(out_data, (self,), bw, "reshape")

    def view(self, *shape: Union[int, Tuple[int, ...]]) -> "Tensor":
        return self.reshape(*shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        ndim = self.ndim
        start = start_dim + ndim if start_dim < 0 else start_dim
        end = end_dim + ndim if end_dim < 0 else end_dim
        if ndim == 0:
            return self.reshape(1)
        new_shape = (
            self.shape[:start]
            + (int(np.prod(self.shape[start : end + 1], dtype=int)),)
            + self.shape[end + 1 :]
        )
        return self.reshape(new_shape)

    def squeeze(self, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> "Tensor":
        out_data = np.squeeze(self.data, axis=axis)

        def bw(g, emit):
            emit(self, g.reshape(self.shape))

        return Tensor._make_output(out_data, (self,), bw, "squeeze")

    def unsqueeze(self, axis: int) -> "Tensor":
        ax = axis + self.ndim + 1 if axis < 0 else axis
        out_data = np.expand_dims(self.data, ax)

        def bw(g, emit):
            emit(self, np.squeeze(g, axis=ax))

        return Tensor._make_output(out_data, (self,), bw, "unsqueeze")

    def transpose(self, *dims: Union[int, Tuple[int, ...]]) -> "Tensor":
        """Permute axes.

        ``transpose()`` reverses all axes; ``transpose(1, 0)`` /
        ``transpose((1, 0))`` permutes explicitly; ``transpose(0, 1)``
        with exactly two int args on an N-D tensor swaps those two
        axes (PyTorch convention) when that is not already a full
        permutation.
        """
        if len(dims) == 0:
            perm = tuple(reversed(range(self.ndim)))
        elif len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            perm = tuple(int(d) for d in dims[0])  # type: ignore[union-attr]
        elif len(dims) == 2 and self.ndim > 2 and all(isinstance(d, int) for d in dims):
            perm_list = list(range(self.ndim))
            i, j = (d + self.ndim if d < 0 else d for d in dims)  # type: ignore[operator]
            perm_list[i], perm_list[j] = perm_list[j], perm_list[i]  # type: ignore[index]
            perm = tuple(perm_list)
        else:
            perm = tuple(int(d) for d in dims)  # type: ignore[arg-type]
        perm = tuple(d + self.ndim if d < 0 else d for d in perm)
        if sorted(perm) != list(range(self.ndim)):
            raise ValueError(f"invalid permutation {perm} for shape {self.shape}")
        out_data = np.transpose(self.data, perm)
        inv_perm = tuple(np.argsort(perm).tolist())

        def bw(g, emit):
            emit(self, np.transpose(g, inv_perm))

        return Tensor._make_output(out_data, (self,), bw, "transpose")

    def permute(self, *dims: Union[int, Tuple[int, ...]]) -> "Tensor":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            return self.transpose(tuple(dims[0]))  # type: ignore[arg-type]
        return self.transpose(tuple(dims))  # type: ignore[arg-type]

    @property
    def T(self) -> "Tensor":
        """Reverse-axis transpose (for 2-D: the usual matrix transpose)."""
        return self.transpose()

    def swapaxes(self, axis1: int, axis2: int) -> "Tensor":
        perm = list(range(self.ndim))
        i = axis1 + self.ndim if axis1 < 0 else axis1
        j = axis2 + self.ndim if axis2 < 0 else axis2
        perm[i], perm[j] = perm[j], perm[i]
        return self.transpose(tuple(perm))

    def __getitem__(self, index: Any) -> "Tensor":
        """Slicing / indexing with a scatter-add backward.

        Supports ints, slices, Ellipsis, None (newaxis), and integer
        array / list fancy indexing.  Repeated indices in fancy
        indexing accumulate via ``np.add.at`` -- a plain assignment
        would silently drop contributions.
        """
        out_data = self.data[index]

        def bw(g, emit):
            grad = np.zeros_like(self.data, dtype=np.float64)
            # np.add.at handles slices? No -- only array indices.  For
            # basic indexing, direct += is correct and fast; fancy
            # indexing needs add.at for repeated indices.
            if _is_fancy_index(index):
                np.add.at(grad, index, g)
            else:
                grad[index] += g
            emit(self, grad)

        return Tensor._make_output(np.asarray(out_data), (self,), bw, "getitem")

    def split(self, sizes: Sequence[int], axis: int = 0) -> list["Tensor"]:
        """Split into pieces of the given sizes along ``axis``."""
        if sum(sizes) != self.shape[axis]:
            raise ValueError(
                f"split sizes {list(sizes)} do not sum to axis size {self.shape[axis]}"
            )
        pieces, start = [], 0
        for size in sizes:
            sl = [slice(None)] * self.ndim
            sl[axis] = slice(start, start + size)
            pieces.append(self[tuple(sl)])
            start += size
        return pieces

    @staticmethod
    def cat(tensors: Sequence["Tensor"], axis: int = 0) -> "Tensor":
        """Concatenate tensors along an existing axis."""
        tensors = [_ensure_tensor(t) for t in tensors]
        if not tensors:
            raise ValueError("cat() needs at least one tensor")
        ax = axis + tensors[0].ndim if axis < 0 else axis
        out_data = np.concatenate([t.data for t in tensors], axis=ax)
        sizes = [t.shape[ax] for t in tensors]

        def bw(g, emit):
            start = 0
            for t, size in zip(tensors, sizes):
                sl = [slice(None)] * g.ndim
                sl[ax] = slice(start, start + size)
                emit(t, g[tuple(sl)])
                start += size

        return Tensor._make_output(out_data, tuple(tensors), bw, "cat")

    @staticmethod
    def stack(tensors: Sequence["Tensor"], axis: int = 0) -> "Tensor":
        """Stack tensors along a new axis."""
        tensors = [_ensure_tensor(t) for t in tensors]
        if not tensors:
            raise ValueError("stack() needs at least one tensor")
        ax = axis + tensors[0].ndim + 1 if axis < 0 else axis
        out_data = np.stack([t.data for t in tensors], axis=ax)

        def bw(g, emit):
            for i, t in enumerate(tensors):
                sl = [slice(None)] * g.ndim
                sl[ax] = i
                emit(t, g[tuple(sl)])

        return Tensor._make_output(out_data, tuple(tensors), bw, "stack")

    # =======================================================================
    # Reductions
    # =======================================================================

    def sum(
        self,
        axis: Union[int, Tuple[int, ...], None] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        axes = _normalise_axis(axis, self.ndim)
        out_data = self.data.sum(axis=axes, keepdims=keepdims)

        def bw(g, emit):
            gg = g
            if axes is not None and not keepdims:
                shape = list(self.shape)
                for a in axes:
                    shape[a] = 1
                gg = gg.reshape(shape)
            emit(self, np.broadcast_to(gg, self.shape).copy())

        return Tensor._make_output(np.asarray(out_data), (self,), bw, "sum")

    def mean(
        self,
        axis: Union[int, Tuple[int, ...], None] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        axes = _normalise_axis(axis, self.ndim)
        count = self.size if axes is None else int(
            np.prod([self.shape[a] for a in axes], dtype=int)
        )
        out_data = self.data.mean(axis=axes, keepdims=keepdims)

        def bw(g, emit):
            gg = g / count
            if axes is not None and not keepdims:
                shape = list(self.shape)
                for a in axes:
                    shape[a] = 1
                gg = gg.reshape(shape)
            emit(self, np.broadcast_to(gg, self.shape).copy())

        return Tensor._make_output(np.asarray(out_data), (self,), bw, "mean")

    def max(
        self,
        axis: Union[int, Tuple[int, ...], None] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        return self._extreme(axis, keepdims, np.max, "max")

    def min(
        self,
        axis: Union[int, Tuple[int, ...], None] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        return self._extreme(axis, keepdims, np.min, "min")

    def _extreme(self, axis, keepdims, fn, name) -> "Tensor":
        axes = _normalise_axis(axis, self.ndim)
        out_data = fn(self.data, axis=axes, keepdims=keepdims)

        def bw(g, emit):
            # Gradient flows only to positions attaining the extreme;
            # ties split the gradient equally (a valid subgradient and
            # the convention that keeps sum(grad) == sum(g)).
            full = fn(self.data, axis=axes, keepdims=True)
            mask = (self.data == full).astype(np.float64)
            mask = mask / mask.sum(axis=axes, keepdims=True)
            gg = g
            if axes is not None and not keepdims:
                shape = list(self.shape)
                for a in axes:
                    shape[a] = 1
                gg = gg.reshape(shape)
            emit(self, mask * gg)

        return Tensor._make_output(np.asarray(out_data), (self,), bw, name)

    def var(
        self,
        axis: Union[int, Tuple[int, ...], None] = None,
        keepdims: bool = False,
        unbiased: bool = False,
    ) -> "Tensor":
        """Variance.  Built from mean/sub/pow so autograd does the work."""
        axes = _normalise_axis(axis, self.ndim)
        count = self.size if axes is None else int(
            np.prod([self.shape[a] for a in axes], dtype=int)
        )
        if unbiased and count < 2:
            raise ValueError("unbiased variance needs at least 2 elements")
        centred = self - self.mean(axis=axis, keepdims=True)
        denom = count - 1 if unbiased else count
        return (centred * centred).sum(axis=axis, keepdims=keepdims) / denom

    def std(self, axis=None, keepdims: bool = False, unbiased: bool = False) -> "Tensor":
        return self.var(axis=axis, keepdims=keepdims, unbiased=unbiased).sqrt()

    def norm(self) -> "Tensor":
        """Frobenius / L2 norm of the flattened tensor."""
        return (self * self).sum().sqrt()

    # =======================================================================
    # Elementwise unary / activations
    # =======================================================================

    def exp(self) -> "Tensor":
        out_data = np.exp(self.data)

        def bw(g, emit):
            emit(self, g * out_data)

        return Tensor._make_output(out_data, (self,), bw, "exp")

    def log(self) -> "Tensor":
        def bw(g, emit):
            emit(self, g / self.data)

        return Tensor._make_output(np.log(self.data), (self,), bw, "log")

    def sqrt(self) -> "Tensor":
        out_data = np.sqrt(self.data)

        def bw(g, emit):
            emit(self, g / (2.0 * out_data))

        return Tensor._make_output(out_data, (self,), bw, "sqrt")

    def tanh(self) -> "Tensor":
        out_data = np.tanh(self.data)

        def bw(g, emit):
            emit(self, g * (1.0 - out_data ** 2))

        return Tensor._make_output(out_data, (self,), bw, "tanh")

    def sigmoid(self) -> "Tensor":
        # Numerically stable: exp(-|x|) never overflows, and using a
        # single expression avoids np.where evaluating an overflowing
        # branch (and warning) for large |x|.
        x = self.data
        z = np.exp(-np.abs(x))
        out_data = np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))

        def bw(g, emit):
            emit(self, g * out_data * (1.0 - out_data))

        return Tensor._make_output(out_data, (self,), bw, "sigmoid")

    def relu(self) -> "Tensor":
        mask = self.data > 0
        out_data = np.where(mask, self.data, 0.0)

        def bw(g, emit):
            emit(self, g * mask)

        return Tensor._make_output(out_data, (self,), bw, "relu")

    def leaky_relu(self, negative_slope: float = 0.01) -> "Tensor":
        mask = self.data > 0
        out_data = np.where(mask, self.data, negative_slope * self.data)

        def bw(g, emit):
            emit(self, g * np.where(mask, 1.0, negative_slope))

        return Tensor._make_output(out_data, (self,), bw, "leaky_relu")

    def gelu(self) -> "Tensor":
        """Exact (erf) GELU, composed from primitives via math.erf."""
        erf = np.vectorize(math.erf)
        cdf = 0.5 * (1.0 + erf(self.data / math.sqrt(2.0)))
        out_data = self.data * cdf
        pdf = np.exp(-0.5 * self.data ** 2) / math.sqrt(2.0 * math.pi)

        def bw(g, emit):
            emit(self, g * (cdf + self.data * pdf))

        return Tensor._make_output(out_data, (self,), bw, "gelu")

    def silu(self) -> "Tensor":
        """SiLU / swish: x * sigmoid(x), composed from primitives."""
        return self * self.sigmoid()

    def softmax(self, axis: int = -1) -> "Tensor":
        ax = axis + self.ndim if axis < 0 else axis
        # Subtract the max for numerical stability (softmax is
        # shift-invariant, so this changes nothing mathematically).
        shifted = self.data - self.data.max(axis=ax, keepdims=True)
        exp = np.exp(shifted)
        out_data = exp / exp.sum(axis=ax, keepdims=True)

        def bw(g, emit):
            # Jacobian-vector product: s * (g - sum(g * s)).
            dot = (g * out_data).sum(axis=ax, keepdims=True)
            emit(self, out_data * (g - dot))

        return Tensor._make_output(out_data, (self,), bw, "softmax")

    def log_softmax(self, axis: int = -1) -> "Tensor":
        ax = axis + self.ndim if axis < 0 else axis
        shifted = self.data - self.data.max(axis=ax, keepdims=True)
        log_sum_exp = np.log(np.exp(shifted).sum(axis=ax, keepdims=True))
        out_data = shifted - log_sum_exp
        probs = np.exp(out_data)

        def bw(g, emit):
            emit(self, g - probs * g.sum(axis=ax, keepdims=True))

        return Tensor._make_output(out_data, (self,), bw, "log_softmax")

    def clip(self, min_value: Optional[float] = None, max_value: Optional[float] = None) -> "Tensor":
        out_data = np.clip(self.data, min_value, max_value)

        def bw(g, emit):
            mask = np.ones_like(self.data, dtype=bool)
            if min_value is not None:
                mask &= self.data >= min_value
            if max_value is not None:
                mask &= self.data <= max_value
            emit(self, g * mask)

        return Tensor._make_output(out_data, (self,), bw, "clip")

    # =======================================================================
    # Comparisons (non-differentiable; return plain bool Tensors)
    # =======================================================================

    def __eq__(self, other: ArrayLike) -> "Tensor":  # type: ignore[override]
        return Tensor(self.data == _ensure_tensor(other).data)

    def __ne__(self, other: ArrayLike) -> "Tensor":  # type: ignore[override]
        return Tensor(self.data != _ensure_tensor(other).data)

    def __lt__(self, other: ArrayLike) -> "Tensor":
        return Tensor(self.data < _ensure_tensor(other).data)

    def __le__(self, other: ArrayLike) -> "Tensor":
        return Tensor(self.data <= _ensure_tensor(other).data)

    def __gt__(self, other: ArrayLike) -> "Tensor":
        return Tensor(self.data > _ensure_tensor(other).data)

    def __ge__(self, other: ArrayLike) -> "Tensor":
        return Tensor(self.data >= _ensure_tensor(other).data)

    __hash__ = object.__hash__  # type: ignore[assignment]


def _is_fancy_index(index: Any) -> bool:
    """True if ``index`` uses array/list/bool-mask (advanced) indexing."""
    if isinstance(index, (np.ndarray, list)):
        return True
    if isinstance(index, tuple):
        return any(isinstance(i, (np.ndarray, list)) for i in index)
    return False


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def tensor(data: ArrayLike, requires_grad: bool = False, dtype: Optional[Any] = None) -> Tensor:
    """Create a Tensor from array-like data (see :class:`Tensor`)."""
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def _shape_tuple(shape: Shape) -> Tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(s) for s in shape)


def zeros(shape: Shape, requires_grad: bool = False, dtype: Any = np.float64) -> Tensor:
    return Tensor(np.zeros(_shape_tuple(shape), dtype=dtype), requires_grad=requires_grad)


def ones(shape: Shape, requires_grad: bool = False, dtype: Any = np.float64) -> Tensor:
    return Tensor(np.ones(_shape_tuple(shape), dtype=dtype), requires_grad=requires_grad)


def full(shape: Shape, fill_value: float, requires_grad: bool = False, dtype: Any = np.float64) -> Tensor:
    return Tensor(
        np.full(_shape_tuple(shape), fill_value, dtype=dtype),
        requires_grad=requires_grad,
    )


def empty(shape: Shape, requires_grad: bool = False, dtype: Any = np.float64) -> Tensor:
    return Tensor(np.empty(_shape_tuple(shape), dtype=dtype), requires_grad=requires_grad)


def eye(n: int, m: Optional[int] = None, requires_grad: bool = False) -> Tensor:
    return Tensor(np.eye(n, m, dtype=np.float64), requires_grad=requires_grad)


def arange(start: float, stop: Optional[float] = None, step: float = 1.0,
           requires_grad: bool = False) -> Tensor:
    if stop is None:
        start, stop = 0.0, start
    return Tensor(np.arange(start, stop, step, dtype=np.float64), requires_grad=requires_grad)


def linspace(start: float, stop: float, num: int = 50, requires_grad: bool = False) -> Tensor:
    return Tensor(np.linspace(start, stop, num, dtype=np.float64), requires_grad=requires_grad)


def rand(shape: Shape, requires_grad: bool = False,
         rng: Optional[np.random.Generator] = None) -> Tensor:
    """Uniform [0, 1) samples."""
    gen = rng if rng is not None else np.random.default_rng()
    return Tensor(gen.random(_shape_tuple(shape)), requires_grad=requires_grad)


def randn(shape: Shape, requires_grad: bool = False,
          rng: Optional[np.random.Generator] = None) -> Tensor:
    """Standard-normal samples."""
    gen = rng if rng is not None else np.random.default_rng()
    return Tensor(gen.standard_normal(_shape_tuple(shape)), requires_grad=requires_grad)


def randint(low: int, high: int, shape: Shape,
            rng: Optional[np.random.Generator] = None) -> Tensor:
    """Uniform integers in [low, high); never requires grad."""
    gen = rng if rng is not None else np.random.default_rng()
    return Tensor(gen.integers(low, high, size=_shape_tuple(shape)))
