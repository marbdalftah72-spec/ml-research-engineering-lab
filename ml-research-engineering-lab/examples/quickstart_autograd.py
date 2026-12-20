"""60-second autograd demo: fit y = 3x + 2 by gradient descent.

Run: python examples/quickstart_autograd.py
No downloads, no tracker database — just the Tensor engine.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfw.tensor import Tensor

def fit(steps=200, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 1)); y = 3 * x + 2 + rng.normal(scale=0.05, size=(64, 1))
    w = Tensor(np.zeros((1, 1)), requires_grad=True)
    b = Tensor(np.zeros((1,)), requires_grad=True)
    losses = []
    for _ in range(steps):
        pred = Tensor(x) @ w + b
        diff = pred - Tensor(y)
        loss = (diff * diff).mean()
        losses.append(float(loss.data))
        loss.backward()
        with np.errstate(all="ignore"):
            w.data -= lr * w.grad.data; b.data -= lr * b.grad.data
        w.grad = None; b.grad = None
    return float(w.data[0,0]), float(b.data[0]), losses

if __name__ == "__main__":
    w, b, losses = fit()
    print(f"initial loss: {losses[0]:.4f}")
    print(f"final loss:   {losses[-1]:.4f}")
    print(f"learned: y = {w:.3f}x + {b:.3f}  (true: y = 3.000x + 2.000)")
    assert losses[-1] < losses[0] and abs(w-3) < 0.1 and abs(b-2) < 0.1
