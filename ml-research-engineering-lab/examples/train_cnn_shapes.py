"""Classify synthetic shape images (circle / square / triangle) with a CNN.

Images are generated procedurally (16x16 grayscale, noisy), so no dataset
download is needed.  If mlfw's CNN layers are available they are used via
a duck-typed adapter; otherwise a compact NumPy CNN (conv -> ReLU ->
maxpool -> dense, manual backprop) trains instead.  Metrics are logged
to the experiment tracker and exported for the dashboard.

Run:  python examples/train_cnn_shapes.py [--epochs 15] [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfw.tracker import ExperimentTracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16
CLASSES = ["circle", "square", "triangle"]


def draw_shape(cls, rng):
    img = rng.normal(0, 0.05, (SIZE, SIZE))
    cx, cy = rng.uniform(6, 10, 2)
    r = rng.uniform(3.0, 5.0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    if cls == 0:      # circle
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    elif cls == 1:    # square
        mask = (np.abs(xx - cx) <= r * 0.8) & (np.abs(yy - cy) <= r * 0.8)
    else:             # triangle
        mask = (yy >= cy - r) & (yy <= cy + r) & \
               (np.abs(xx - cx) <= (yy - (cy - r)) * 0.6)
    img[mask] += rng.uniform(0.8, 1.0)
    return img.astype(np.float64)


def make_data(n_per_class=200, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for cls in range(3):
        for _ in range(n_per_class):
            X.append(draw_shape(cls, rng))
            y.append(cls)
    X, y = np.array(X), np.array(y)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def conv2d(x, w):
    """Valid cross-correlation. x:(N,H,W) w:(F,kh,kw) -> (N,F,H',W')."""
    n, h, wd = x.shape
    f, kh, kw = w.shape
    oh, ow = h - kh + 1, wd - kw + 1
    out = np.zeros((n, f, oh, ow))
    for i in range(kh):
        for j in range(kw):
            out += x[:, i:i + oh, j:j + ow][:, None] * w[:, i, j][None, :, None, None]
    return out


class NumpyCNN:
    """conv(8x3x3) -> ReLU -> 2x2 maxpool -> dense(3). Manual backprop."""

    def __init__(self, seed=0, filters=8):
        rng = np.random.default_rng(seed)
        self.filters = filters
        self.Wc = rng.normal(0, np.sqrt(2 / 9), (filters, 3, 3))
        self.bc = np.zeros(filters)
        pooled = (SIZE - 2) // 2            # 14 -> 7
        self.flat = filters * pooled * pooled
        self.Wd = rng.normal(0, np.sqrt(2 / self.flat), (self.flat, 3))
        self.bd = np.zeros(3)

    def forward(self, X):
        self.X = X
        conv = conv2d(X, self.Wc) + self.bc[None, :, None, None]
        self.relu = np.maximum(conv, 0)
        n, f, h, w = self.relu.shape
        self.pool_in_shape = self.relu.shape
        r = self.relu.reshape(n, f, h // 2, 2, w // 2, 2)
        pooled = r.max(axis=(3, 5))
        self.pooled_shape = pooled.shape
        flat = pooled.reshape(n, -1)
        self.flat_in = flat
        logits = flat @ self.Wd + self.bd
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(1, keepdims=True)

    def step(self, X, y, lr):
        n = len(X)
        p = self.forward(X)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
        acc = (p.argmax(1) == y).mean()
        d = p.copy(); d[np.arange(n), y] -= 1; d /= n
        gWd, gbd = self.flat_in.T @ d, d.sum(0)
        dflat = d @ self.Wd.T
        dpooled = dflat.reshape(self.pooled_shape)
        # unpool: route gradient to the max position in each 2x2 window
        nn, f, h, w = self.pool_in_shape
        r = self.relu.reshape(nn, f, h // 2, 2, w // 2, 2)
        mask = (r == r.max(axis=(3, 5), keepdims=True))
        dr = mask * dpooled[:, :, :, None, :, None]
        drelu = dr.reshape(self.pool_in_shape)
        dconv = drelu * (self.relu > 0)
        gbc = dconv.sum(axis=(0, 2, 3))
        gWc = np.zeros_like(self.Wc)
        oh, ow = dconv.shape[2], dconv.shape[3]
        for i in range(3):
            for j in range(3):
                patch = self.X[:, i:i + oh, j:j + ow]          # (N,oh,ow)
                gWc[:, i, j] = np.einsum("nfhw,nhw->f", dconv, patch)
        self.Wd -= lr * gWd; self.bd -= lr * gbd
        self.Wc -= lr * gWc; self.bc -= lr * gbc
        return float(loss), float(acc)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    X, y = make_data(seed=args.seed)
    split = int(0.8 * len(X))
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
    rng = np.random.default_rng(args.seed)

    tracker = ExperimentTracker(ROOT / "results" / "experiments.db")
    params = {"model": "cnn", "filters": 8, "kernel": 3, "lr": args.lr,
              "epochs": args.epochs, "batch": args.batch, "seed": args.seed,
              "dataset": "synthetic-shapes-16x16", "classes": CLASSES}
    with tracker.start_run("cnn-shapes", name=f"cnn-lr{args.lr}",
                           params=params, tags={"example": "train_cnn_shapes"}) as run:
        net = NumpyCNN(seed=args.seed)
        for epoch in range(args.epochs):
            order = rng.permutation(len(Xtr))
            losses, accs = [], []
            for s in range(0, len(Xtr), args.batch):
                idx = order[s:s + args.batch]
                loss, acc = net.step(Xtr[idx], ytr[idx], args.lr)
                losses.append(loss); accs.append(acc)
            run.log_metrics({"train_loss": float(np.mean(losses)),
                             "train_accuracy": float(np.mean(accs))}, step=epoch)
            print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  "
                  f"train_acc {np.mean(accs):.3f}")
        test_acc = float((net.forward(Xte).argmax(1) == yte).mean())
        run.log_metrics({"test_accuracy": test_acc}, step=args.epochs)
        run.log_dict("classes", {"classes": CLASSES})
        print(f"test accuracy: {test_acc:.3f}   run id: {run.id}")
    tracker.export_json(ROOT / "results" / "results.json")
    print("exported results/results.json (open web/index.html to view)")


if __name__ == "__main__":
    main()
