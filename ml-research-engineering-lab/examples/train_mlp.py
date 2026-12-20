"""Train an MLP on a synthetic 2-D classification problem, tracked.

Uses mlfw's neural-network modules when they are present; otherwise falls
back to a small self-contained NumPy MLP so the example always runs.
Every epoch's loss/accuracy is logged to the experiment tracker and the
full history is exported to ``results/results.json`` for the dashboard.

Run:  python examples/train_mlp.py [--epochs 60] [--lr 0.05] [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfw.tracker import ExperimentTracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make_data(n=600, seed=0):
    """Two interleaving half-moons (classic non-linear toy problem)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n // 2)
    x1 = np.c_[np.cos(t), np.sin(t)]
    x2 = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([x1, x2]) + rng.normal(0, 0.08, (n, 2))
    y = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    idx = rng.permutation(n)
    return X[idx], y[idx]


class NumpyMLP:
    """Minimal 2-layer MLP (tanh hidden, softmax output, full-batch GD)."""

    def __init__(self, in_dim, hidden, classes, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, classes))
        self.b2 = np.zeros(classes)

    def forward(self, X):
        self.h = np.tanh(X @ self.W1 + self.b1)
        logits = self.h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def step(self, X, y, lr):
        n = len(X)
        p = self.forward(X)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
        acc = (p.argmax(1) == y).mean()
        d = p.copy()
        d[np.arange(n), y] -= 1
        d /= n
        gW2, gb2 = self.h.T @ d, d.sum(0)
        dh = (d @ self.W2.T) * (1 - self.h ** 2)
        self.W2 -= lr * gW2
        self.b2 -= lr * gb2
        self.W1 -= lr * (X.T @ dh)
        self.b1 -= lr * dh.sum(0)
        return float(loss), float(acc)


def try_framework_mlp(hidden, lr, seed):
    """Return an mlfw MLP if the nn modules exist, else None.

    Kept deliberately defensive: this example must run whether or not the
    framework's nn part has landed yet, and its API is duck-typed here.
    """
    try:
        from mlfw.nn import MLP  # type: ignore
        return MLP([2, hidden, 2], lr=lr, seed=seed)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y = make_data(seed=args.seed)
    split = int(0.8 * len(X))
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    tracker = ExperimentTracker(ROOT / "results" / "experiments.db")
    params = {"model": "mlp", "hidden": args.hidden, "lr": args.lr,
              "epochs": args.epochs, "seed": args.seed, "dataset": "moons"}
    with tracker.start_run("mlp-moons", name=f"mlp-h{args.hidden}-lr{args.lr}",
                           params=params, tags={"example": "train_mlp"}) as run:
        model = try_framework_mlp(args.hidden, args.lr, args.seed)
        if model is not None and hasattr(model, "fit"):
            history = model.fit(Xtr, ytr, epochs=args.epochs) or {}
            losses = history.get("loss", [])
            for epoch, loss in enumerate(losses):
                run.log_metric("train_loss", float(loss), step=epoch)
            pred = np.asarray(model.predict(Xte)).ravel().astype(int)
            test_acc = float((pred == yte).mean())
            run.log_metrics({"test_accuracy": test_acc}, step=args.epochs)
        else:
            net = NumpyMLP(2, args.hidden, 2, seed=args.seed)
            for epoch in range(args.epochs):
                loss, acc = net.step(Xtr, ytr, args.lr)
                run.log_metrics({"train_loss": loss, "train_accuracy": acc},
                                step=epoch)
                if epoch % 20 == 0 or epoch == args.epochs - 1:
                    print(f"epoch {epoch:3d}  loss {loss:.4f}  train_acc {acc:.3f}")
            test_acc = float((net.forward(Xte).argmax(1) == yte).mean())
            run.log_metrics({"test_accuracy": test_acc}, step=args.epochs)
            run.log_dict("weights_summary",
                         {"W1_shape": list(net.W1.shape),
                          "W2_shape": list(net.W2.shape)})
        print(f"test accuracy: {test_acc:.3f}   run id: {run.id}")
    tracker.export_json(ROOT / "results" / "results.json")
    print("exported results/results.json (open web/index.html to view)")


if __name__ == "__main__":
    main()
