"""Classical ML demo: logistic regression vs k-NN vs decision tree.

Trains three classical models on a synthetic Gaussian-blobs dataset,
logs each as its own tracked run in one experiment, then prints the
tracker's comparison table and leaderboard -- the intended workflow for
comparing models with mlfw.tracker.

Uses mlfw's classical models when present (duck-typed fit/predict);
otherwise small NumPy implementations below keep the example runnable.

Run:  python examples/classical_demo.py [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfw.tracker import ExperimentTracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make_blobs(n=450, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 4.0]])
    X = np.vstack([rng.normal(c, 0.9, (n // 3, 2)) for c in centers])
    y = np.repeat(np.arange(3), n // 3)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


# --- fallback models (used only if mlfw.classical is absent) -------------
class LogisticRegression:
    def __init__(self, lr=0.1, epochs=300):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        n, d = X.shape
        k = y.max() + 1
        self.W = np.zeros((d, k)); self.b = np.zeros(k)
        Y = np.eye(k)[y]
        for _ in range(self.epochs):
            logits = X @ self.W + self.b
            logits -= logits.max(1, keepdims=True)
            e = np.exp(logits); p = e / e.sum(1, keepdims=True)
            g = (p - Y) / n
            self.W -= self.lr * (X.T @ g); self.b -= self.lr * g.sum(0)
        return self

    def predict(self, X):
        return (X @ self.W + self.b).argmax(1)


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        dists = ((X[:, None] - self.X[None]) ** 2).sum(-1)
        nn = np.argsort(dists, axis=1)[:, :self.k]
        return np.array([np.bincount(self.y[row], minlength=3).argmax()
                         for row in nn])


class DecisionTree:
    """Small CART tree (Gini), max_depth-limited."""

    def __init__(self, max_depth=4, min_samples=5):
        self.max_depth, self.min_samples = max_depth, min_samples

    def fit(self, X, y, depth=0):
        self.label = np.bincount(y).argmax()
        if depth >= self.max_depth or len(y) < 2 * self.min_samples \
                or len(np.unique(y)) == 1:
            self.leaf = True
            return self
        best = None
        for feat in range(X.shape[1]):
            for thr in np.quantile(X[:, feat], [0.25, 0.5, 0.75]):
                left = X[:, feat] <= thr
                if left.sum() < self.min_samples or (~left).sum() < self.min_samples:
                    continue
                def gini(labels):
                    p = np.bincount(labels, minlength=3) / len(labels)
                    return 1 - (p ** 2).sum()
                score = (left.mean() * gini(y[left])
                         + (~left).mean() * gini(y[~left]))
                if best is None or score < best[0]:
                    best = (score, feat, thr, left)
        if best is None:
            self.leaf = True
            return self
        _, self.feat, self.thr, left = best
        self.leaf = False
        self.left = DecisionTree(self.max_depth, self.min_samples).fit(
            X[left], y[left], depth + 1)
        self.right = DecisionTree(self.max_depth, self.min_samples).fit(
            X[~left], y[~left], depth + 1)
        return self

    def predict(self, X):
        if getattr(self, "leaf", True):
            return np.full(len(X), self.label)
        out = np.empty(len(X), dtype=int)
        left = X[:, self.feat] <= self.thr
        if left.any():
            out[left] = self.left.predict(X[left])
        if (~left).any():
            out[~left] = self.right.predict(X[~left])
        return out


def framework_models():
    """mlfw classical models if available, else the fallbacks above."""
    try:
        from mlfw.classical import (  # type: ignore
            DecisionTreeClassifier, KNeighborsClassifier, LogisticRegression)
        return [("logistic-regression", LogisticRegression(),
                 {"model": "logistic_regression", "source": "mlfw.classical"}),
                ("knn-k5", KNeighborsClassifier(n_neighbors=5),
                 {"model": "knn", "k": 5, "source": "mlfw.classical"}),
                ("decision-tree", DecisionTreeClassifier(max_depth=4),
                 {"model": "decision_tree", "max_depth": 4,
                  "source": "mlfw.classical"})]
    except Exception:
        return [("logistic-regression", LogisticRegression(),
                 {"model": "logistic_regression", "lr": 0.1, "epochs": 300}),
                ("knn-k5", KNN(k=5), {"model": "knn", "k": 5}),
                ("decision-tree", DecisionTree(max_depth=4),
                 {"model": "decision_tree", "max_depth": 4})]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y = make_blobs(seed=args.seed)
    split = int(0.8 * len(X))
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    tracker = ExperimentTracker(ROOT / "results" / "experiments.db")
    run_ids = []
    for name, model, params in framework_models():
        params = {**params, "dataset": "gaussian-blobs", "seed": args.seed}
        with tracker.start_run("classical-blobs", name=name, params=params,
                               tags={"example": "classical_demo"}) as run:
            model.fit(Xtr, ytr)
            train_acc = float((np.asarray(model.predict(Xtr)) == ytr).mean())
            test_acc = float((np.asarray(model.predict(Xte)) == yte).mean())
            run.log_metrics({"train_accuracy": train_acc,
                             "test_accuracy": test_acc})
            run_ids.append(run.id)
            print(f"{name:<22} train {train_acc:.3f}  test {test_acc:.3f}")

    print("\nleaderboard (test_accuracy):")
    for rank, run in enumerate(
            tracker.leaderboard("classical-blobs", "test_accuracy"), 1):
        print(f"  {rank}. {run['name']:<22} {run['metrics']['test_accuracy']:.3f}")
    cmp = tracker.compare_runs(run_ids)
    print("params that differ across models:", ", ".join(cmp["param_diffs"]))
    tracker.export_json(ROOT / "results" / "results.json")
    print("exported results/results.json (open web/index.html to view)")


if __name__ == "__main__":
    main()
