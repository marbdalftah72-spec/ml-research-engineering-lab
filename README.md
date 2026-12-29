# Ml Research Engineering Lab

[![CI](https://github.com/marbdalftah72-spec/ml-research-engineering-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/marbdalftah72-spec/ml-research-engineering-lab/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.x-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Status](https://img.shields.io/badge/status-active-brightgreen)

Machine-learning research and engineering lab built with NumPy and the standard library.

Built by **Ammar Abdelfattah** — AI Engineer, Egypt. [LinkedIn](https://www.linkedin.com/in/ammar-abdelfattah-ai/) · [GitHub](https://github.com/marbdalftah72-spec)

---

# mlfw — a from-scratch machine-learning framework in Python + NumPy

**mlfw** is an educational, dependency-light ML framework built from first
principles: an autograd tensor engine, neural-network layers, CNNs, RNNs,
a Transformer, classical ML, NLP, computer-vision utilities, training
infrastructure, hyper-parameter search, model serialization — and an
SQLite experiment tracker with a bilingual (Arabic RTL / English) web
dashboard.

Everything runs on **NumPy only** (the tracker and dashboard use just the
Python standard library / plain HTML+JS). No PyTorch, no scikit-learn —
every gradient, split criterion and attention score is computed in this
codebase, which makes it ideal for learning *how* the pieces work and for
reading a complete implementation end to end.

> **Honesty note on numbers:** every metric quoted in this README was
> measured by actually running the code in this repository (commands are
> given so you can reproduce them). Sections marked *placeholder* are
> intentionally left blank rather than filled with invented benchmarks.

---

## Table of contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Module guide](#module-guide)
4. [Experiment tracking](#experiment-tracking)
5. [Web dashboard](#web-dashboard)
6. [Examples](#examples)
7. [Measured example results](#measured-example-results)
8. [Benchmarks](#benchmarks)
9. [Testing](#testing)
10. [Design decisions & limitations](#design-decisions--limitations)
11. [Roadmap](#roadmap)

---

## Quick start

Requirements: Python ≥ 3.10 and NumPy.

```bash
git clone https://github.com/marbdalftah72-spec/ml-research-engineering-lab.git
cd ml-research-engineering-lab
pip install -r requirements.txt   # NumPy is the only dependency

# 60-second autograd demo (fits y = 3x + 2, no downloads)
python examples/quickstart_autograd.py
# initial loss: 12.2955 -> final loss: 0.0024
# learned: y = 2.991x + 2.004  (true: y = 3.000x + 2.000)

# 1) train something (each example logs to the tracker + exports JSON)
python examples/train_mlp.py
python examples/train_cnn_shapes.py
python examples/classical_demo.py

# 2) inspect the tracked runs from the CLI
python -m mlfw.tracker --db results/experiments.db list
python -m mlfw.tracker --db results/experiments.db best classical-blobs test_accuracy

# 3) open the dashboard (Arabic RTL by default, English toggle)
python -m http.server 8000
# then visit http://localhost:8000/web/
```

Run the tests (unittest style; they also run under pytest if installed):

```bash
python -m unittest discover -s tests -v
# or a single file:
python -m unittest tests.test_tracker -v
```

---

## Architecture

```
                        ┌────────────────────────────────────────────┐
   examples/            │  train_mlp · train_cnn_shapes · classical  │
                        └───────────────┬────────────────────────────┘
                                        │ log params / metrics / artifacts
                        ┌───────────────▼────────────────────────────┐
   mlfw/tracker.py      │  ExperimentTracker (SQLite)                │
                        │  experiments · runs · params · metrics     │
                        │  tags · artifacts (SHA-256)                │
                        └───────┬───────────────────────┬────────────┘
                                │ export_json           │ CLI
                        ┌───────▼──────────────┐  ┌─────▼──────────────┐
   web/index.html       │  dashboard (AR/EN)   │  │ list/show/compare  │
                        │  loss curves, bars,  │  │ best/export        │
                        │  run table, compare  │  └────────────────────┘
                        └──────────────────────┘

   model code (all NumPy, gradients by hand / autograd):
   ┌──────────┐  ┌────────────┐  ┌──────────┐  ┌────────────────────┐
   │ tensor.py│─▶│ layers.py  │─▶│ losses.py│  │ optim.py           │
   │ autograd │  │ Linear/Conv│  │ CE/MSE/… │  │ SGD/Adam/AdamW/…   │
   └──────────┘  │ BN/LN/Attn │  └──────────┘  │ schedulers.py      │
                 └─────┬──────┘                └────────────────────┘
        ┌──────────────┼───────────────┬────────────────┐
   ┌────▼───┐    ┌─────▼────┐    ┌─────▼──────┐    ┌────▼───────┐
   │ cnn.py │    │ rnn.py   │    │transformer │    │ trainer.py │
   │ ResNet │    │ LSTM/GRU │    │  seq2seq   │    │ callbacks  │
   └────────┘    └──────────┘    └────────────┘    └────────────┘

   classical & data:  classical.py · data.py · validation.py · search.py
   metrics:           metrics.py
   NLP:               nlp.py   (Arabic-aware tokenization, BPE, TF-IDF,
                                embeddings, n-gram LM, attention)
   CV:                cv.py    (resize/rotate/filters/edges/…)
   persistence:       serialize.py (params, checkpoints, artifacts)
```

Data flow for a typical experiment: a training script builds a model from
`layers`/`cnn`/`rnn`/`transformer` (or a `classical` estimator), trains it
(directly or via `trainer.Trainer`), and logs params, per-epoch metrics
and artifacts through `tracker`. The tracker persists everything in
`results/experiments.db`, exports `results/results.json`, and the static
dashboard renders that JSON — no server-side code anywhere.

---

## Project structure

```
mlfw/        framework: tensor (autograd), layers, cnn, rnn, transformer,
             classical, nlp, cv, data, metrics, optim, tracker, ...
examples/    quickstart_autograd · train_mlp · train_cnn_shapes · classical_demo
tests/       511 unittest tests across 9 files
web/         bilingual (Arabic RTL / English) experiment dashboard, static
.github/     CI: Python 3.10/3.11/3.12, quickstart + full test suite
```

## Module guide

| Module | What it provides |
|---|---|
| `mlfw/tensor.py` | Reverse-mode autograd `Tensor` (broadcasting, matmul, reductions, `no_grad`, grad-mode toggles) |
| `mlfw/layers.py` | `Linear`, `Conv2D`, pooling, `BatchNorm`, `LayerNorm`, activations, `Embedding`, `Sequential`, … |
| `mlfw/losses.py` | MSE / MAE / Huber / BCE (+logits) / CrossEntropy / Hinge, functional + class forms |
| `mlfw/optim.py` | SGD, Adam, AdamW, RMSProp, AdaGrad, gradient clipping |
| `mlfw/schedulers.py` | LR schedules (step / cosine / warmup-style policies) |
| `mlfw/cnn.py` | `Conv2D` blocks, residual blocks, `SmallResNet`, im2col/col2im |
| `mlfw/rnn.py` | RNN / LSTM / GRU cells + sequence models, `SequenceClassifier` |
| `mlfw/transformer.py` | Multi-head attention, encoder/decoder blocks, `TransformerSeq2Seq`, `TransformerClassifier` |
| `mlfw/trainer.py` | `Trainer` loop with callbacks (history, early stopping, checkpoint, LR-on-plateau) |
| `mlfw/classical.py` | Trees, random forest, gradient boosting, linear/logistic regression, SVM, k-NN, Naive Bayes, PCA, KMeans, GMM, scalers, toy datasets |
| `mlfw/data.py` | Synthetic datasets (blobs/moons/circles/spiral/XOR), scalers, encoders, `DataLoader` |
| `mlfw/validation.py` | train/test split, KFold / StratifiedKFold / ShuffleSplit, `cross_val_score` |
| `mlfw/search.py` | `GridSearchCV`, `RandomizedSearchCV`, `ParameterGrid/Sampler`, `EarlyStopping` |
| `mlfw/metrics.py` | Accuracy, precision/recall/F1, confusion matrix, ROC-AUC, log-loss, regression metrics, reports |
| `mlfw/nlp.py` | Arabic normalization, word/char/BPE tokenizers, Count/TF-IDF vectorizers, co-occurrence embeddings, n-gram LM, attention helpers |
| `mlfw/cv.py` | Grayscale, resize, crop, rotate/translate, brightness/contrast, filters, edge detection, … |
| `mlfw/serialize.py` | Save/load params, models and checkpoints with metadata + version checks |
| `mlfw/tracker.py` | **Experiment tracking** — see below |

---

## Experiment tracking

`mlfw/tracker.py` is a small MLflow-style tracker backed by SQLite
(standard library only). It records, per run: **params** (immutable per
key — re-logging a different value raises `ParamConflictError`),
**metrics** as step series, **tags**, **artifacts** (copied into
`results/artifacts/<run_id>/` with size + SHA-256), status
(`running/finished/failed/killed`), timestamps and duration.

```python
from mlfw.tracker import ExperimentTracker

tracker = ExperimentTracker("results/experiments.db")

with tracker.start_run("mlp-moons", name="mlp-h32",
                       params={"hidden": 32, "lr": 0.5},
                       tags={"example": "train_mlp"}) as run:
    for epoch in range(60):
        loss, acc = train_one_epoch(...)
        run.log_metrics({"train_loss": loss, "train_accuracy": acc}, step=epoch)
    run.log_metrics({"test_accuracy": 0.89}, step=60)
    run.log_dict("weights_summary", {"W1_shape": [2, 32]})
# clean exit -> status "finished"; exception -> "failed" (and re-raised)

tracker.list_runs(experiment="mlp-moons")
tracker.leaderboard("classical-blobs", "test_accuracy")     # best first
tracker.best_run("mlp-moons", "train_loss", maximize=False)
tracker.compare_runs([run_a_id, run_b_id])   # param diffs + metric deltas
tracker.metric_history(run_id, "train_loss") # full step series
tracker.export_json("results/results.json")  # what the dashboard reads
```

CLI:

```bash
python -m mlfw.tracker --db results/experiments.db list [--experiment X] [--status finished]
python -m mlfw.tracker --db results/experiments.db show <run_id> [--series]
python -m mlfw.tracker --db results/experiments.db compare <id1> <id2> [...]
python -m mlfw.tracker --db results/experiments.db best <experiment> <metric> [--min]
python -m mlfw.tracker --db results/experiments.db export results/results.json
```

Notes & guarantees:

- Metric values must be finite numbers — NaN/inf/bool/text are rejected,
  and `log_metrics` validates the whole batch before writing anything.
- A run's "latest" metric value is the one at the **highest step**, not
  the last inserted, so out-of-order logging cannot corrupt summaries.
- Artifact names must be plain file names (path traversal is rejected).
- `ExperimentTracker(":memory:")` works for tests/ephemeral use.
- The tracker is thread-safe within a process (a re-entrant lock guards
  the SQLite connection).

---

## Web dashboard

`web/index.html` is a single static page (no build step, no CDN, works
offline):

- **Arabic RTL by default** with an English toggle (full i18n of all
  labels; `dir` flips between `rtl`/`ltr`).
- Loads `../results/results.json` automatically when served over HTTP
  (e.g. `python -m http.server` from the project root), or a JSON file
  you pick manually with the file input.
- If no results file is reachable (for example opened directly as a
  `file://` page), it shows **clearly labelled demo data** with a warning
  banner — demo numbers are never presented as real results.
- Views: summary cards (runs / experiments / finished / best test
  accuracy), a filterable runs table (params + latest metrics + status),
  training-loss curves per run, a test-accuracy bar chart, and a
  two-run comparison table with differing rows highlighted.
- Charts are hand-drawn on `<canvas>`; all data is HTML-escaped before
  rendering.

---

## Examples

All examples are self-contained, generate their own synthetic data (no
downloads), log to the tracker, and export `results/results.json`.
Where a framework module provides the model they use it; the MLP/CNN
examples also carry a compact NumPy fallback so they run standalone.

| Example | Problem | Model | Command |
|---|---|---|---|
| `examples/quickstart_autograd.py` | linear regression y=3x+2 | autograd `Tensor` gradient descent | `python examples/quickstart_autograd.py` |
| `examples/train_mlp.py` | two-moons classification | 2-layer MLP (tanh + softmax) | `python examples/train_mlp.py [--epochs 60] [--lr 0.5] [--hidden 32]` |
| `examples/train_cnn_shapes.py` | circle/square/triangle 16×16 images | CNN: conv→ReLU→maxpool→dense, manual backprop | `python examples/train_cnn_shapes.py [--epochs 15] [--lr 0.05]` |
| `examples/classical_demo.py` | Gaussian blobs, 3 classes | logistic regression vs k-NN vs decision tree (`mlfw.classical`), compared via tracker leaderboard | `python examples/classical_demo.py` |

---

## Measured example results

Measured by running the three examples with default settings
(seed 0) on the development machine; your numbers should match exactly
for the same seed/NumPy version, since data generation is seeded.

| Run | Experiment | Test accuracy | Train accuracy | Final train loss |
|---|---|---|---|---|
| `mlp-h32-lr0.5` | `mlp-moons` | 0.892 | 0.919 | 0.190 |
| `cnn-lr0.05` | `cnn-shapes` | 0.858 | 0.793 | 0.480 |
| `logistic-regression` | `classical-blobs` | 0.978 | 0.958 | — |
| `knn-k5` | `classical-blobs` | 0.978 | 0.956 | — |
| `decision-tree` | `classical-blobs` | 0.989 | 0.975 | — |

These runs are stored in `results/experiments.db` and exported to
`results/results.json`, so the dashboard shows real data out of the box.
Re-running an example appends new runs (history is kept, like a real
tracker); delete `results/experiments.db` to start clean.

An NLP benchmark measured by `mlfw.nlp.run_benchmark` is stored in
`results/nlp_benchmark.json` (it self-describes as `"label": "measured"`
with its corpus/seed details).

---

## Benchmarks

All numbers below were measured by running this code. Every dataset is
synthetic/generated in-process and labelled as such in its JSON file —
these are study benchmarks, not real-world performance claims.

| Area | Measured result | Source |
|---|---|---|
| Test suite | 511 tests passing (re-verified 2026-12-20, incl. quickstart example test) (`python3 -m unittest discover -s tests`) | tests/ |
| Classical ML (synthetic, seed 42) | SVM RBF moons 0.972 / circles 1.000; random forest moons 0.956; gradient boosting nonlinear R² 0.963; linear models fail on circles/XOR as expected (0.48–0.76) | results/classical_benchmark.json |
| Computer vision (1,500 generated 32×32 shapes) | HOG+MLP test accuracy 1.0000; TinyCNN 0.9733 | results/cv_benchmark.json |
| NLP (300 generated sentences + 24 Arabic) | perplexity unigram 28.88 → bigram 5.39 → trigram 4.06; scientist↔researcher cosine 0.763 | results/nlp_benchmark.json |
| LSTM (synthetic sign-of-sum) | held-out accuracy 0.973 | tests/test_architectures.py |
| Examples | MLP moons 0.892; CNN shapes 0.858; logistic/kNN 0.978; tree 0.989 | results/results.json |

## Testing

```bash
python -m unittest discover -s tests -v     # everything
python -m unittest tests.test_tracker -v    # tracker only (48 tests)
```

The tracker suite covers: experiment/run lifecycle (including
context-manager failure marking), param immutability, metric validation
and step semantics, tags, artifacts (copying, hashing, traversal
rejection, overwrite), filtering/search, comparison diffs and deltas,
leaderboards, JSON export shape, the CLI, persistence across reopen, and
the `:memory:` database. Other suites cover the tensor engine, layers/
optimizers, training, NLP and CV modules.

---

## Design decisions & limitations

- **NumPy only, CPU only.** Clarity over speed; no GPU, no distributed
  training, no mixed precision.
- **Educational scope.** APIs mirror familiar libraries (PyTorch /
  scikit-learn / MLflow shapes) so concepts transfer, but this is not a
  drop-in replacement for them.
- **Tracker scope.** Single-file SQLite, single-process writer
  assumption (thread-safe in-process). No remote server, auth, or
  model registry — by design; `export_json` is the integration point.
- **Dashboard scope.** Read-only static page; it renders the exported
  JSON and never writes back.
- **Synthetic data in examples.** Deliberate: zero downloads, fully
  reproducible, and the learning signal (loss curves, comparisons) is
  visible immediately.

## Roadmap

- [ ] Fill the benchmark table with measured throughput numbers
- [ ] Gradient-check harness reporting max error per layer
- [ ] ONNX-style export for the MLP/CNN examples
- [ ] Dashboard: metric picker for arbitrary series, run deletion
- [ ] Tracker: optional CSV export and run-name search in the CLI

---

*Built as part of a multi-project engineering portfolio. The tracker,
dashboard, examples and this README are the "experiment tracking +
docs" layer of the framework; model modules live alongside them in
`mlfw/`.*


---

## 🖼️ Project Snapshot

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:41295a,100:2F0743&height=160&section=header&text=ML%20Research%20Lab&fontSize=38&fontColor=ffffff&animation=fadeIn" alt="ML Research Engineering Lab cover" width="100%" />

<a href="https://github.com/marbdalftah72-spec/ml-research-engineering-lab"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=ml-research-engineering-lab&theme=tokyonight&hide_border=true" alt="ML Research Engineering Lab card" /></a>

**[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/)**

</div>
