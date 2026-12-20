"""Evaluation metrics for classification and regression (NumPy only).

All functions accept array-likes, validate shapes, and follow scikit-learn
conventions where practical (``average``, ``zero_division``, ``labels``).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "accuracy_score", "balanced_accuracy_score", "precision_score",
    "recall_score", "f1_score", "precision_recall_fscore_support",
    "confusion_matrix", "roc_auc_score", "roc_curve",
    "precision_recall_curve", "log_loss", "classification_report",
    "matthews_corrcoef", "cohen_kappa_score",
    "mean_absolute_error", "mean_squared_error", "root_mean_squared_error",
    "r2_score", "mean_absolute_percentage_error", "median_absolute_error",
    "explained_variance_score", "max_error",
]


def _check_pair(y_true, y_pred):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"length mismatch: {yt.shape[0]} vs {yp.shape[0]}")
    if yt.shape[0] == 0:
        raise ValueError("empty inputs are not allowed")
    return yt, yp


def _labels(yt, yp, labels):
    if labels is not None:
        return np.asarray(labels)
    return np.unique(np.concatenate([np.ravel(yt), np.ravel(yp)]))


def accuracy_score(y_true, y_pred, normalize: bool = True) -> float:
    yt, yp = _check_pair(y_true, y_pred)
    correct = np.sum(yt == yp)
    return float(correct / len(yt)) if normalize else int(correct)


def confusion_matrix(y_true, y_pred, labels=None, normalize=None) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    yt, yp = _check_pair(y_true, y_pred)
    labs = _labels(yt, yp, labels)
    index = {v: i for i, v in enumerate(labs.tolist())}
    cm = np.zeros((len(labs), len(labs)), dtype=np.float64)
    for t, p in zip(np.ravel(yt).tolist(), np.ravel(yp).tolist()):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    if normalize is not None:
        if normalize == "true":
            denom = cm.sum(axis=1, keepdims=True)
        elif normalize == "pred":
            denom = cm.sum(axis=0, keepdims=True)
        elif normalize == "all":
            denom = cm.sum()
        else:
            raise ValueError("normalize must be None, 'true', 'pred' or 'all'")
        cm = np.divide(cm, denom, out=np.zeros_like(cm), where=np.asarray(denom) != 0)
        return cm
    return cm.astype(int)


def _prf(y_true, y_pred, average, pos_label, zero_division, labels):
    yt, yp = _check_pair(y_true, y_pred)
    labs = _labels(yt, yp, labels)
    if average == "binary" and len(labs) == 1:
        # e.g. all-negative predictions: still report for pos_label.
        other = pos_label if labs[0] != pos_label else (
            1 - pos_label if isinstance(pos_label, (int, float)) else "__neg__")
        labs = np.array(sorted([labs[0], other], key=str)) \
            if isinstance(other, str) else np.sort(np.append(labs, other))
    cm = confusion_matrix(yt, yp, labels=labs).astype(float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)

    def safe(num, den):
        out = np.full_like(num, float(zero_division), dtype=float)
        np.divide(num, den, out=out, where=den != 0)
        return out

    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)
    f1 = safe(2 * precision * recall, precision + recall)
    if average is None:
        return precision, recall, f1, support.astype(int)
    if average == "binary":
        if len(labs) != 2:
            raise ValueError("binary average requires exactly 2 classes")
        i = int(np.where(labs == pos_label)[0][0]) if pos_label in labs.tolist() else 1
        return precision[i], recall[i], f1[i], int(support[i])
    if average == "micro":
        p = tp.sum() / (tp.sum() + fp.sum()) if tp.sum() + fp.sum() else float(zero_division)
        r = tp.sum() / (tp.sum() + fn.sum()) if tp.sum() + fn.sum() else float(zero_division)
        f = 2 * p * r / (p + r) if p + r else float(zero_division)
        return p, r, f, int(support.sum())
    if average == "macro":
        return precision.mean(), recall.mean(), f1.mean(), int(support.sum())
    if average == "weighted":
        w = support / support.sum()
        return float((precision * w).sum()), float((recall * w).sum()), \
            float((f1 * w).sum()), int(support.sum())
    raise ValueError(f"unknown average: {average!r}")


def precision_recall_fscore_support(y_true, y_pred, average="binary",
                                    pos_label=1, zero_division=0.0, labels=None):
    return _prf(y_true, y_pred, average, pos_label, zero_division, labels)


def precision_score(y_true, y_pred, average="binary", pos_label=1,
                    zero_division=0.0, labels=None):
    return _prf(y_true, y_pred, average, pos_label, zero_division, labels)[0]


def recall_score(y_true, y_pred, average="binary", pos_label=1,
                 zero_division=0.0, labels=None):
    return _prf(y_true, y_pred, average, pos_label, zero_division, labels)[1]


def f1_score(y_true, y_pred, average="binary", pos_label=1,
             zero_division=0.0, labels=None):
    return _prf(y_true, y_pred, average, pos_label, zero_division, labels)[2]


def balanced_accuracy_score(y_true, y_pred) -> float:
    _, recall, _, _ = _prf(y_true, y_pred, None, 1, 0.0, None)
    return float(np.mean(recall))


def matthews_corrcoef(y_true, y_pred) -> float:
    yt, yp = _check_pair(y_true, y_pred)
    cm = confusion_matrix(yt, yp).astype(float)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return float((tp * tn - fp * fn) / denom) if denom else 0.0
    # Multiclass generalisation (Gorodkin).
    s = cm.sum()
    c = np.trace(cm)
    pk = cm.sum(axis=0)
    tk = cm.sum(axis=1)
    denom = np.sqrt(s ** 2 - np.sum(pk ** 2)) * np.sqrt(s ** 2 - np.sum(tk ** 2))
    return float((c * s - np.dot(pk, tk)) / denom) if denom else 0.0


def cohen_kappa_score(y_true, y_pred) -> float:
    yt, yp = _check_pair(y_true, y_pred)
    cm = confusion_matrix(yt, yp).astype(float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float(np.dot(cm.sum(axis=1), cm.sum(axis=0))) / n ** 2
    return float((po - pe) / (1 - pe)) if pe != 1 else 0.0


def _binary_auc(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Rank (Mann-Whitney) AUC with tie-averaged ranks."""
    pos = y_true_bin == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both classes present")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks within tied groups (1-based)
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_auc_score(y_true, y_score, average="macro", labels=None) -> float:
    """Binary: y_score is P(positive). Multiclass: (n, k) OvR scores."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    if ys.ndim == 1:
        classes = np.unique(yt)
        if len(classes) != 2:
            raise ValueError("1-D y_score requires binary y_true")
        return _binary_auc((yt == classes[1]).astype(int), ys)
    if ys.ndim != 2 or ys.shape[0] != len(yt):
        raise ValueError("y_score must be (n,) or (n, n_classes)")
    labs = np.asarray(labels) if labels is not None else np.unique(yt)
    if ys.shape[1] != len(labs):
        raise ValueError("y_score columns must match number of classes")
    aucs, weights = [], []
    for k, lab in enumerate(labs):
        aucs.append(_binary_auc((yt == lab).astype(int), ys[:, k]))
        weights.append(int(np.sum(yt == lab)))
    if average == "macro":
        return float(np.mean(aucs))
    if average == "weighted":
        return float(np.average(aucs, weights=weights))
    if average is None:
        return np.asarray(aucs)
    raise ValueError(f"unknown average: {average!r}")


def roc_curve(y_true, y_score, pos_label=None):
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    classes = np.unique(yt)
    if len(classes) != 2:
        raise ValueError("roc_curve requires binary y_true")
    pos = classes[1] if pos_label is None else pos_label
    y_bin = (yt == pos).astype(int)
    thresholds = np.concatenate([[np.inf], np.unique(ys)[::-1]])
    tpr, fpr = [], []
    P, N = y_bin.sum(), len(y_bin) - y_bin.sum()
    for thr in thresholds:
        pred = (ys >= thr).astype(int)
        tpr.append(np.sum((pred == 1) & (y_bin == 1)) / P)
        fpr.append(np.sum((pred == 1) & (y_bin == 0)) / N)
    return np.asarray(fpr), np.asarray(tpr), thresholds


def precision_recall_curve(y_true, y_score, pos_label=None):
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    classes = np.unique(yt)
    pos = classes[1] if pos_label is None else pos_label
    y_bin = (yt == pos).astype(int)
    thresholds = np.unique(ys)[::-1]
    prec, rec = [], []
    P = y_bin.sum()
    for thr in thresholds:
        pred = (ys >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_bin == 1))
        fp = np.sum((pred == 1) & (y_bin == 0))
        prec.append(tp / (tp + fp) if tp + fp else 1.0)
        rec.append(tp / P if P else 0.0)
    return np.asarray(prec), np.asarray(rec), thresholds


def log_loss(y_true, y_pred, eps: float = 1e-15, labels=None) -> float:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred, dtype=float)
    if yp.ndim == 1:
        yp = np.column_stack([1 - yp, yp])
    labs = np.asarray(labels) if labels is not None else np.unique(yt)
    if yp.shape != (len(yt), len(labs)):
        raise ValueError(f"y_pred shape {yp.shape} incompatible with labels {labs}")
    yp = np.clip(yp, eps, 1 - eps)
    yp = yp / yp.sum(axis=1, keepdims=True)
    index = {v: i for i, v in enumerate(labs.tolist())}
    cols = np.array([index[v] for v in yt.tolist()])
    return float(-np.mean(np.log(yp[np.arange(len(yt)), cols])))


def classification_report(y_true, y_pred, labels=None, digits: int = 3,
                          output_dict: bool = False):
    labs = _labels(np.asarray(y_true), np.asarray(y_pred), labels)
    p, r, f, s = _prf(y_true, y_pred, None, 1, 0.0, labs)
    report: dict[str, Any] = {}
    for i, lab in enumerate(labs.tolist()):
        report[str(lab)] = {"precision": float(p[i]), "recall": float(r[i]),
                            "f1-score": float(f[i]), "support": int(s[i])}
    report["accuracy"] = accuracy_score(y_true, y_pred)
    for avg in ("macro", "weighted"):
        pa, ra, fa, _ = _prf(y_true, y_pred, avg, 1, 0.0, labs)
        report[f"{avg} avg"] = {"precision": float(pa), "recall": float(ra),
                                "f1-score": float(fa), "support": int(s.sum())}
    if output_dict:
        return report
    lines = [f"{'':>12}{'precision':>11}{'recall':>9}{'f1-score':>10}{'support':>10}"]
    for key, v in report.items():
        if isinstance(v, dict):
            lines.append(f"{key:>12}{v['precision']:>11.{digits}f}{v['recall']:>9.{digits}f}"
                         f"{v['f1-score']:>10.{digits}f}{v['support']:>10d}")
        else:
            lines.append(f"{key:>12}{'':>20}{v:>10.{digits}f}{int(s.sum()):>10d}")
    return "\n".join(lines)


# ---------------------------------------------------------------- regression
def _reg_pair(y_true, y_pred):
    yt, yp = _check_pair(y_true, y_pred)
    return yt.astype(float), yp.astype(float)


def mean_absolute_error(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def mean_squared_error(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Familiar alias.
rmse = root_mean_squared_error


def r2_score(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


def explained_variance_score(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    var_y = np.var(yt)
    return float(1 - np.var(yt - yp) / var_y) if var_y else (1.0 if np.all(yt == yp) else 0.0)


def median_absolute_error(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    return float(np.median(np.abs(yt - yp)))


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    denom = np.where(yt == 0, np.finfo(float).eps, np.abs(yt))
    return float(np.mean(np.abs(yt - yp) / denom))


def max_error(y_true, y_pred) -> float:
    yt, yp = _reg_pair(y_true, y_pred)
    return float(np.max(np.abs(yt - yp)))


#: Name -> function registry used by validation / search scoring strings.
SCORERS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "precision": lambda a, b: precision_score(a, b, average="macro", zero_division=0),
    "recall": lambda a, b: recall_score(a, b, average="macro", zero_division=0),
    "f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
    "f1_macro": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
    "f1_weighted": lambda a, b: f1_score(a, b, average="weighted", zero_division=0),
    "neg_mean_absolute_error": lambda a, b: -mean_absolute_error(a, b),
    "neg_mean_squared_error": lambda a, b: -mean_squared_error(a, b),
    "neg_root_mean_squared_error": lambda a, b: -root_mean_squared_error(a, b),
    "r2": r2_score,
    "neg_log_loss": lambda a, b: -log_loss(a, b),
}
