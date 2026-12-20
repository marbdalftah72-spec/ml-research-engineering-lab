"""Experiment tracking for the mlfw framework.

A small, dependency-free (standard library only) experiment tracker backed
by SQLite.  It records, for every training run:

* **params**    -- hyper-parameters / configuration (immutable per key by
  default, like MLflow: re-logging a *different* value raises);
* **metrics**   -- time/step series of floats (loss, accuracy, ...);
* **artifacts** -- files copied into an artifact store with size + SHA-256;
* **tags**      -- free-form string labels used for filtering;
* run metadata  -- experiment, name, status, start/end timestamps, notes.

Typical use
-----------
>>> from mlfw.tracker import ExperimentTracker
>>> tracker = ExperimentTracker("results/experiments.db")
>>> with tracker.start_run("mlp-mnist", params={"lr": 0.01}) as run:
...     for epoch in range(3):
...         run.log_metrics({"loss": 1.0 / (epoch + 1)}, step=epoch)
...     run.log_text("notes.txt", "looks good")
>>> tracker.best_run("mlp-mnist", "loss", maximize=False)["name"]
...

The same data can be queried afterwards: :meth:`ExperimentTracker.list_runs`,
:meth:`ExperimentTracker.compare_runs`, :meth:`ExperimentTracker.leaderboard`
and :meth:`ExperimentTracker.export_json` (the JSON the web dashboard reads).

A tiny CLI is included: ``python -m mlfw.tracker --db results/experiments.db
list|show|compare|export|best ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

__all__ = [
    "ExperimentTracker",
    "Run",
    "TrackerError",
    "RunNotFoundError",
    "ParamConflictError",
    "STATUSES",
    "main",
]

STATUSES = ("running", "finished", "failed", "killed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    name          TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'running',
    notes         TEXT NOT NULL DEFAULT '',
    started_at    TEXT NOT NULL,
    ended_at      TEXT,
    duration_s    REAL
);
CREATE TABLE IF NOT EXISTS params (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key    TEXT NOT NULL,
    value  TEXT NOT NULL,          -- JSON-encoded
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS metrics (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key       TEXT NOT NULL,
    value     REAL NOT NULL,
    step      INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metrics_run_key ON metrics(run_id, key, step);
CREATE TABLE IF NOT EXISTS tags (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key    TEXT NOT NULL,
    value  TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS artifacts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    path       TEXT NOT NULL,      -- path inside the artifact store
    size_bytes INTEGER NOT NULL,
    sha256     TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'file',
    created_at TEXT NOT NULL,
    UNIQUE (run_id, name)
);
"""


class TrackerError(Exception):
    """Base class for tracker errors."""


class RunNotFoundError(TrackerError, KeyError):
    """Raised when a run id does not exist."""


class ParamConflictError(TrackerError, ValueError):
    """Raised when re-logging a param with a different value."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    """Return a JSON-serialisable version of *value* (numpy scalars etc.)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    item = getattr(value, "item", None)  # numpy scalar
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    tolist = getattr(value, "tolist", None)  # numpy array
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:
            pass
    return str(value)


def _validate_key(key: Any, what: str = "key") -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{what} must be a non-empty string, got {key!r}")
    return key


def _validate_metric_value(key: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"metric {key!r}: bool is not a valid metric value")
    try:
        out = float(value)  # accepts numpy scalars too
    except (TypeError, ValueError):
        raise ValueError(f"metric {key!r}: {value!r} is not numeric") from None
    if math.isnan(out) or math.isinf(out):
        raise ValueError(f"metric {key!r}: NaN/inf values are not stored")
    return out


@dataclass
class Run:
    """Handle for one run; returned by :meth:`ExperimentTracker.start_run`.

    Usable as a context manager: on clean exit the run is marked
    ``finished``; if the block raises, it is marked ``failed`` and the
    exception propagates.
    """

    tracker: "ExperimentTracker"
    id: str
    experiment: str
    name: str
    _finished: bool = field(default=False, repr=False)

    # -- logging ---------------------------------------------------------
    def log_param(self, key: str, value: Any) -> None:
        self.tracker.log_param(self.id, key, value)

    def log_params(self, params: Mapping[str, Any]) -> None:
        self.tracker.log_params(self.id, params)

    def log_metric(self, key: str, value: Any, step: int = 0) -> None:
        self.tracker.log_metric(self.id, key, value, step=step)

    def log_metrics(self, metrics: Mapping[str, Any], step: int = 0) -> None:
        self.tracker.log_metrics(self.id, metrics, step=step)

    def set_tag(self, key: str, value: Any) -> None:
        self.tracker.set_tag(self.id, key, value)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        self.tracker.set_tags(self.id, tags)

    def log_artifact(self, path: "str | Path", name: Optional[str] = None) -> Dict[str, Any]:
        return self.tracker.log_artifact(self.id, path, name=name)

    def log_text(self, name: str, text: str) -> Dict[str, Any]:
        return self.tracker.log_text(self.id, name, text)

    def log_dict(self, name: str, data: Mapping[str, Any]) -> Dict[str, Any]:
        return self.tracker.log_dict(self.id, name, data)

    def set_notes(self, notes: str) -> None:
        self.tracker.set_notes(self.id, notes)

    # -- lifecycle -------------------------------------------------------
    def finish(self, status: str = "finished") -> None:
        if not self._finished:
            self.tracker.finish_run(self.id, status=status)
            self._finished = True

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finish("failed" if exc_type is not None else "finished")
        return False  # never swallow

    def to_dict(self) -> Dict[str, Any]:
        return self.tracker.get_run(self.id)


class ExperimentTracker:
    """SQLite-backed experiment tracker.

    Parameters
    ----------
    db_path:
        Path of the SQLite file (created, with parent dirs, if missing).
        ``":memory:"`` works for tests / ephemeral use.
    artifact_root:
        Directory artifacts are copied into, one sub-folder per run.
        Defaults to ``<db dir>/artifacts`` (or ``./artifacts`` for
        ``:memory:``).
    """

    def __init__(self, db_path: "str | Path" = "results/experiments.db",
                 artifact_root: "Optional[str | Path]" = None) -> None:
        self.db_path = str(db_path)
        if artifact_root is not None:
            self.artifact_root = Path(artifact_root)
        elif self.db_path == ":memory:":
            self.artifact_root = Path("artifacts")
        else:
            self.artifact_root = Path(self.db_path).expanduser().parent / "artifacts"
        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def _require_run(self, run_id: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(f"no run with id {run_id!r}")
        return row

    # ------------------------------------------------------------------
    # experiments
    # ------------------------------------------------------------------
    def create_experiment(self, name: str, description: str = "") -> int:
        """Create (or fetch) an experiment; returns its integer id."""
        _validate_key(name, "experiment name")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO experiments(name, description, created_at)"
                " VALUES (?, ?, ?)", (name, description or "", _now_iso()))
            if description:
                self._conn.execute(
                    "UPDATE experiments SET description = ? WHERE name = ? AND description = ''",
                    (description, name))
            row = self._conn.execute(
                "SELECT id FROM experiments WHERE name = ?", (name,)).fetchone()
        return int(row["id"])

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.*, COUNT(r.id) AS run_count FROM experiments e"
                " LEFT JOIN runs r ON r.experiment_id = e.id"
                " GROUP BY e.id ORDER BY e.name").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # runs: lifecycle
    # ------------------------------------------------------------------
    def start_run(self, experiment: str = "default", name: Optional[str] = None,
                  params: Optional[Mapping[str, Any]] = None,
                  tags: Optional[Mapping[str, Any]] = None,
                  notes: str = "") -> Run:
        """Start a run in *experiment* (created on demand) and return it."""
        exp_id = self.create_experiment(experiment)
        run_id = uuid.uuid4().hex[:16]
        run_name = name or f"run-{run_id[:8]}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO runs(id, experiment_id, name, status, notes, started_at)"
                " VALUES (?, ?, ?, 'running', ?, ?)",
                (run_id, exp_id, run_name, notes or "", _now_iso()))
        run = Run(self, run_id, experiment, run_name)
        if params:
            run.log_params(params)
        if tags:
            run.set_tags(tags)
        return run

    def finish_run(self, run_id: str, status: str = "finished") -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        with self._lock:
            row = self._require_run(run_id)
            started = datetime.fromisoformat(row["started_at"])
            ended = datetime.now(timezone.utc)
            with self._conn:
                self._conn.execute(
                    "UPDATE runs SET status = ?, ended_at = ?, duration_s = ? WHERE id = ?",
                    (status, ended.isoformat(timespec="seconds"),
                     max(0.0, (ended - started).total_seconds()), run_id))

    def set_notes(self, run_id: str, notes: str) -> None:
        with self._lock, self._conn:
            self._require_run(run_id)
            self._conn.execute("UPDATE runs SET notes = ? WHERE id = ?",
                               (str(notes), run_id))

    def delete_run(self, run_id: str, delete_artifacts: bool = True) -> None:
        """Delete a run and (by default) its artifact folder."""
        with self._lock, self._conn:
            self._require_run(run_id)
            self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        if delete_artifacts:
            shutil.rmtree(self.artifact_root / run_id, ignore_errors=True)

    # ------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------
    def log_param(self, run_id: str, key: str, value: Any) -> None:
        """Log one param. Re-logging the *same* value is a no-op;
        a different value raises :class:`ParamConflictError` (params are
        meant to describe the run, not change during it)."""
        _validate_key(key, "param key")
        encoded = json.dumps(_jsonable(value), sort_keys=True)
        with self._lock, self._conn:
            self._require_run(run_id)
            existing = self._conn.execute(
                "SELECT value FROM params WHERE run_id = ? AND key = ?",
                (run_id, key)).fetchone()
            if existing is not None:
                if existing["value"] != encoded:
                    raise ParamConflictError(
                        f"param {key!r} already logged as {existing['value']}, "
                        f"refusing to overwrite with {encoded}")
                return
            self._conn.execute("INSERT INTO params(run_id, key, value) VALUES (?, ?, ?)",
                               (run_id, key, encoded))

    def log_params(self, run_id: str, params: Mapping[str, Any]) -> None:
        if not isinstance(params, Mapping):
            raise TypeError("params must be a mapping")
        for key, value in params.items():
            self.log_param(run_id, key, value)

    def log_metric(self, run_id: str, key: str, value: Any, step: int = 0) -> None:
        _validate_key(key, "metric key")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"step must be a non-negative int, got {step!r}")
        numeric = _validate_metric_value(key, value)
        with self._lock, self._conn:
            self._require_run(run_id)
            self._conn.execute(
                "INSERT INTO metrics(run_id, key, value, step, timestamp)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, key, numeric, step, _now_iso()))

    def log_metrics(self, run_id: str, metrics: Mapping[str, Any], step: int = 0) -> None:
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        # validate everything first so a bad value logs nothing
        cleaned = {_validate_key(k, "metric key"): _validate_metric_value(k, v)
                   for k, v in metrics.items()}
        for key, value in cleaned.items():
            self.log_metric(run_id, key, value, step=step)

    def set_tag(self, run_id: str, key: str, value: Any) -> None:
        _validate_key(key, "tag key")
        with self._lock, self._conn:
            self._require_run(run_id)
            self._conn.execute(
                "INSERT INTO tags(run_id, key, value) VALUES (?, ?, ?)"
                " ON CONFLICT(run_id, key) DO UPDATE SET value = excluded.value",
                (run_id, key, str(value)))

    def set_tags(self, run_id: str, tags: Mapping[str, Any]) -> None:
        for key, value in tags.items():
            self.set_tag(run_id, key, value)

    # -- artifacts -------------------------------------------------------
    def _store_artifact(self, run_id: str, name: str, data: bytes,
                        kind: str) -> Dict[str, Any]:
        if not name or name != Path(name).name or name in (".", ".."):
            raise ValueError(f"artifact name must be a plain file name, got {name!r}")
        dest_dir = self.artifact_root / run_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / name
        dest.write_bytes(data)
        record = {
            "run_id": run_id, "name": name, "path": str(dest),
            "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "kind": kind, "created_at": _now_iso(),
        }
        with self._lock, self._conn:
            self._require_run(run_id)
            self._conn.execute(
                "INSERT INTO artifacts(run_id, name, path, size_bytes, sha256, kind, created_at)"
                " VALUES (:run_id, :name, :path, :size_bytes, :sha256, :kind, :created_at)"
                " ON CONFLICT(run_id, name) DO UPDATE SET path = excluded.path,"
                " size_bytes = excluded.size_bytes, sha256 = excluded.sha256,"
                " kind = excluded.kind, created_at = excluded.created_at", record)
        return record

    def log_artifact(self, run_id: str, path: "str | Path",
                     name: Optional[str] = None) -> Dict[str, Any]:
        """Copy a file into the artifact store and record size + SHA-256."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"artifact source not found: {src}")
        with self._lock:
            self._require_run(run_id)
        return self._store_artifact(run_id, name or src.name, src.read_bytes(), "file")

    def log_text(self, run_id: str, name: str, text: str) -> Dict[str, Any]:
        with self._lock:
            self._require_run(run_id)
        return self._store_artifact(run_id, name, str(text).encode("utf-8"), "text")

    def log_dict(self, run_id: str, name: str, data: Mapping[str, Any]) -> Dict[str, Any]:
        if not name.endswith(".json"):
            name += ".json"
        payload = json.dumps(_jsonable(dict(data)), indent=2, sort_keys=True,
                             ensure_ascii=False)
        with self._lock:
            self._require_run(run_id)
        return self._store_artifact(run_id, name, payload.encode("utf-8"), "json")

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def _run_dict(self, row: sqlite3.Row, include_series: bool = False) -> Dict[str, Any]:
        run_id = row["id"]
        exp = self._conn.execute("SELECT name FROM experiments WHERE id = ?",
                                 (row["experiment_id"],)).fetchone()
        params = {r["key"]: json.loads(r["value"]) for r in self._conn.execute(
            "SELECT key, value FROM params WHERE run_id = ? ORDER BY key", (run_id,))}
        tags = {r["key"]: r["value"] for r in self._conn.execute(
            "SELECT key, value FROM tags WHERE run_id = ? ORDER BY key", (run_id,))}
        # latest value per metric key (highest step, then latest insert)
        latest: Dict[str, float] = {}
        series: Dict[str, List[Dict[str, Any]]] = {}
        for r in self._conn.execute(
                "SELECT key, value, step, timestamp FROM metrics WHERE run_id = ?"
                " ORDER BY key, step, id", (run_id,)):
            latest[r["key"]] = r["value"]
            if include_series:
                series.setdefault(r["key"], []).append(
                    {"step": r["step"], "value": r["value"], "timestamp": r["timestamp"]})
        artifacts = [dict(r) for r in self._conn.execute(
            "SELECT name, path, size_bytes, sha256, kind, created_at FROM artifacts"
            " WHERE run_id = ? ORDER BY name", (run_id,))]
        out: Dict[str, Any] = {
            "id": run_id,
            "experiment": exp["name"] if exp else None,
            "name": row["name"],
            "status": row["status"],
            "notes": row["notes"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "duration_s": row["duration_s"],
            "params": params,
            "tags": tags,
            "metrics": latest,
            "artifacts": artifacts,
        }
        if include_series:
            out["metric_series"] = series
        return out

    def get_run(self, run_id: str, include_series: bool = False) -> Dict[str, Any]:
        with self._lock:
            return self._run_dict(self._require_run(run_id), include_series)

    def list_runs(self, experiment: Optional[str] = None,
                  status: Optional[str] = None,
                  tag: Optional[Mapping[str, Any]] = None,
                  limit: Optional[int] = None,
                  newest_first: bool = True) -> List[Dict[str, Any]]:
        """List runs, optionally filtered by experiment / status / tags."""
        if status is not None and status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        sql = ("SELECT r.* FROM runs r JOIN experiments e ON e.id = r.experiment_id"
               " WHERE 1 = 1")
        args: List[Any] = []
        if experiment is not None:
            sql += " AND e.name = ?"
            args.append(experiment)
        if status is not None:
            sql += " AND r.status = ?"
            args.append(status)
        sql += " ORDER BY r.started_at " + ("DESC" if newest_first else "ASC") + ", r.rowid " \
               + ("DESC" if newest_first else "ASC")
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            sql += " LIMIT ?"
            args.append(int(limit))
        with self._lock:
            runs = [self._run_dict(r) for r in self._conn.execute(sql, args)]
        if tag:
            wanted = {str(k): str(v) for k, v in tag.items()}
            runs = [r for r in runs
                    if all(r["tags"].get(k) == v for k, v in wanted.items())]
        return runs

    def search_runs(self, text: str) -> List[Dict[str, Any]]:
        """Substring search over run name, experiment, notes and tag values."""
        needle = str(text).lower()
        return [r for r in self.list_runs()
                if needle in r["name"].lower()
                or needle in (r["experiment"] or "").lower()
                or needle in (r["notes"] or "").lower()
                or any(needle in v.lower() for v in r["tags"].values())]

    def metric_history(self, run_id: str, key: str) -> List[Dict[str, Any]]:
        """Full ``[{step, value, timestamp}, ...]`` series for one metric."""
        with self._lock:
            self._require_run(run_id)
            rows = self._conn.execute(
                "SELECT step, value, timestamp FROM metrics"
                " WHERE run_id = ? AND key = ? ORDER BY step, id",
                (run_id, key)).fetchall()
        return [dict(r) for r in rows]

    def metric_keys(self, experiment: Optional[str] = None) -> List[str]:
        sql = ("SELECT DISTINCT m.key FROM metrics m JOIN runs r ON r.id = m.run_id"
               " JOIN experiments e ON e.id = r.experiment_id")
        args: List[Any] = []
        if experiment is not None:
            sql += " WHERE e.name = ?"
            args.append(experiment)
        with self._lock:
            return sorted(r["key"] for r in self._conn.execute(sql, args))

    # ------------------------------------------------------------------
    # comparison / ranking
    # ------------------------------------------------------------------
    def compare_runs(self, run_ids: Sequence[str]) -> Dict[str, Any]:
        """Side-by-side comparison of >= 2 runs.

        Returns ``{"runs": [...], "params": {key: {run_id: value}},
        "metrics": {...}, "param_diffs": [keys that differ],
        "metric_deltas": {key: {run_id: value - first run's value}}}``.
        Missing values are ``None``.
        """
        ids = list(run_ids)
        if len(ids) < 2:
            raise ValueError("compare_runs needs at least two run ids")
        if len(set(ids)) != len(ids):
            raise ValueError("compare_runs got duplicate run ids")
        runs = [self.get_run(i) for i in ids]

        def table(field: str) -> Dict[str, Dict[str, Any]]:
            keys = sorted({k for r in runs for k in r[field]})
            return {k: {r["id"]: r[field].get(k) for r in runs} for k in keys}

        params, metrics = table("params"), table("metrics")
        param_diffs = [k for k, per_run in params.items()
                       if len({json.dumps(v, sort_keys=True)
                               for v in per_run.values()}) > 1]
        deltas: Dict[str, Dict[str, Optional[float]]] = {}
        for key, per_run in metrics.items():
            base = per_run[ids[0]]
            deltas[key] = {rid: (None if v is None or base is None else v - base)
                           for rid, v in per_run.items()}
        return {"runs": runs, "params": params, "metrics": metrics,
                "param_diffs": param_diffs, "metric_deltas": deltas}

    def leaderboard(self, experiment: str, metric: str,
                    maximize: bool = True,
                    limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Runs of *experiment* that logged *metric*, best first.

        Ranking uses each run's latest (highest-step) value of the metric.
        """
        runs = [r for r in self.list_runs(experiment=experiment)
                if metric in r["metrics"]]
        runs.sort(key=lambda r: r["metrics"][metric], reverse=maximize)
        return runs[:limit] if limit is not None else runs

    def best_run(self, experiment: str, metric: str,
                 maximize: bool = True) -> Optional[Dict[str, Any]]:
        board = self.leaderboard(experiment, metric, maximize=maximize, limit=1)
        return board[0] if board else None

    def summary(self) -> Dict[str, Any]:
        """Counts by experiment and status -- handy for dashboards."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) c FROM runs").fetchone()["c"]
            by_status = {r["status"]: r["c"] for r in self._conn.execute(
                "SELECT status, COUNT(*) c FROM runs GROUP BY status")}
        return {"total_runs": total, "by_status": by_status,
                "experiments": self.list_experiments()}

    # ------------------------------------------------------------------
    # export (what web/index.html consumes)
    # ------------------------------------------------------------------
    def export_dict(self, experiment: Optional[str] = None) -> Dict[str, Any]:
        """Everything as one JSON-able dict, metric series included."""
        runs = self.list_runs(experiment=experiment, newest_first=False)
        detailed = [self.get_run(r["id"], include_series=True) for r in runs]
        return {
            "generated_at": _now_iso(),
            "source": "mlfw.tracker",
            "experiments": self.list_experiments(),
            "runs": detailed,
        }

    def export_json(self, path: "str | Path",
                    experiment: Optional[str] = None) -> Path:
        """Write :meth:`export_dict` to *path* (parents created)."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.export_dict(experiment), indent=2,
                                   ensure_ascii=False), encoding="utf-8")
        return dest


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _fmt_run(run: Mapping[str, Any]) -> str:
    metrics = " ".join(f"{k}={v:.4g}" for k, v in sorted(run["metrics"].items()))
    return (f"{run['id']}  {run['experiment']}/{run['name']:<24} "
            f"[{run['status']}]  {metrics}").rstrip()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="mlfw.tracker",
                                     description="Inspect mlfw experiment runs.")
    parser.add_argument("--db", default="results/experiments.db",
                        help="SQLite database path (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list runs")
    p.add_argument("--experiment")
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--limit", type=int)

    p = sub.add_parser("show", help="show one run as JSON")
    p.add_argument("run_id")
    p.add_argument("--series", action="store_true", help="include metric series")

    p = sub.add_parser("compare", help="compare two or more runs")
    p.add_argument("run_ids", nargs="+")

    p = sub.add_parser("best", help="best run of an experiment by a metric")
    p.add_argument("experiment")
    p.add_argument("metric")
    p.add_argument("--min", action="store_true", help="lower is better")

    p = sub.add_parser("export", help="export all runs to a JSON file")
    p.add_argument("path")
    p.add_argument("--experiment")

    args = parser.parse_args(argv)
    tracker = ExperimentTracker(args.db)
    try:
        if args.command == "list":
            for run in tracker.list_runs(args.experiment, args.status,
                                         limit=args.limit):
                print(_fmt_run(run))
        elif args.command == "show":
            print(json.dumps(tracker.get_run(args.run_id, args.series),
                             indent=2, ensure_ascii=False))
        elif args.command == "compare":
            result = tracker.compare_runs(args.run_ids)
            for run in result["runs"]:
                print(_fmt_run(run))
            print("differing params:", ", ".join(result["param_diffs"]) or "(none)")
            for key, per_run in sorted(result["metrics"].items()):
                cells = "  ".join(
                    f"{rid[:8]}={'-' if v is None else format(v, '.4g')}"
                    for rid, v in per_run.items())
                print(f"  {key}: {cells}")
        elif args.command == "best":
            best = tracker.best_run(args.experiment, args.metric,
                                    maximize=not args.min)
            if best is None:
                print("no run logged that metric", file=sys.stderr)
                return 1
            print(_fmt_run(best))
        elif args.command == "export":
            dest = tracker.export_json(args.path, args.experiment)
            print(f"wrote {dest}")
    except (TrackerError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
