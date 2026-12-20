"""Tests for mlfw.tracker (unittest style; also runs under pytest).

Run from the project root:  python -m unittest tests.test_tracker -v
                        or:  python -m pytest tests/test_tracker.py -v
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlfw.tracker import (  # noqa: E402
    ExperimentTracker,
    ParamConflictError,
    RunNotFoundError,
    main,
)


class TrackerTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = os.path.join(self.tmp.name, "exp.db")
        self.tracker = ExperimentTracker(self.db)
        self.addCleanup(self.tracker.close)

    def make_run(self, experiment="exp", name="r", params=None, metrics=None,
                 tags=None, finish=True):
        run = self.tracker.start_run(experiment, name=name, params=params, tags=tags)
        if metrics:
            run.log_metrics(metrics)
        if finish:
            run.finish()
        return run


class TestExperimentsAndRuns(TrackerTestCase):
    def test_create_experiment_idempotent(self):
        a = self.tracker.create_experiment("mlp", "first")
        b = self.tracker.create_experiment("mlp")
        self.assertEqual(a, b)
        exps = self.tracker.list_experiments()
        self.assertEqual(len(exps), 1)
        self.assertEqual(exps[0]["description"], "first")
        self.assertEqual(exps[0]["run_count"], 0)

    def test_experiment_run_count(self):
        self.make_run("a")
        self.make_run("a")
        self.make_run("b")
        counts = {e["name"]: e["run_count"] for e in self.tracker.list_experiments()}
        self.assertEqual(counts, {"a": 2, "b": 1})

    def test_start_run_defaults(self):
        run = self.tracker.start_run()
        data = run.to_dict()
        self.assertEqual(data["experiment"], "default")
        self.assertTrue(data["name"].startswith("run-"))
        self.assertEqual(data["status"], "running")
        self.assertIsNone(data["ended_at"])
        self.assertEqual(len(run.id), 16)

    def test_run_ids_unique(self):
        ids = {self.tracker.start_run("e").id for _ in range(20)}
        self.assertEqual(len(ids), 20)

    def test_context_manager_finishes(self):
        with self.tracker.start_run("e", name="ok") as run:
            run.log_metric("loss", 0.5)
        data = self.tracker.get_run(run.id)
        self.assertEqual(data["status"], "finished")
        self.assertIsNotNone(data["ended_at"])
        self.assertGreaterEqual(data["duration_s"], 0)

    def test_context_manager_failure_marks_failed_and_reraises(self):
        with self.assertRaises(RuntimeError):
            with self.tracker.start_run("e") as run:
                raise RuntimeError("boom")
        self.assertEqual(self.tracker.get_run(run.id)["status"], "failed")

    def test_finish_invalid_status(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(ValueError):
            self.tracker.finish_run(run.id, status="done")

    def test_finish_killed_status(self):
        run = self.make_run(finish=False)
        run.finish("killed")
        self.assertEqual(run.to_dict()["status"], "killed")

    def test_double_finish_is_noop(self):
        run = self.make_run()
        run.finish("failed")  # second call must not flip the status
        self.assertEqual(run.to_dict()["status"], "finished")

    def test_get_unknown_run_raises(self):
        with self.assertRaises(RunNotFoundError):
            self.tracker.get_run("nope")

    def test_delete_run(self):
        run = self.make_run()
        run.log_text("a.txt", "hello")
        artifact_dir = Path(self.tracker.artifact_root) / run.id
        self.assertTrue(artifact_dir.is_dir())
        self.tracker.delete_run(run.id)
        self.assertFalse(artifact_dir.exists())
        with self.assertRaises(RunNotFoundError):
            self.tracker.get_run(run.id)

    def test_notes(self):
        run = self.tracker.start_run("e", notes="first try")
        run.set_notes("second try")
        self.assertEqual(run.to_dict()["notes"], "second try")

    def test_persistence_across_reopen(self):
        run = self.make_run(params={"lr": 0.1}, metrics={"acc": 0.9})
        self.tracker.close()
        reopened = ExperimentTracker(self.db)
        self.addCleanup(reopened.close)
        data = reopened.get_run(run.id)
        self.assertEqual(data["params"], {"lr": 0.1})
        self.assertEqual(data["metrics"], {"acc": 0.9})


class TestParams(TrackerTestCase):
    def test_params_roundtrip_types(self):
        params = {"lr": 0.01, "epochs": 10, "arch": [64, 32],
                  "opt": {"name": "adam", "beta": 0.9}, "aug": True, "seed": None}
        run = self.make_run(params=params)
        self.assertEqual(run.to_dict()["params"], params)

    def test_relog_same_value_ok(self):
        run = self.tracker.start_run("e", params={"lr": 0.1})
        run.log_param("lr", 0.1)  # no error

    def test_relog_different_value_conflicts(self):
        run = self.tracker.start_run("e", params={"lr": 0.1})
        with self.assertRaises(ParamConflictError):
            run.log_param("lr", 0.2)

    def test_param_empty_key_rejected(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(ValueError):
            run.log_param("", 1)

    def test_log_params_requires_mapping(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(TypeError):
            self.tracker.log_params(run.id, [("lr", 0.1)])


class TestMetrics(TrackerTestCase):
    def test_metric_series_and_latest(self):
        run = self.tracker.start_run("e")
        for step, loss in enumerate([1.0, 0.5, 0.25]):
            run.log_metric("loss", loss, step=step)
        data = self.tracker.get_run(run.id, include_series=True)
        self.assertEqual(data["metrics"]["loss"], 0.25)
        series = data["metric_series"]["loss"]
        self.assertEqual([p["step"] for p in series], [0, 1, 2])
        self.assertEqual([p["value"] for p in series], [1.0, 0.5, 0.25])

    def test_latest_is_highest_step_not_last_insert(self):
        run = self.tracker.start_run("e")
        run.log_metric("acc", 0.9, step=5)
        run.log_metric("acc", 0.1, step=1)  # logged later, lower step
        self.assertEqual(run.to_dict()["metrics"]["acc"], 0.9)

    def test_log_metrics_batch(self):
        run = self.tracker.start_run("e")
        run.log_metrics({"loss": 0.3, "acc": 0.8}, step=2)
        self.assertEqual(run.to_dict()["metrics"], {"loss": 0.3, "acc": 0.8})

    def test_log_metrics_atomic_on_bad_value(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(ValueError):
            run.log_metrics({"good": 1.0, "bad": "x"})
        self.assertEqual(run.to_dict()["metrics"], {})

    def test_metric_rejects_nan_inf_bool_text(self):
        run = self.tracker.start_run("e")
        for bad in (float("nan"), float("inf"), True, "high", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                run.log_metric("m", bad)

    def test_metric_rejects_negative_step(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(ValueError):
            run.log_metric("m", 1.0, step=-1)

    def test_metric_accepts_int_and_numpy_like(self):
        class FakeScalar:
            def __float__(self):
                return 0.75
        run = self.tracker.start_run("e")
        run.log_metric("a", 3)
        run.log_metric("b", FakeScalar())
        self.assertEqual(run.to_dict()["metrics"], {"a": 3.0, "b": 0.75})

    def test_metric_history_and_keys(self):
        run = self.make_run(metrics={"loss": 1.0, "acc": 0.5})
        hist = self.tracker.metric_history(run.id, "loss")
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["value"], 1.0)
        self.assertEqual(self.tracker.metric_history(run.id, "missing"), [])
        self.assertEqual(self.tracker.metric_keys("exp"), ["acc", "loss"])
        self.assertEqual(self.tracker.metric_keys("other"), [])


class TestTagsAndArtifacts(TrackerTestCase):
    def test_tags_set_and_overwrite(self):
        run = self.tracker.start_run("e", tags={"model": "mlp", "v": 1})
        run.set_tag("v", 2)
        self.assertEqual(run.to_dict()["tags"], {"model": "mlp", "v": "2"})

    def test_log_text_artifact(self):
        run = self.tracker.start_run("e")
        rec = run.log_text("notes.txt", "hello world")
        self.assertEqual(rec["size_bytes"], 11)
        self.assertEqual(rec["sha256"],
                         hashlib.sha256(b"hello world").hexdigest())
        self.assertEqual(Path(rec["path"]).read_text(), "hello world")
        self.assertEqual(run.to_dict()["artifacts"][0]["kind"], "text")

    def test_log_dict_artifact_adds_json_suffix(self):
        run = self.tracker.start_run("e")
        rec = run.log_dict("config", {"lr": 0.1})
        self.assertEqual(rec["name"], "config.json")
        self.assertEqual(json.loads(Path(rec["path"]).read_text()), {"lr": 0.1})

    def test_log_file_artifact_copies(self):
        src = Path(self.tmp.name) / "weights.bin"
        src.write_bytes(b"\x00\x01\x02")
        run = self.tracker.start_run("e")
        rec = run.log_artifact(src)
        self.assertEqual(rec["name"], "weights.bin")
        self.assertEqual(Path(rec["path"]).read_bytes(), b"\x00\x01\x02")
        src.write_bytes(b"changed")  # original may change; copy must not
        self.assertEqual(Path(rec["path"]).read_bytes(), b"\x00\x01\x02")

    def test_log_artifact_missing_file(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(FileNotFoundError):
            run.log_artifact(Path(self.tmp.name) / "nope.bin")

    def test_artifact_name_traversal_rejected(self):
        run = self.tracker.start_run("e")
        with self.assertRaises(ValueError):
            run.log_text("../evil.txt", "x")

    def test_artifact_overwrite_same_name(self):
        run = self.tracker.start_run("e")
        run.log_text("a.txt", "one")
        run.log_text("a.txt", "two!")
        arts = run.to_dict()["artifacts"]
        self.assertEqual(len(arts), 1)
        self.assertEqual(arts[0]["size_bytes"], 4)


class TestQueries(TrackerTestCase):
    def setUp(self):
        super().setUp()
        self.r1 = self.make_run("mlp", "base", {"lr": 0.1, "hidden": 64},
                                {"acc": 0.80, "loss": 0.50}, {"model": "mlp"})
        self.r2 = self.make_run("mlp", "tuned", {"lr": 0.01, "hidden": 64},
                                {"acc": 0.90, "loss": 0.30}, {"model": "mlp"})
        self.r3 = self.make_run("cnn", "conv", {"lr": 0.01},
                                {"acc": 0.95}, {"model": "cnn"})

    def test_list_runs_all_and_filtered(self):
        self.assertEqual(len(self.tracker.list_runs()), 3)
        self.assertEqual(len(self.tracker.list_runs(experiment="mlp")), 2)
        self.assertEqual(len(self.tracker.list_runs(status="finished")), 3)
        self.assertEqual(len(self.tracker.list_runs(status="failed")), 0)
        self.assertEqual(len(self.tracker.list_runs(tag={"model": "cnn"})), 1)

    def test_list_runs_limit_and_order(self):
        newest = self.tracker.list_runs(limit=1)
        self.assertEqual(newest[0]["id"], self.r3.id)
        oldest = self.tracker.list_runs(newest_first=False, limit=1)
        self.assertEqual(oldest[0]["id"], self.r1.id)

    def test_list_runs_bad_status(self):
        with self.assertRaises(ValueError):
            self.tracker.list_runs(status="done")

    def test_search_runs(self):
        self.assertEqual([r["name"] for r in self.tracker.search_runs("tuned")],
                         ["tuned"])
        self.assertEqual(len(self.tracker.search_runs("MLP")), 2)  # case-insensitive
        self.assertEqual(self.tracker.search_runs("zzz"), [])

    def test_compare_runs(self):
        cmp = self.tracker.compare_runs([self.r1.id, self.r2.id])
        self.assertEqual(cmp["param_diffs"], ["lr"])  # hidden is identical
        self.assertEqual(cmp["params"]["lr"][self.r1.id], 0.1)
        self.assertAlmostEqual(cmp["metric_deltas"]["acc"][self.r2.id], 0.10)
        self.assertEqual(cmp["metric_deltas"]["acc"][self.r1.id], 0.0)

    def test_compare_missing_values_are_none(self):
        cmp = self.tracker.compare_runs([self.r1.id, self.r3.id])
        self.assertIsNone(cmp["params"]["hidden"][self.r3.id])
        self.assertIsNone(cmp["metrics"]["loss"][self.r3.id])
        self.assertIsNone(cmp["metric_deltas"]["loss"][self.r3.id])
        self.assertIn("hidden", cmp["param_diffs"])

    def test_compare_requires_two_distinct(self):
        with self.assertRaises(ValueError):
            self.tracker.compare_runs([self.r1.id])
        with self.assertRaises(ValueError):
            self.tracker.compare_runs([self.r1.id, self.r1.id])
        with self.assertRaises(RunNotFoundError):
            self.tracker.compare_runs([self.r1.id, "missing"])

    def test_leaderboard_and_best(self):
        board = self.tracker.leaderboard("mlp", "acc")
        self.assertEqual([r["name"] for r in board], ["tuned", "base"])
        self.assertEqual(self.tracker.best_run("mlp", "acc")["name"], "tuned")
        self.assertEqual(
            self.tracker.best_run("mlp", "loss", maximize=False)["name"], "tuned")
        self.assertIsNone(self.tracker.best_run("mlp", "f1"))
        self.assertEqual(len(self.tracker.leaderboard("mlp", "acc", limit=1)), 1)

    def test_summary(self):
        s = self.tracker.summary()
        self.assertEqual(s["total_runs"], 3)
        self.assertEqual(s["by_status"], {"finished": 3})
        self.assertEqual(len(s["experiments"]), 2)


class TestExportAndCli(TrackerTestCase):
    def test_export_dict_shape(self):
        run = self.make_run(params={"lr": 0.1}, metrics={"acc": 0.9})
        data = self.tracker.export_dict()
        self.assertEqual(data["source"], "mlfw.tracker")
        self.assertEqual(len(data["runs"]), 1)
        exported = data["runs"][0]
        self.assertEqual(exported["id"], run.id)
        self.assertIn("metric_series", exported)
        json.dumps(data)  # must be JSON-serialisable

    def test_export_json_file(self):
        self.make_run()
        dest = Path(self.tmp.name) / "sub" / "results.json"
        out = self.tracker.export_json(dest)
        self.assertEqual(out, dest)
        self.assertEqual(len(json.loads(dest.read_text())["runs"]), 1)

    def test_export_filtered_by_experiment(self):
        self.make_run("a")
        self.make_run("b")
        self.assertEqual(len(self.tracker.export_dict("a")["runs"]), 1)

    def test_cli_list_show_best_export(self):
        run = self.make_run("mlp", "cli-run", metrics={"acc": 0.9})
        self.assertEqual(main(["--db", self.db, "list"]), 0)
        self.assertEqual(main(["--db", self.db, "show", run.id]), 0)
        self.assertEqual(main(["--db", self.db, "best", "mlp", "acc"]), 0)
        self.assertEqual(main(["--db", self.db, "best", "mlp", "f1"]), 1)
        out = os.path.join(self.tmp.name, "cli.json")
        self.assertEqual(main(["--db", self.db, "export", out]), 0)
        self.assertTrue(os.path.exists(out))

    def test_cli_compare_and_unknown_run(self):
        a = self.make_run(metrics={"acc": 0.8})
        b = self.make_run(metrics={"acc": 0.9})
        self.assertEqual(main(["--db", self.db, "compare", a.id, b.id]), 0)
        self.assertEqual(main(["--db", self.db, "show", "missing"]), 1)


class TestMemoryDb(unittest.TestCase):
    def test_memory_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with ExperimentTracker(":memory:") as tracker:
                    run = tracker.start_run("e", params={"x": 1})
                    run.log_metric("m", 2.0)
                    self.assertEqual(run.to_dict()["metrics"], {"m": 2.0})
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
