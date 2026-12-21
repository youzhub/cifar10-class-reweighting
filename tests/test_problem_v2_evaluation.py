"""合成数据测试评估门槛、checkpoint归属和原始预测汇总，不读取真实测试集。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.common import PROJECT_ROOT, json_hash, write_json
from src.problem_v2.evaluate import (evaluate, file_hash, verify_checkpoint,
                                     verify_evaluation_gate)
from tools.analyze_problem_v2 import mean_std, summarize


class EvaluationProtocolTests(unittest.TestCase):
    def test_evaluation_requires_suite_before_any_data_access(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            run = Path(temporary)
            write_json(run / "run_manifest.json", {"purpose": "pilot", "status": "completed"})
            with patch("src.problem_v2.evaluate.load_test_data") as loader:
                with self.assertRaisesRegex(ValueError, "suite_dir"):
                    evaluate(run)
                loader.assert_not_called()

    def test_unfinished_suite_does_not_pass_gate(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            directory = Path(temporary)
            with patch("tools.run_problem_v2.verify_all_training", side_effect=ValueError("九次未完成")):
                with self.assertRaisesRegex(ValueError, "九次"):
                    verify_evaluation_gate(directory, directory)

    def test_falsely_untrained_suite_status_is_rejected(self) -> None:
        config = {"epochs": 30}
        suite = {"status": "training", "config": config, "config_sha256": json_hash(config), "runs": []}
        with patch("tools.run_problem_v2.verify_all_training", return_value=(suite, [])):
            with self.assertRaisesRegex(ValueError, "全部训练完成"):
                verify_evaluation_gate(PROJECT_ROOT, PROJECT_ROOT)

    def test_checkpoint_requires_file_hash_and_matching_method_seed_epoch(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            path = Path(temporary) / "best.pt"
            path.write_bytes(b"synthetic-checkpoint-bytes")
            config = {"model": {"channels": [1, 2, 3]}}
            record = {"config": config, "config_sha256": json_hash(config),
                      "method": "plain_ce", "seed": 0, "source_files_sha256": {"src/x.py": "abc"},
                      "epochs_completed": 30, "best_epoch": 22,
                      "checkpoint_sha256": {"best.pt": file_hash(path)}}
            checkpoint = {key: record[key] for key in
                          ("config", "config_sha256", "method", "seed", "source_files_sha256")}
            checkpoint.update({"model_config": config["model"], "epoch": 22})
            verify_checkpoint(checkpoint, path, record)
            for key, replacement in (("seed", 1), ("method", "static_reweight"), ("epoch", 30)):
                invalid = {**checkpoint, key: replacement}
                with self.assertRaises(ValueError):
                    verify_checkpoint(invalid, path, record)
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                verify_checkpoint(checkpoint, path, record)

    def test_existing_test_directory_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            run = Path(temporary)
            write_json(run / "run_manifest.json", {})
            (run / "test").mkdir()
            marker = run / "test" / "test_manifest.json"
            marker.write_text('{"status":"failed"}', encoding="utf-8")
            with patch("src.problem_v2.evaluate.verify_evaluation_gate", return_value=({}, {}, {})):
                with patch("src.problem_v2.evaluate.load_test_data") as loader:
                    with self.assertRaises(FileExistsError):
                        evaluate(run, suite_dir=run)
                    loader.assert_not_called()
            self.assertEqual(json.loads(marker.read_text())["status"], "failed")

    def test_test_access_is_recorded_before_loader_and_retained_if_it_fails(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            run_dir = Path(temporary)
            write_json(run_dir / "run_manifest.json", {})
            (run_dir / "best.pt").write_bytes(b"synthetic")
            config = {"device": "cpu", "model": {}, "num_threads": 1}
            run = {"config_sha256": "synthetic", "source_files_sha256": {},
                   "method": "plain_ce", "seed": 0}
            model = torch.nn.Linear(2, 2)
            checkpoint = {"config": config, "model_config": {}, "model_state_dict": model.state_dict(),
                          "class_names": ["a", "b"], "method": "plain_ce", "seed": 0, "epoch": 1}
            def fail_loader(*args, **kwargs):
                manifest = json.loads((run_dir / "test/test_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "starting")
                self.assertTrue(manifest["test_data_loaded"])
                raise RuntimeError("synthetic read failure")
            with patch("src.problem_v2.evaluate.verify_evaluation_gate", return_value=({}, run, {"class_names": ["a", "b"]})), \
                    patch("src.problem_v2.evaluate.verify_checkpoint"), \
                    patch("src.problem_v2.evaluate.torch.load", return_value=checkpoint), \
                    patch("src.problem_v2.evaluate.build_model", return_value=model), \
                    patch.dict("sys.modules", {"src.problem_v2.runtime": SimpleNamespace(evaluate_batches=None)}), \
                    patch("src.problem_v2.evaluate.load_test_data", side_effect=fail_loader):
                with self.assertRaisesRegex(RuntimeError, "synthetic read"):
                    evaluate(run_dir, suite_dir=run_dir)
            manifest = json.loads((run_dir / "test/test_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertTrue(manifest["test_data_loaded"])

    def test_summary_uses_all_seeds_sample_sd_and_preserves_negative_differences(self) -> None:
        rows = []
        for method_index, method in enumerate(("plain_ce", "static_reweight", "progressive_reweight")):
            for seed in (0, 1, 2):
                value = .8 - .02 * method_index + .01 * seed
                rows.append({"method": method, "seed": seed, "macro_f1": value,
                             "tail_recall": value, "head_recall": value, "accuracy": value})
        summary, paired = summarize(rows)
        self.assertAlmostEqual(summary[0]["macro_f1_mean"], .81)
        self.assertAlmostEqual(summary[0]["macro_f1_sample_std"], .01)
        first = next(row for row in paired if row["comparison"] == "static_reweight_minus_plain_ce" and row["metric"] == "macro_f1")
        self.assertAlmostEqual(first["difference_mean_percentage_points"], -2)
        self.assertAlmostEqual(first["difference_sample_std_percentage_points"], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            mean_std([1.0])


if __name__ == "__main__":
    unittest.main()
