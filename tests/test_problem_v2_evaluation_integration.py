"""Positive CPU evaluation path with synthetic data and the actual train payload.

The suite gate and dataset loader are mocked; checkpoint verification, model
loading, inference, metrics, CSV/JSON persistence, and output hashes are real.
No official test image/label is read and no CUDA device is used.
"""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.common import PROJECT_ROOT, json_hash, write_json
from src.data import TensorImages
from src.model import build_model
from src.problem_v2.evaluate import evaluate, file_hash
from src.problem_v2.runtime import metrics_with_groups, source_fingerprints_recursive
from src.problem_v2.train import _checkpoint


class EvaluationIntegrationTests(unittest.TestCase):
    def test_actual_train_payload_evaluates_and_saves_complete_outputs_on_cpu(self):
        before_sources = source_fingerprints_recursive()
        config = json.loads((PROJECT_ROOT / "configs/experiment_problem_v2.json").read_text(encoding="utf-8-sig"))
        config.update(device="cpu", amp=False, num_threads=1, eval_batch_size=512,
                      model={"channels": [2, 4, 8], "dropout": .2})
        classes = [f"synthetic_{i}" for i in range(10)]
        head, tail = [8, 4, 0], [3, 2, 1]
        generator = torch.Generator().manual_seed(902)
        images = torch.randint(256, (10000, 3, 8, 8), generator=generator, dtype=torch.uint8)
        labels = torch.arange(10).repeat_interleave(1000)
        synthetic_data = TensorImages(images, labels, np.arange(10000, dtype=np.int64))
        torch.manual_seed(0)
        model = build_model(config["model"])
        data_info = {"indices_sha256": {"selected_train_indices": "synthetic-train",
                                        "train_pool_indices": "synthetic-pool",
                                        "validation_indices": "synthetic-validation",
                                        "class_order": "synthetic-order"},
                     "prepared_manifest_sha256": "synthetic-prepared"}
        validation = {"loss": 2.0, "accuracy": .1, "macro_f1": .08,
                      "head_recall": .11, "tail_recall": .09}
        # Use the training implementation itself so future payload-field drift is caught.
        payload = _checkpoint(model, config, "plain_ce", 0, classes, 22,
                              validation, before_sources, data_info)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as temporary:
            run_dir = Path(temporary)
            torch.save(payload, run_dir / "best.pt")
            run = {"status": "completed", "purpose": "formal", "epochs_completed": 30,
                   "config": config, "config_sha256": json_hash(config), "method": "plain_ce",
                   "seed": 0, "source_files_sha256": before_sources, "best_epoch": 22,
                   "checkpoint_sha256": {"best.pt": file_hash(run_dir / "best.pt")},
                   "data": data_info}
            write_json(run_dir / "run_manifest.json", run)
            suite = {"status": "trained", "config": config,
                     "all_training_completed_at_utc": "2026-10-19T00:00:00+00:00"}
            prepared = {"class_names": classes, "head3classes": head, "tail3classes": tail}

            def synthetic_loader(*args, **kwargs):
                self.assertEqual(args[1], torch.device("cpu"))
                self.assertEqual(kwargs, {"download": False})
                starting = json.loads((run_dir / "test/test_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(starting["status"], "starting")
                self.assertTrue(starting["test_data_loaded"])
                return synthetic_data, classes

            with patch("src.problem_v2.evaluate.verify_evaluation_gate", return_value=(suite, run, prepared)) as gate, \
                    patch("src.problem_v2.evaluate.load_test_data", side_effect=synthetic_loader) as loader, \
                    patch("torch.cuda.is_available", return_value=False):
                destination = evaluate(run_dir, suite_dir=run_dir)
                gate.assert_called_once_with(run_dir, run_dir)
                loader.assert_called_once()

            manifest = json.loads((destination / "test_manifest.json").read_text(encoding="utf-8"))
            metrics = json.loads((destination / "test_metrics.json").read_text(encoding="utf-8"))
            with (destination / "test_predictions.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["sample_count"], 10000)
            self.assertEqual(manifest["checkpoint_epoch"], 22)
            self.assertEqual(manifest["checkpoint_sha256"], run["checkpoint_sha256"]["best.pt"])
            self.assertFalse(manifest["test_used_for_model_selection"])
            self.assertEqual(len(rows), 10000)
            np.testing.assert_array_equal([int(row["sample_index"]) for row in rows], np.arange(10000))
            stored_labels = np.array([int(row["true_label"]) for row in rows])
            stored_predictions = np.array([int(row["pred_label"]) for row in rows])
            probabilities = np.array([[float(row[f"prob_{name}"]) for name in classes] for row in rows])
            np.testing.assert_array_equal(stored_labels, labels.numpy())
            np.testing.assert_array_equal(stored_predictions, probabilities.argmax(1))
            np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6)
            reconstructed = metrics_with_groups(stored_labels, stored_predictions, classes, head, tail)
            for key in ("accuracy", "macro_f1", "head_recall", "tail_recall", "confusion_matrix", "per_class"):
                self.assertEqual(metrics[key], reconstructed[key])
            self.assertEqual([row["support"] for row in metrics["per_class"]], [1000] * 10)
            self.assertEqual(metrics["environment"]["device"], "cpu")
            self.assertGreater(metrics["loss"], 0)
            self.assertEqual(manifest["test_predictions_sha256"], file_hash(destination / "test_predictions.csv"))
            self.assertEqual(manifest["test_metrics_sha256"], file_hash(destination / "test_metrics.json"))
        self.assertEqual(source_fingerprints_recursive(), before_sources)


if __name__ == "__main__":
    unittest.main()
