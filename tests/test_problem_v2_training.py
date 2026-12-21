"""CPU-only tests for the new objective, model selection, and training evidence."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.common import PROJECT_ROOT, state_hash
from src.data import BatchPreprocessor, TensorImages
from src.model import build_model
from src.problem_v2.design import weighted_cross_entropy
from src.problem_v2.prepare_problem import prepare_problem
from src.problem_v2.runtime import (evaluate_batches, is_better_checkpoint,
                                    load_prepared_training, metrics_with_groups)
from src.problem_v2.train import train


class TrainingTests(unittest.TestCase):
    def test_model_selection_prioritizes_macro_f1_and_breaks_only_exact_ties_by_ce(self):
        self.assertTrue(is_better_checkpoint({"macro_f1": .71, "loss": 5}, .70, .1))
        self.assertFalse(is_better_checkpoint({"macro_f1": .69, "loss": .01}, .70, .1))
        self.assertTrue(is_better_checkpoint({"macro_f1": .70, "loss": .09}, .70, .1))
        self.assertFalse(is_better_checkpoint({"macro_f1": .70, "loss": .1}, .70, .1))

    def test_group_recall_is_mean_of_class_recalls_not_sample_weighted(self):
        labels = np.array([0] * 8 + [1] * 2 + [2] * 2 + [3] * 2)
        predictions = np.array([0] * 8 + [0] * 2 + [2, 0, 3, 0])
        metrics = metrics_with_groups(labels, predictions, ["a", "b", "c", "d"], [0, 1], [2, 3])
        self.assertEqual(metrics["head_recall"], .5)
        self.assertEqual(metrics["tail_recall"], .5)
        self.assertAlmostEqual(metrics["accuracy"], 10 / 14)
        with self.assertRaises(ValueError):
            metrics_with_groups(labels, predictions, ["a", "b", "c", "d"], [0, 1], [1, 2])

    def test_validation_loss_is_unweighted_and_collects_probabilities(self):
        torch.manual_seed(4)
        model = build_model({"channels": [2, 4, 8], "dropout": 0})
        images = torch.randint(256, (10, 3, 8, 8), dtype=torch.uint8)
        labels = torch.arange(10)
        data = TensorImages(images, labels, np.arange(10))
        preprocessor = BatchPreprocessor({}, torch.device("cpu"))
        result = evaluate_batches(model, data, preprocessor, 4, torch.device("cpu"), False,
                                  [str(i) for i in range(10)], [0, 1, 2], [7, 8, 9], True)
        model.eval()
        with torch.no_grad():
            expected = torch.nn.functional.cross_entropy(model(preprocessor(images, False)), labels)
        self.assertAlmostEqual(result["loss"], expected.item(), places=6)
        np.testing.assert_allclose(result["probabilities"].sum(1), 1, atol=1e-6)

    def test_prepared_loader_reconstructs_data_and_never_decodes_test(self):
        labels = np.repeat(np.arange(10), 5000)
        fake = SimpleNamespace(targets=labels.tolist(), classes=[str(i) for i in range(10)],
                               data=np.arange(50000 * 3, dtype=np.uint8).reshape(50000, 1, 1, 3))
        config = json.loads((PROJECT_ROOT / "configs/problem_v2.json").read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            prepared = root / "prepared"
            with patch("src.problem_v2.prepare_problem.CIFAR10", return_value=fake), \
                    patch("src.problem_v2.prepare_problem._save_figures"):
                prepare_problem(path, prepared)
            with patch("src.problem_v2.runtime.CIFAR10", return_value=fake) as reader:
                training, validation, names, info = load_prepared_training(config, prepared, torch.device("cpu"))
                reader.assert_called_once_with(root=str(PROJECT_ROOT / "data"), train=True, download=False)
                self.assertEqual(len(training), 18391)
                self.assertEqual(len(validation), 5000)
                self.assertFalse(info["test_samples_deserialized"])
                self.assertEqual(len(info["indices_sha256"]), 4)
                wrong_config = dict(config, subset_seed=999)
                with self.assertRaises(ValueError):
                    load_prepared_training(wrong_config, prepared, torch.device("cpu"))
                # Corrupt one pixel without changing indices: must fail sample hashing.
                fake.data[training.sample_indices[0], 0, 0, 0] ^= np.uint8(1)
                with self.assertRaises(ValueError):
                    load_prepared_training(config, prepared, torch.device("cpu"))

    def test_real_cpu_update_pilot_scope_safe_checkpoint_and_equal_early_schedule(self):
        config = json.loads((PROJECT_ROOT / "configs/experiment_problem_v2.json").read_text(encoding="utf-8-sig"))
        config.update(device="cpu", amp=False, num_threads=1, batch_size=10, eval_batch_size=10,
                      model={"channels": [2, 4, 8], "dropout": .2})
        config["augmentation"] = {"random_crop_padding": 1, "horizontal_flip": True}
        counts = np.array([4, 3, 2, 2, 2, 2, 2, 1, 1, 1])
        labels = torch.from_numpy(np.repeat(np.arange(10), counts))
        generator = torch.Generator().manual_seed(123)
        training = TensorImages(torch.randint(256, (20, 3, 8, 8), generator=generator, dtype=torch.uint8),
                                labels, np.arange(20))
        validation = TensorImages(torch.randint(256, (20, 3, 8, 8), generator=generator, dtype=torch.uint8),
                                  torch.arange(10).repeat(2), np.arange(20, 40))
        info = {"selected_train_class_counts": counts.tolist(), "head3classes": [0, 1, 2],
                "tail3classes": [7, 8, 9], "prepared_manifest_sha256": "synthetic",
                "indices_sha256": {"selected_train_indices": "synthetic", "validation_indices": "synthetic"}}
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with patch("src.problem_v2.train.load_prepared_training", return_value=(training, validation, [str(i) for i in range(10)], info)), \
                    patch("torch.cuda.is_available", return_value=False), \
                    patch("src.data.load_test_data", side_effect=AssertionError("No test decode")) as test_reader:
                with patch("src.problem_v2.train.weighted_cross_entropy", wraps=weighted_cross_entropy) as objective:
                    train(path, root / "prepared", "static_reweight", 0, root / "static", max_epochs=1)
                    self.assertEqual(objective.call_count, 2)
                    self.assertFalse(torch.all(objective.call_args.args[2] == 1))
                plain_dir = train(path, root / "prepared", "plain_ce", 0, root / "plain", max_epochs=1)
                progressive_dir = train(path, root / "prepared", "progressive_reweight", 0, root / "progressive", max_epochs=1)
                test_reader.assert_not_called()
                manifest = json.loads((plain_dir / "run_manifest.json").read_text(encoding="utf-8"))
                other = json.loads((progressive_dir / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["purpose"], "pilot")
                self.assertEqual(manifest["planned_epochs"], 30)
                self.assertEqual(manifest["epochs_completed"], 1)
                self.assertEqual(manifest["scheduler_T_max"], 30)
                self.assertEqual(manifest["optimizer_steps"], 2)
                self.assertEqual(manifest["skipped_amp_steps"], 0)
                self.assertGreater(manifest["training_evidence"]["parameter_delta_l2"], 0)
                self.assertNotEqual(manifest["initial_model_state_sha256"], manifest["final_model_state_sha256"])
                self.assertEqual(manifest["initial_model_state_sha256"], other["initial_model_state_sha256"])
                self.assertEqual(manifest["final_model_state_sha256"], other["final_model_state_sha256"])
                checkpoint = torch.load(plain_dir / "best.pt", map_location="cpu", weights_only=True)
                model = build_model(checkpoint["model_config"])
                model.load_state_dict(checkpoint["model_state_dict"])
                self.assertEqual(state_hash(model.state_dict()), manifest["best_model_state_sha256"])
                self.assertFalse(manifest["test_accessed"])
                with self.assertRaises(FileExistsError):
                    train(path, root / "prepared", "plain_ce", 0, plain_dir, max_epochs=1)
                with self.assertRaises(ValueError):
                    train(path, root / "prepared", "plain_ce", 0, root / "invalid", max_epochs=30)


if __name__ == "__main__":
    unittest.main()
