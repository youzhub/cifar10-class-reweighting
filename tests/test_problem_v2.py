"""只用 CPU 和合成数据核对问题定义；不下载数据、不训练、不调用 CUDA。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.common import PROJECT_ROOT, json_hash
from src.data import indices_hash, stratified_split
from src.problem_v2.design import (METHODS, class_sample_counts, method_class_weights,
                                   schedule_alpha, target_class_weights, weighted_cross_entropy)
from src.problem_v2.prepare_problem import build_long_tailed_indices, prepare_problem


class ProblemDefinitionTests(unittest.TestCase):
    def test_long_tail_counts_follow_predefined_formula(self) -> None:
        counts = class_sample_counts()
        expected = [round(4500 * 10 ** (-rank / 9)) for rank in range(10)]
        np.testing.assert_array_equal(counts, expected)
        self.assertEqual(counts[0], 4500)
        self.assertEqual(counts[-1], 450)
        self.assertTrue(np.all(np.diff(counts) < 0))
        np.testing.assert_array_equal(class_sample_counts(3, 25, 1), [25, 25, 25])

    def test_subset_retains_original_labels_and_is_reproducible_and_disjoint(self) -> None:
        labels = np.repeat(np.arange(10), 5000)
        pool, validation = stratified_split(labels)
        selected, order, rank_counts = build_long_tailed_indices(labels, pool)
        again, again_order, _ = build_long_tailed_indices(labels, pool)
        np.testing.assert_array_equal(selected, again)
        np.testing.assert_array_equal(order, again_order)
        np.testing.assert_array_equal(order, np.random.default_rng(103).permutation(10))
        counts_by_class = np.bincount(labels[selected], minlength=10)
        np.testing.assert_array_equal(counts_by_class[order], rank_counts)
        self.assertEqual(np.unique(selected).size, selected.size)
        self.assertTrue(np.isin(selected, pool).all())
        self.assertEqual(np.intersect1d(selected, validation).size, 0)
        np.testing.assert_array_equal(np.bincount(labels[validation]), np.full(10, 500))
        other, other_order, _ = build_long_tailed_indices(labels, pool, subset_seed=105)
        self.assertNotEqual(indices_hash(selected), indices_hash(other))
        np.testing.assert_array_equal(order, other_order)
        np.testing.assert_array_equal(np.bincount(labels[other]), counts_by_class)

    def test_weights_have_training_expectation_one_and_square_root_ratio(self) -> None:
        counts = class_sample_counts()
        weights = target_class_weights(counts)
        self.assertAlmostEqual(float(np.dot(counts, weights) / counts.sum()), 1.0, places=14)
        self.assertAlmostEqual(float(weights[-1] / weights[0]), 10 ** 0.5, places=14)
        self.assertNotAlmostEqual(float(weights.mean()), 1.0, places=3)
        np.testing.assert_allclose(target_class_weights(counts, power=0), np.ones(10))
        np.testing.assert_allclose(target_class_weights(counts * 7), weights)

    def test_schedule_boundaries_and_method_controls(self) -> None:
        for epoch, expected in [(1, 0), (10, 0), (11, 0.1), (15, 0.5), (20, 1), (30, 1)]:
            self.assertAlmostEqual(schedule_alpha(epoch), expected)
        counts = class_sample_counts()
        target = target_class_weights(counts)
        for epoch in (1, 10, 15, 20, 30):
            np.testing.assert_array_equal(method_class_weights("plain_ce", counts, epoch), np.ones(10))
            np.testing.assert_allclose(method_class_weights("static_reweight", counts, epoch), target)
            progressive = method_class_weights("progressive_reweight", counts, epoch)
            alpha = schedule_alpha(epoch)
            np.testing.assert_allclose(progressive, (1 - alpha) + alpha * target)
            self.assertAlmostEqual(float(np.dot(counts, progressive) / counts.sum()), 1, places=14)

    def test_weighted_ce_uses_batch_size_and_has_correct_gradient(self) -> None:
        logits = torch.tensor([[2.0, -0.5], [-1.0, 1.2], [0.4, 0.3]],
                              dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0, 1, 1])
        weights = torch.tensor([0.6, 1.8], dtype=torch.float64)
        actual = weighted_cross_entropy(logits, labels, weights)
        per_sample = -torch.log_softmax(logits, dim=1)[torch.arange(3), labels]
        expected = (weights[labels] * per_sample).sum() / 3
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.isclose(actual, F.cross_entropy(logits, labels, weight=weights)))
        actual.backward()
        expected_gradient = ((torch.softmax(logits.detach(), dim=1) - F.one_hot(labels, 2))
                             * weights[labels, None] / 3)
        torch.testing.assert_close(logits.grad, expected_gradient)
        torch.testing.assert_close(weighted_cross_entropy(logits, labels, [1, 1]),
                                   F.cross_entropy(logits, labels))

    def test_invalid_definitions_fail_early(self) -> None:
        for counts in ([0, 2], [1.5, 3], [float("nan"), 2]):
            with self.assertRaises(ValueError):
                target_class_weights(counts)
        for epoch, warmup, end in [(0, 10, 20), (1, 10, 10), (1, -1, 20)]:
            with self.assertRaises(ValueError):
                schedule_alpha(epoch, warmup, end)
        with self.assertRaises(ValueError):
            method_class_weights("unknown", [10, 1], 1)

    def test_integer_configs_reject_truncation_before_reading_dataset(self) -> None:
        defaults = {"validation_size": 5000, "split_seed": 20261018,
                    "max_samples_per_class": 4500, "class_order_seed": 103,
                    "subset_seed": 104, "epochs": 30, "warmup_epochs": 10,
                    "ramp_end_epoch": 20, "batch_size": 256}
        invalid_configs = []
        for name, value in defaults.items():
            for invalid in (value + 0.9, float(value), True, str(value)):
                invalid_configs.append((name, {name: invalid}))
        invalid_configs.extend([
            ("seeds", {"seeds": [0, 1.9, 2]}),
            ("seeds", {"seeds": [0, True, 2]}),
            ("seeds", {"seeds": [0, 1.0, 2]}),
            ("seeds", {"seeds": [0, "1", 2]}),
            ("seeds", {"seeds": [0, -1, 2]}),
            ("seeds", {"seeds": [0, 0, 2]}),
            ("seeds", {"seeds": []}),
            ("seeds", {"seeds": "0,1,2"}),
            ("model.channels", {"model": {"channels": [32, 64.9, 128]}}),
            ("model.channels", {"model": {"channels": [32, True, 128]}}),
            ("model.channels", {"model": {"channels": [32, 64.0, 128]}}),
            ("model.channels", {"model": {"channels": [32, "64", 128]}}),
            ("warmup_epochs", {"warmup_epochs": -1}),
            ("ramp_end_epoch", {"warmup_epochs": 20, "ramp_end_epoch": 20}),
            ("epochs", {"epochs": 19, "ramp_end_epoch": 20}),
        ])
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            root = Path(temporary)
            config_path, output = root / "config.json", root / "prepared"
            with patch("src.problem_v2.prepare_problem.CIFAR10") as reader:
                for name, config in invalid_configs:
                    with self.subTest(name=name, config=config):
                        config_path.write_text(json.dumps(config), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            prepare_problem(config_path, output)
                        self.assertFalse(output.exists())
                reader.assert_not_called()

    def test_preparation_manifest_records_train_only_and_refuses_overwrite(self) -> None:
        labels = np.repeat(np.arange(10), 5000)
        # 用小型占位像素验证完整流程；无需读取本地或下载真实数据。
        fake_dataset = SimpleNamespace(targets=labels.tolist(),
                                       data=np.arange(50000 * 3, dtype=np.uint8).reshape(50000, 1, 1, 3),
                                       classes=[f"class_{i}" for i in range(10)])
        config = {"split_seed": 20261018, "class_order_seed": 103, "subset_seed": 104,
                  "imbalance_ratio": 10, "max_samples_per_class": 4500,
                  "weight_power": 0.5, "warmup_epochs": 10, "ramp_end_epoch": 20,
                  "epochs": 30, "methods": list(METHODS), "seeds": [0, 1, 2],
                  "extra_preserved_for_audit": {"model": "SmallCNN"}}
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output = root / "prepared"
            with patch("src.problem_v2.prepare_problem.CIFAR10", return_value=fake_dataset) as reader, \
                    patch("src.problem_v2.prepare_problem._save_figures"):
                manifest = prepare_problem(config_path, output)
                reader.assert_called_once_with(root=str(PROJECT_ROOT / "data"), train=True, download=False)
                self.assertEqual(manifest["status"], "prepared_not_trained")
                self.assertFalse(manifest["test_data_loaded"])
                self.assertFalse(manifest["test_evaluation_executed"])
                self.assertIn("deserialized", manifest["test_data_loaded_definition"])
                self.assertIn("MD5", manifest["dataset"]["reader_integrity_check"])
                self.assertIn("no test samples/labels are decoded or evaluated",
                              manifest["dataset"]["reader_integrity_check"])
                self.assertFalse(manifest["training_executed"])
                self.assertFalse(manifest["labels_remapped"])
                self.assertEqual(manifest["config"], config)
                self.assertEqual(manifest["config_sha256"], json_hash(config))
                self.assertEqual(manifest["effective_integer_settings"]["epochs"], 30)
                self.assertEqual(manifest["seeds"]["future_training_seeds"], [0, 1, 2])
                self.assertAlmostEqual(manifest["expected_weight_under_training_distribution"], 1)
                self.assertEqual(manifest["selected_train_size"], int(class_sample_counts().sum()))
                saved_manifest = json.loads((output / "data_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_manifest, manifest)
                with np.load(output / "data_indices.npz") as arrays:
                    for name in ("selected_train_indices", "train_pool_indices", "validation_indices", "class_order"):
                        self.assertEqual(indices_hash(arrays[name]), manifest["indices_sha256"][name])
                with self.assertRaises(FileExistsError):
                    prepare_problem(config_path, output)
                self.assertEqual(reader.call_count, 1)


if __name__ == "__main__":
    unittest.main()
