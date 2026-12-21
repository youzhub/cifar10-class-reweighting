"""无需数据下载的 CPU 正确性检查：覆盖划分、损失、指标和真实参数更新。

运行：.venv/Scripts/python.exe -m unittest discover -s tests -v
所有输入都是人工构造；不读取官方测试集，也不初始化 CUDA。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.common import classification_metrics, cpu_state, parameter_delta, state_hash
from src.data import BatchPreprocessor, TensorImages, stratified_split
from src.model import build_model
from src.problem_v2.runtime import evaluate_batches
from src.problem_v2.train import _checkpoint


class CoreCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 小批量测试使用单个 CPU 线程。
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.device = torch.device("cpu")

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_stratified_split_is_disjoint_complete_and_reproducible(self) -> None:
        """用合成的 50,000 个标签核对每类 4,500/500 和互斥完整性。"""
        labels = np.repeat(np.arange(10), 5000)
        training, validation = stratified_split(labels)
        np.testing.assert_array_equal(np.bincount(labels[training]), [4500] * 10)
        np.testing.assert_array_equal(np.bincount(labels[validation]), [500] * 10)
        self.assertEqual(np.intersect1d(training, validation).size, 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([training, validation])),
                                      np.arange(50000))
        repeated_training, repeated_validation = stratified_split(labels)
        np.testing.assert_array_equal(training, repeated_training)
        np.testing.assert_array_equal(validation, repeated_validation)
        _, other_validation = stratified_split(labels, seed=20261019)
        self.assertFalse(np.array_equal(validation, other_validation))

    def test_metrics_match_known_asymmetric_confusion_matrix(self) -> None:
        """非对称矩阵可检出行列颠倒；未出现的类别按零分纳入宏平均。"""
        labels = np.asarray([0, 0, 0, 1, 1, 2])
        predictions = np.asarray([0, 0, 1, 1, 2, 1])
        metrics = classification_metrics(labels, predictions, ["甲", "乙", "丙", "缺席类"])
        self.assertEqual(metrics["confusion_matrix"],
                         [[2, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(metrics["sample_count"], 6)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["per_class"][0]["precision"], 1.0)
        self.assertAlmostEqual(metrics["per_class"][0]["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["per_class"][0]["f1"], 0.8)
        self.assertAlmostEqual(metrics["per_class"][1]["f1"], 0.4)
        self.assertEqual(metrics["per_class"][3]["f1"], 0.0)
        self.assertAlmostEqual(metrics["macro_f1"], (0.8 + 0.4 + 0 + 0) / 4)

    def test_augmentation_preserves_rgb_spatial_alignment(self) -> None:
        """同图 RGB 共用裁剪/翻转；不同图片允许采样不同增强。"""
        one_channel = torch.arange(64, dtype=torch.uint8).reshape(1, 1, 8, 8)
        images = one_channel.repeat(16, 3, 1, 1)
        original = images.clone()
        config = {"normalization": {"mean": [0, 0, 0], "std": [1, 1, 1]},
                  "augmentation": {"random_crop_padding": 2, "horizontal_flip": True}}
        preprocessor = BatchPreprocessor(config, self.device,
                                         torch.Generator().manual_seed(123))
        augmented = preprocessor(images, training=True)
        self.assertEqual(tuple(augmented.shape), (16, 3, 8, 8))
        torch.testing.assert_close(augmented[:, 0], augmented[:, 1])
        torch.testing.assert_close(augmented[:, 1], augmented[:, 2])
        self.assertGreater(torch.unique(augmented.flatten(1), dim=0).shape[0], 1)
        torch.testing.assert_close(images, original)

    def test_evaluation_preprocessing_is_exact_and_does_not_consume_rng(self) -> None:
        """评测只标准化，不随机裁剪/翻转，也不消耗增强随机数流。"""
        images = torch.arange(3 * 4 * 4, dtype=torch.uint8).reshape(1, 3, 4, 4)
        config = {"normalization": {"mean": [0.1, 0.2, 0.3], "std": [0.2, 0.4, 0.5]}}
        generator = torch.Generator().manual_seed(98)
        preprocessor = BatchPreprocessor(config, self.device, generator)
        before = generator.get_state().clone()
        first = preprocessor(images, training=False)
        second = preprocessor(images, training=False)
        expected = ((images.float() / 255 - torch.tensor([0.1, 0.2, 0.3]).view(1, 3, 1, 1)) /
                    torch.tensor([0.2, 0.4, 0.5]).view(1, 3, 1, 1))
        torch.testing.assert_close(first, expected)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(before, generator.get_state()))

    def test_evaluation_uses_all_samples_including_short_last_batch(self) -> None:
        """不同批大小得到相同预测及样本加权损失，不能丢弃最后一批。"""
        torch.manual_seed(12)
        model = build_model({"channels": [4, 6, 8], "dropout": 0.3})
        images = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
        data = TensorImages(images, torch.tensor([0, 1, 2, 3, 4]), np.arange(5))
        preprocessor = BatchPreprocessor({}, self.device, torch.Generator().manual_seed(9))
        groups = ([str(i) for i in range(10)], [8, 4, 0], [3, 2, 1])
        first = evaluate_batches(model, data, preprocessor, 2, self.device, False, *groups, True)
        second = evaluate_batches(model, data, preprocessor, 5, self.device, False, *groups, True)
        self.assertEqual(first["probabilities"].shape, (5, 10))
        np.testing.assert_allclose(first["probabilities"], second["probabilities"], atol=1e-7)
        self.assertAlmostEqual(first["loss"], second["loss"], places=6)
        self.assertAlmostEqual(first["accuracy"], second["accuracy"])
        self.assertFalse(model.training)

    def test_sgd_really_updates_parameters_and_checkpoint_roundtrips(self) -> None:
        """合成图上实际反向更新，再用 weights_only=True 验证权重保存和恢复。"""
        torch.manual_seed(31)
        model_config = {"channels": [4, 6, 8], "dropout": 0.0}
        model = build_model(model_config)
        initial_state = cpu_state(model)
        initial_parameters = {name: parameter.detach().clone()
                              for name, parameter in model.named_parameters()}
        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        loss = F.cross_entropy(model(images), labels)
        self.assertTrue(torch.isfinite(loss))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in model.parameters()))
        optimizer.step()
        evidence = parameter_delta(model, initial_parameters)
        self.assertGreater(evidence["parameter_delta_l2"], 0)
        self.assertGreater(evidence["changed_parameter_tensors"], 0)
        self.assertNotEqual(state_hash(initial_state), state_hash(cpu_state(model)))
        validation = {"loss": float(loss.detach()), "accuracy": 0.25, "macro_f1": 0.2,
                      "head_recall": 0.3, "tail_recall": 0.1}
        data = {"indices_sha256": {}, "prepared_manifest_sha256": "synthetic"}
        payload = _checkpoint(model, {"model": model_config}, "plain_ce", 31,
                              [str(i) for i in range(10)], 1, validation, {}, data)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "synthetic.pt"
            torch.save(payload, path)
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            from PIL import Image
            from src.predict import predict
            image_path = Path(temporary) / "sample.png"
            Image.new("RGB", (32, 32)).save(image_path)
            result = predict(path, image_path, device_request="cpu")
            self.assertEqual(result["method"], "plain_ce")
            self.assertEqual(len(result["top_predictions"]), 3)
        restored = build_model(loaded["model_config"])
        restored.load_state_dict(loaded["model_state_dict"])
        model.eval()
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(images), restored(images), rtol=0, atol=0)
        self.assertTrue(loaded["trained_from_random_initialization"])
        self.assertEqual(loaded["method"], "plain_ce")


if __name__ == "__main__":
    unittest.main()
