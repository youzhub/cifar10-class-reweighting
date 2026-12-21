"""Shared, audited data and validation helpers for the imbalance experiment.

Training decodes only the official train partition. torchvision's integrity check
may read test-file bytes for MD5; it does not deserialize test images or labels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from ..common import PROJECT_ROOT, classification_metrics, json_hash, project_path
from ..data import BatchPreprocessor, TensorImages, _cache, cache_device, indices_hash, stratified_split
from .prepare_problem import _sample_hash, build_long_tailed_indices
from .design import METHODS

DESIGN_FIELDS = ("data_root", "split_seed", "validation_size", "class_order_seed", "subset_seed",
                 "imbalance_ratio", "max_samples_per_class", "weight_power", "warmup_epochs",
                 "ramp_end_epoch", "epochs", "seeds", "methods", "model", "optimizer",
                 "scheduler", "batch_size", "primary_metric", "checkpoint_selection",
                 "head_definition", "tail_definition")


def source_fingerprints_recursive() -> dict[str, str]:
    return {p.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((PROJECT_ROOT / "src").rglob("*.py")) if "__pycache__" not in p.parts}


def read_training_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(project_path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Training config must be an object.")
    for name in ("epochs", "batch_size", "eval_batch_size", "num_threads"):
        value = config.get(name, 4 if name == "num_threads" else None)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name in ("split_seed", "class_order_seed", "subset_seed", "warmup_epochs", "ramp_end_epoch"):
        if type(config.get(name)) is not int or config[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if config.get("purpose") not in ("formal", "pilot"):
        raise ValueError("purpose must be formal or pilot.")
    if config.get("methods") != list(METHODS):
        raise ValueError("The three predefined methods must be retained.")
    seeds = config.get("seeds")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be distinct nonnegative integers.")
    if config.get("download", False):
        raise ValueError("This stage uses the prepared local data without downloading.")
    if config.get("scheduler", {}).get("name") != "cosine":
        raise ValueError("Only the predefined cosine schedule is implemented.")
    if config.get("optimizer", {}).get("name") != "sgd":
        raise ValueError("All three methods use the same SGD optimizer.")
    if not 0 <= config["warmup_epochs"] < config["ramp_end_epoch"] <= config["epochs"]:
        raise ValueError("Invalid weighting schedule.")
    return config


def load_prepared_training(config: dict[str, Any], prepared_dir: str | Path,
                           device: torch.device
                           ) -> tuple[TensorImages, TensorImages, list[str], dict[str, Any]]:
    prepared = project_path(prepared_dir)
    manifest_path = prepared / "data_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("status") != "prepared_not_trained" or manifest.get("test_data_loaded") is not False:
        raise ValueError("Unexpected prepared-data status.")
    prepared_config = manifest["config"]
    if json_hash(prepared_config) != manifest["config_sha256"]:
        raise ValueError("Prepared config hash mismatch.")
    for field in DESIGN_FIELDS:
        if field in prepared_config and config.get(field) != prepared_config[field]:
            raise ValueError(f"Training config changes prepared design field: {field}")
    # 逐项验证生成训练索引时记录的源码，训练时另存当前版本的完整清单。
    for relative, expected in manifest["source_files_sha256"].items():
        path = project_path(relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prepared source changed: {relative}")
    names = ("selected_train_indices", "train_pool_indices", "validation_indices", "class_order")
    with np.load(prepared / "data_indices.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(names):
            raise ValueError("Prepared indices have unexpected keys.")
        indices = {name: saved[name].copy() for name in names}
    for name, values in indices.items():
        if values.dtype.kind not in "iu" or values.ndim != 1:
            raise ValueError(f"Invalid integer indices: {name}")
        if indices_hash(values) != manifest["indices_sha256"][name]:
            raise ValueError(f"Prepared index hash mismatch: {name}")
    # No test partition is decoded. Integrity checking can still read test bytes.
    dataset = CIFAR10(root=str(project_path(config.get("data_root", "data"))),
                      train=True, download=False)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if labels.shape != (50000,) or not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 5000)):
        raise ValueError("Expected the complete CIFAR-10 official training partition.")
    pool, validation = stratified_split(labels, config["split_seed"], config["validation_size"])
    selected, order, counts_by_rank = build_long_tailed_indices(
        labels, pool, config["class_order_seed"], config["subset_seed"],
        config["imbalance_ratio"], config["max_samples_per_class"])
    reconstructed = {"selected_train_indices": selected, "train_pool_indices": pool,
                     "validation_indices": validation, "class_order": order}
    if any(not np.array_equal(indices[name], values) for name, values in reconstructed.items()):
        raise ValueError("Prepared split does not reconstruct from the frozen design.")
    if np.intersect1d(selected, validation).size or not np.isin(selected, pool).all():
        raise ValueError("Training/validation overlap or training outside its pool.")
    for name, selected_indices in (("selected_train", selected), ("validation", validation)):
        if _sample_hash(dataset.data, labels, selected_indices) != manifest["sample_sha256"][name]:
            raise ValueError(f"Prepared image/label sample hash mismatch: {name}")
    counts = np.bincount(labels[selected], minlength=10)
    if (counts.tolist() != manifest["selected_train_counts_by_class"]
            or counts_by_rank.tolist() != manifest["selected_train_counts_by_rank"]
            or list(dataset.classes) != manifest["class_names"]
            or order[:3].tolist() != manifest["head3classes"]
            or order[-3:].tolist() != manifest["tail3classes"]):
        raise ValueError("Prepared class metadata mismatch.")
    selected_device = cache_device(config, device)
    info = {
        "name": "CIFAR-10", "prepared_dir": str(prepared),
        "prepared_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_url": manifest["dataset"]["source_url"],
        "selected_train_size": int(len(selected)), "selected_val_size": int(len(validation)),
        "indices_sha256": manifest["indices_sha256"], "sample_sha256": manifest["sample_sha256"],
        "selected_train_class_counts": counts.tolist(),
        "selected_val_class_counts": np.bincount(labels[validation], minlength=10).tolist(),
        "class_order": order.tolist(), "head3classes": order[:3].tolist(), "tail3classes": order[-3:].tolist(),
        "test_loaded_during_training": False, "test_samples_deserialized": False,
        "reader_integrity_check": manifest["dataset"]["reader_integrity_check"],
        "validation_origin": "stratified holdout of official train, not official validation",
        "cache_device": str(selected_device),
    }
    return (_cache(dataset, selected, selected_device), _cache(dataset, validation, selected_device),
            list(dataset.classes), info)


def metrics_with_groups(labels: np.ndarray, predictions: np.ndarray, class_names: list[str],
                        head_classes: list[int], tail_classes: list[int]) -> dict[str, Any]:
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.ndim != 1 or predictions.shape != labels.shape or not len(labels):
        raise ValueError("Metrics require nonempty equally sized label/prediction vectors.")
    n = len(class_names)
    if (labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= n) or np.any(predictions < 0)
            or np.any(predictions >= n)):
        raise ValueError("Labels/predictions must be valid class integers.")
    for group in (head_classes, tail_classes):
        if not group or len(set(group)) != len(group) or any(c < 0 or c >= n for c in group):
            raise ValueError("Invalid head/tail class group.")
    if set(head_classes) & set(tail_classes):
        raise ValueError("Head and tail groups must be disjoint.")
    result = classification_metrics(labels, predictions, class_names)
    recall = np.asarray([row["recall"] for row in result["per_class"]])
    result.update(head_recall=float(recall[head_classes].mean()),
                  tail_recall=float(recall[tail_classes].mean()),
                  head_classes=list(head_classes), tail_classes=list(tail_classes),
                  group_metric_definition="arithmetic mean of per-class recalls in the predefined group")
    return result


@torch.inference_mode()
def evaluate_batches(model: torch.nn.Module, data: TensorImages, preprocessor: BatchPreprocessor,
                     batch_size: int, device: torch.device, amp_enabled: bool,
                     class_names: list[str], head_classes: list[int], tail_classes: list[int],
                     collect_predictions: bool = False) -> dict[str, Any]:
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    labels_all, predictions_all, probabilities_all = [], [], []
    for raw_images, labels in data.batches(batch_size, device):
        images = preprocessor(raw_images, training=False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
        logits = logits.float()
        total_loss += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").double()
        labels_all.append(labels.cpu().numpy())
        predictions_all.append(logits.argmax(1).cpu().numpy())
        if collect_predictions:
            probabilities_all.append(logits.softmax(1).cpu().numpy())
    result = metrics_with_groups(np.concatenate(labels_all), np.concatenate(predictions_all),
                                 class_names, head_classes, tail_classes)
    result["loss"] = total_loss.item() / len(data)
    result["loss_definition"] = "unweighted mean cross entropy"
    if collect_predictions:
        result["probabilities"] = np.concatenate(probabilities_all)
    return result


def is_better_checkpoint(validation: dict[str, Any], best_f1: float, best_loss: float) -> bool:
    return (validation["macro_f1"] > best_f1
            or (validation["macro_f1"] == best_f1 and validation["loss"] < best_loss))
