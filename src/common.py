"""路径、可复现性、模型证据与预测文件等公共工具。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://www.cs.toronto.edu/~kriz/cifar.html"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def project_path(value: str | Path) -> Path:
    """所有写入和数据缓存均限制在项目根目录内。"""
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"路径必须位于项目内：{PROJECT_ROOT}")
    return path


def json_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def choose_device(request: str) -> torch.device:
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(request)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device 只能是 cpu、cuda 或 auto。")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 PyTorch 无法使用 CUDA。")
    return device


def seed_everything(seed: int, deterministic: bool) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()}


def parameter_delta(model: torch.nn.Module,
                    initial_parameters: dict[str, torch.Tensor]) -> dict[str, Any]:
    squared_delta, squared_initial = 0.0, 0.0
    changed_parameters = 0
    for name, parameter in model.named_parameters():
        initial = initial_parameters[name].double()
        current = parameter.detach().cpu().double()
        squared_delta += (current - initial).square().sum().item()
        squared_initial += initial.square().sum().item()
        changed_parameters += int(not torch.equal(current, initial))
    norm = squared_delta ** 0.5
    return {"parameter_delta_l2": norm,
            "initial_parameter_l2": squared_initial ** 0.5,
            "relative_parameter_delta_l2": norm / max(squared_initial ** 0.5, 1e-30),
            "changed_parameter_tensors": changed_parameters}


def environment_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update({"gpu_name": props.name, "gpu_total_memory_bytes": props.total_memory,
                     "gpu_compute_capability": [props.major, props.minor]})
    return info


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def classification_metrics(labels: np.ndarray, predictions: np.ndarray,
                           class_names: list[str]) -> dict[str, Any]:
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    true_positive = matrix.diagonal().astype(np.float64)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive),
                       where=support > 0)
    precision = np.divide(true_positive, predicted_count, out=np.zeros_like(true_positive),
                          where=predicted_count > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(true_positive), where=precision + recall > 0)
    return {"sample_count": int(len(labels)),
            "accuracy": float(np.mean(labels == predictions)),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist(),
            "confusion_matrix_axes": {"rows": "true_label", "columns": "pred_label"},
            "per_class": [
                {"class_index": i, "class_name": name, "support": int(support[i]),
                 "precision": float(precision[i]), "recall": float(recall[i]),
                 "f1": float(f1[i])}
                for i, name in enumerate(class_names)
            ]}


def write_predictions(path: Path, sample_indices: np.ndarray, labels: np.ndarray,
                      probabilities: np.ndarray, class_names: list[str]) -> None:
    predictions = probabilities.argmax(axis=1)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "true_label", "pred_label", "confidence",
                         "true_class", "pred_class"] + [f"prob_{c}" for c in class_names])
        for index, true, pred, probs in zip(sample_indices, labels, predictions, probabilities):
            writer.writerow([int(index), int(true), int(pred), float(probs[pred]),
                             class_names[int(true)], class_names[int(pred)]] +
                            [float(p) for p in probs])
