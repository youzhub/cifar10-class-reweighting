"""固定分层划分和张量批处理；torchvision 仅负责读取官方 CIFAR-10。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10


@dataclass
class TensorImages:
    images: torch.Tensor
    labels: torch.Tensor
    sample_indices: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def batches(self, batch_size: int, device: torch.device,
                generator: torch.Generator | None = None,
                shuffle: bool = False) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        # 排列使用独立的 CPU generator，各实验设置的样本顺序保持一致。
        order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        for start in range(0, len(self), batch_size):
            index = order[start:start + batch_size].to(self.images.device)
            yield self.images[index].to(device), self.labels[index].to(device)


def indices_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def stratified_split(labels: np.ndarray, seed: int = 20261018,
                     validation_size: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(labels)
    if validation_size % len(classes):
        raise ValueError("验证集大小必须能被类别数整除。")
    per_class = validation_size // len(classes)
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for label in classes:
        shuffled = rng.permutation(np.flatnonzero(labels == label))
        if len(shuffled) <= per_class:
            raise ValueError("每类必须同时保留训练和验证样本。")
        validation.append(shuffled[:per_class])
        training.append(shuffled[per_class:])
    return np.sort(np.concatenate(training)), np.sort(np.concatenate(validation))


def cache_device(config: dict[str, Any], training_device: torch.device) -> torch.device:
    request = config.get("cache_data", "auto")
    if request == "auto":
        return training_device
    if request not in ("cpu", "cuda"):
        raise ValueError("cache_data 必须为 auto、cpu 或 cuda。")
    if request == "cuda" and training_device.type != "cuda":
        raise ValueError("CPU 训练不能把数据缓存至 CUDA。")
    return torch.device(request)


def _cache(dataset: CIFAR10, indices: np.ndarray, device: torch.device) -> TensorImages:
    # uint8 缓存避免将完整数据永久展开为 float32。
    images = torch.from_numpy(dataset.data[indices].copy()).permute(0, 3, 1, 2).contiguous()
    targets = torch.as_tensor(np.asarray(dataset.targets)[indices], dtype=torch.long)
    return TensorImages(images.to(device), targets.to(device), indices.copy())


def load_test_data(data_root: Path, device: torch.device, download: bool = False
                   ) -> tuple[TensorImages, list[str]]:
    # 此函数只由独立的 evaluate 命令调用。
    dataset = CIFAR10(root=str(data_root), train=False, download=download)
    return _cache(dataset, np.arange(len(dataset)), device), list(dataset.classes)


class BatchPreprocessor:
    """使用张量运算实现随机裁剪、水平翻转和固定标准化。"""

    def __init__(self, config: dict[str, Any], device: torch.device,
                 generator: torch.Generator | None = None) -> None:
        normalization = config.get("normalization", {})
        self.mean = torch.tensor(normalization.get("mean", [0.4914, 0.4822, 0.4465]),
                                 device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(normalization.get("std", [0.2470, 0.2435, 0.2616]),
                                device=device).view(1, 3, 1, 1)
        if (self.std <= 0).any():
            raise ValueError("标准化 std 必须为正数。")
        augmentation = config.get("augmentation", {})
        self.padding = int(augmentation.get("random_crop_padding", 4))
        if self.padding < 0:
            raise ValueError("裁剪 padding 不可为负数。")
        self.flip = bool(augmentation.get("horizontal_flip", True))
        self.device = device
        self.generator = generator

    def __call__(self, images: torch.Tensor, training: bool) -> torch.Tensor:
        images = images.float().div_(255.0)
        count, _, height, width = images.shape
        if training and self.padding:
            padding = self.padding
            padded = F.pad(images, (padding, padding, padding, padding), value=0)
            # 每张图各采样一个偏移，同一张图的 RGB 通道共用裁剪位置。
            offsets = torch.randint(2 * padding + 1, (count, 2), device=self.device,
                                    generator=self.generator)
            yy = offsets[:, 0, None, None] + torch.arange(height, device=self.device)[None, :, None]
            xx = offsets[:, 1, None, None] + torch.arange(width, device=self.device)[None, None, :]
            nn = torch.arange(count, device=self.device)[:, None, None]
            images = padded.permute(0, 2, 3, 1)[nn, yy, xx].permute(0, 3, 1, 2).contiguous()
        if training and self.flip:
            flip = torch.rand(count, device=self.device, generator=self.generator) < 0.5
            images = torch.where(flip[:, None, None, None], images.flip(-1), images)
        return images.sub_(self.mean).div_(self.std)
