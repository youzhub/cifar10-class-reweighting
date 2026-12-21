"""用 PyTorch 基础层自行搭建的小卷积网络，不调用现成分类模型。"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class SmallCNN(nn.Module):
    """三组卷积：逐步减少空间尺寸，最后输出十类 logits。"""

    def __init__(self, channels: list[int] | tuple[int, ...] = (32, 64, 128),
                 dropout: float = 0.2, num_classes: int = 10) -> None:
        super().__init__()
        if len(channels) != 3 or any(int(c) <= 0 for c in channels):
            raise ValueError("channels 必须包含三个正整数。")
        if not 0 <= dropout < 1:
            raise ValueError("dropout 必须位于 [0, 1)。")
        blocks: list[nn.Module] = []
        in_channels = 3
        for width in channels:
            # BN 已有可学习偏移，所以卷积无需另加 bias。
            blocks.extend([
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ])
            in_channels = width
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.Dropout(dropout),
                                        nn.Linear(channels[-1], num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 交叉熵直接接收 logits；训练时不提前使用 softmax。
        features = self.features(images)
        return self.classifier(features.mean(dim=(-2, -1)))


def build_model(config: dict[str, Any]) -> SmallCNN:
    return SmallCNN(channels=config.get("channels", [32, 64, 128]),
                    dropout=float(config.get("dropout", 0.2)),
                    num_classes=int(config.get("num_classes", 10)))
