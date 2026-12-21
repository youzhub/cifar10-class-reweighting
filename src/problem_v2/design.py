"""轻量 CNN 的类别重加权方案：数学定义及可独立验证的辅助函数。

静态和渐进两组共用按类别频数计算的目标权重，仅引入时机不同。
epoch 从 1 开始；加权损失始终除以批量样本数，而非批量权重之和。
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

METHODS = ("plain_ce", "static_reweight", "progressive_reweight")


def class_sample_counts(num_classes: int = 10, max_samples_per_class: int = 4500,
                        imbalance_ratio: float = 10.0) -> np.ndarray:
    """按从多数到少数的排名生成 round(Nmax * ratio**(-r/(C-1)))。"""
    if num_classes < 2 or int(num_classes) != num_classes:
        raise ValueError("类别数必须是至少为 2 的整数。")
    if max_samples_per_class <= 0 or int(max_samples_per_class) != max_samples_per_class:
        raise ValueError("最大类别样本数必须为正整数。")
    if not np.isfinite(imbalance_ratio) or imbalance_ratio < 1:
        raise ValueError("不均衡比例必须为大于等于 1 的有限数。")
    ranks = np.arange(int(num_classes), dtype=np.float64)
    counts = np.rint(max_samples_per_class *
                     imbalance_ratio ** (-ranks / (num_classes - 1))).astype(np.int64)
    if np.any(counts < 1):
        raise ValueError("各类均须保留至少一个训练样本。")
    return counts


def _valid_counts(counts: np.ndarray | list[int]) -> np.ndarray:
    result = np.asarray(counts, dtype=np.float64)
    if (result.ndim != 1 or result.size < 2 or not np.isfinite(result).all()
            or np.any(result <= 0) or np.any(result != np.floor(result))):
        raise ValueError("counts 必须是一维、每类为正整数的样本数。")
    return result


def target_class_weights(counts: np.ndarray | list[int], power: float = 0.5
                         ) -> np.ndarray:
    """w_c = n_c^(-p) / [sum(n_c*n_c^(-p)) / sum(n_c)]，故 E_train[w]=1。"""
    values = _valid_counts(counts)
    if not np.isfinite(power) or power < 0:
        raise ValueError("权重指数必须为非负有限数。")
    # 先除以最小计数，使极端计数下的幂运算仍处于稳定范围。
    raw = (values / values.min()) ** (-power)
    return raw / np.dot(values / values.sum(), raw)


def schedule_alpha(epoch: int, warmup_epochs: int = 10,
                   ramp_end_epoch: int = 20) -> float:
    """alpha(e)=clip((e-warmup)/(ramp_end-warmup), 0, 1)，e 从 1 开始。"""
    if epoch < 1 or int(epoch) != epoch:
        raise ValueError("epoch 从 1 开始且必须为整数。")
    if (warmup_epochs < 0 or int(warmup_epochs) != warmup_epochs
            or int(ramp_end_epoch) != ramp_end_epoch or ramp_end_epoch <= warmup_epochs):
        raise ValueError("渐进终点必须是大于非负预热轮数的整数。")
    return float(np.clip((epoch - warmup_epochs) / (ramp_end_epoch - warmup_epochs), 0, 1))


def method_class_weights(method: str, counts: np.ndarray | list[int], epoch: int,
                         power: float = 0.5, warmup_epochs: int = 10,
                         ramp_end_epoch: int = 20) -> np.ndarray:
    """三种方法共用数据和目标权重，只改变权重进入损失的时间。"""
    values = _valid_counts(counts)
    alpha = schedule_alpha(epoch, warmup_epochs, ramp_end_epoch)
    if method == "plain_ce":
        return np.ones_like(values)
    target = target_class_weights(values, power)
    if method == "static_reweight":
        return target
    if method == "progressive_reweight":
        return (1.0 - alpha) + alpha * target
    raise ValueError(f"未知方法：{method}；允许值为 {METHODS}。")


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                           class_weights: np.ndarray | torch.Tensor | list[float]
                           ) -> torch.Tensor:
    """L = mean_i(w[y_i] * CE_i)；不采用 torch 默认的加权均值归一化。"""
    weights = torch.as_tensor(class_weights, dtype=logits.dtype, device=logits.device)
    if (logits.ndim != 2 or weights.ndim != 1 or weights.numel() != logits.shape[1]
            or not bool(torch.isfinite(weights).all()) or bool((weights <= 0).any())):
        raise ValueError("权重必须为与 logits 类别数对应的一维正有限数。")
    if labels.ndim != 1 or labels.numel() != logits.shape[0] or labels.numel() == 0:
        raise ValueError("labels 必须对应一个非空批量。")
    losses = F.cross_entropy(logits, labels, reduction="none")
    return (weights[labels] * losses).mean()
