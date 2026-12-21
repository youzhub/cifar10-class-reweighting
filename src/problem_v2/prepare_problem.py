"""只准备 CIFAR-10 可控长尾训练子集、数学方案及分布图，不训练模型。

示例：python -m src.problem_v2.prepare_problem --config configs/problem_v2.json
      --output-dir outputs/problem_v2/design_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from torchvision.datasets import CIFAR10

from ..common import DATASET_URL, PROJECT_ROOT, json_hash, project_path, utc_now, write_json
from ..data import indices_hash, stratified_split
from .design import METHODS, class_sample_counts, method_class_weights, target_class_weights


def _strict_integer(value: Any, name: str, minimum: int = 0) -> int:
    """JSON 整数字段不接受布尔值、浮点数或字符串，避免记录值与执行值不同。"""
    if type(value) is not int or value < minimum:
        raise ValueError(f"配置 {name} 必须为大于等于 {minimum} 的整数；不接受布尔值或浮点数。")
    return value


def _integer_settings(config: dict[str, Any]) -> tuple[dict[str, int], list[int]]:
    defaults = {"validation_size": 5000, "split_seed": 20261018,
                "max_samples_per_class": 4500, "class_order_seed": 103,
                "subset_seed": 104, "epochs": 30, "warmup_epochs": 10,
                "ramp_end_epoch": 20}
    positive = {"validation_size", "max_samples_per_class", "epochs", "ramp_end_epoch"}
    values = {name: _strict_integer(config.get(name, default), name,
                                    1 if name in positive else 0)
              for name, default in defaults.items()}
    seeds = config.get("seeds", [0, 1, 2])
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("配置 seeds 必须为非空整数列表。")
    seeds = [_strict_integer(seed, f"seeds[{index}]") for index, seed in enumerate(seeds)]
    if len(set(seeds)) != len(seeds):
        raise ValueError("配置 seeds 不可包含重复种子。")
    # 在生成固定划分前校验训练配置的整数参数。
    if "batch_size" in config:
        _strict_integer(config["batch_size"], "batch_size", 1)
    if "model" in config:
        if not isinstance(config["model"], dict):
            raise ValueError("配置 model 必须是 JSON 对象。")
        if "channels" in config["model"]:
            channels = config["model"]["channels"]
            if not isinstance(channels, list) or not channels:
                raise ValueError("配置 model.channels 必须为非空正整数列表。")
            for index, channel in enumerate(channels):
                _strict_integer(channel, f"model.channels[{index}]", 1)
    return values, seeds


def build_long_tailed_indices(labels: np.ndarray, train_pool_indices: np.ndarray,
                              class_order_seed: int = 103, subset_seed: int = 104,
                              imbalance_ratio: float = 10.0,
                              max_samples_per_class: int = 4500
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """独立决定类别排名和抽样；返回原始索引，标签始终保持 0..9。"""
    labels = np.asarray(labels, dtype=np.int64)
    pool = np.asarray(train_pool_indices, dtype=np.int64)
    if (labels.ndim != 1 or pool.ndim != 1 or not len(pool)
            or np.unique(pool).size != pool.size or np.any(pool < 0)
            or np.any(pool >= labels.size)):
        raise ValueError("训练池必须包含有效且不重复的原始样本索引。")
    if not np.array_equal(np.unique(labels[pool]), np.arange(10)):
        raise ValueError("训练池须保留原始标签 0..9 的全部十个类别。")
    counts_by_rank = class_sample_counts(10, max_samples_per_class, imbalance_ratio)
    class_order = np.random.default_rng(class_order_seed).permutation(10)
    rank_for_class = np.argsort(class_order)
    rng = np.random.default_rng(subset_seed)
    selected = []
    # 按原始类别顺序抽样；类别排名的随机源不参与样本抽样。
    for class_index in range(10):
        candidates = np.sort(pool[labels[pool] == class_index])
        count = int(counts_by_rank[rank_for_class[class_index]])
        if count > candidates.size:
            raise ValueError(f"类别 {class_index} 只有 {candidates.size} 个候选，无法抽取 {count} 个。")
        selected.append(rng.permutation(candidates)[:count])
    return np.sort(np.concatenate(selected)), class_order, counts_by_rank


def _sample_hash(images: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> str:
    """固定原始索引升序，依次哈希索引、uint8 图像及 int64 标签。"""
    digest = hashlib.sha256()
    digest.update(np.asarray(indices, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(images[indices], dtype=np.uint8).tobytes())
    digest.update(np.asarray(labels[indices], dtype="<i8").tobytes())
    return digest.hexdigest()


def _save_figures(output: Path, class_names: list[str], class_order: np.ndarray,
                  pool_counts: np.ndarray, selected_counts: np.ndarray,
                  validation_counts: np.ndarray, config: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ticks = [f"{int(c)}: {class_names[int(c)]}" for c in class_order]
    positions = np.arange(10)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    width = 0.26
    ax.bar(positions - width, pool_counts[class_order], width, label="Training pool (45,000)",
           color="#a8b9ca")
    bars = ax.bar(positions, selected_counts[class_order], width,
                  label=f"Long-tailed training subset ({int(selected_counts.sum()):,})", color="#176b87")
    ax.bar(positions + width, validation_counts[class_order], width,
           label="Held-out validation (5,000)", color="#e5aa4f")
    ax.bar_label(bars, fontsize=8, padding=3)
    ax.set_xticks(positions, ticks, rotation=30, ha="right")
    ax.set_ylabel("Samples")
    ax.set_xlabel("Fixed class order: most to least frequent (original labels retained)")
    ax.set_title("CIFAR-10: controlled 10:1 imbalance in the training subset")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, float(pool_counts.max()) * 1.22)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "class_distribution.png", dpi=180)
    plt.close(fig)

    epochs = config.get("epochs", 30)
    power = float(config.get("weight_power", 0.5))
    warmup = config.get("warmup_epochs", 10)
    ramp_end = config.get("ramp_end_epoch", 20)
    x = np.arange(1, epochs + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 10))
    for ax, method in zip(axes, METHODS):
        values = np.stack([method_class_weights(method, selected_counts, int(epoch), power,
                                                 warmup, ramp_end) for epoch in x])
        for rank, class_index in enumerate(class_order):
            ax.plot(x, values[:, class_index], color=colors[rank], lw=1.7,
                    label=f"rank {rank + 1}: {class_names[int(class_index)]}")
        ax.axvline(warmup, color="gray", ls=":", lw=1)
        ax.axvline(ramp_end, color="gray", ls=":", lw=1)
        ax.set_title(method.replace("_", " "))
        ax.set_xlabel("Epoch (starts at 1)")
        ax.set_xlim(1, epochs)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Class weight")
    axes[2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Predefined weights: mean(weight) under training distribution = 1 at every epoch")
    fig.tight_layout()
    fig.savefig(output / "weight_schedule.png", dpi=180)
    plt.close(fig)


def prepare_problem(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """读取官方训练缓存，保留固定验证集，输出可审计的数据定义证据。"""
    config_file, output = project_path(config_path), project_path(output_dir)
    # 不覆盖任何已有目录，即使目录为空；失败时保留证据供人工检查。
    if output.exists():
        raise FileExistsError(f"输出位置已存在，请使用新的目录：{output}")
    config = json.loads(config_file.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("配置必须是 JSON 对象。")
    integers, training_seeds = _integer_settings(config)
    if integers["validation_size"] != 5000:
        raise ValueError("此方案固定从官方训练集留出 5000 张分层验证图像。")
    if integers["split_seed"] != 20261018:
        raise ValueError("此方案固定复用 split_seed=20261018 的 45,000/5,000 划分。")
    if float(config.get("imbalance_ratio", 10)) != 10:
        raise ValueError("此阶段预先定义的长尾比例为 10:1。")
    if integers["max_samples_per_class"] != 4500:
        raise ValueError("此阶段多数类固定为 4500 张。")
    if list(config.get("methods", METHODS)) != list(METHODS):
        raise ValueError(f"此方案的方法及次序固定为 {METHODS}。")
    if integers["ramp_end_epoch"] <= integers["warmup_epochs"]:
        raise ValueError("权重渐进终点必须晚于预热轮数。")
    if integers["epochs"] < integers["ramp_end_epoch"]:
        raise ValueError("总轮数不可短于权重渐进终点。")
    data_root = project_path(config.get("data_root", "data"))
    # 只解码官方训练图像和标签，不下载、不进行测试评价。
    # torchvision 的完整性检查可能读取 test_batch 字节计算 MD5；这不是解码测试样本。
    dataset = CIFAR10(root=str(data_root), train=True, download=False)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if labels.shape != (50000,) or not np.array_equal(np.bincount(labels, minlength=10),
                                                                  np.full(10, 5000)):
        raise ValueError("需要完整且每类 5000 张的官方 CIFAR-10 训练缓存。")
    train_pool, validation = stratified_split(labels, seed=20261018, validation_size=5000)
    selected, class_order, counts_by_rank = build_long_tailed_indices(
        labels, train_pool, integers["class_order_seed"],
        integers["subset_seed"], float(config.get("imbalance_ratio", 10)),
        integers["max_samples_per_class"])
    counts = np.bincount(labels[selected], minlength=10)
    pool_counts = np.bincount(labels[train_pool], minlength=10)
    validation_counts = np.bincount(labels[validation], minlength=10)
    weights = target_class_weights(counts, float(config.get("weight_power", 0.5)))
    # 先验证时间定义；避免不合法配置在写图过程中才暴露。
    method_class_weights("progressive_reweight", counts, 1,
                         float(config.get("weight_power", 0.5)),
                         integers["warmup_epochs"], integers["ramp_end_epoch"])
    indices = {"selected_train_indices": selected, "train_pool_indices": train_pool,
               "validation_indices": validation, "class_order": class_order}
    sources = sorted(p for p in (PROJECT_ROOT / "src").rglob("*.py")
                     if "__pycache__" not in p.parts)
    manifest: dict[str, Any] = {
        "status": "prepared_not_trained", "prepared_at_utc": utc_now(),
        "problem": "How can a lightweight CNN account for minority classes under class imbalance?",
        "scope": "Training split, class counts and weighting schedule for CIFAR-10.",
        "test_data_loaded": False, "training_executed": False,
        "test_data_loaded_definition": "No test samples or labels are deserialized; this does not claim zero test-file byte access during reader integrity checks.",
        "test_evaluation_executed": False,
        "dataset": {"name": "CIFAR-10", "source_url": DATASET_URL,
                    "data_root": str(data_root), "official_partition_loaded": "train",
                    "download": False, "official_training_size": 50000,
                    "reader_integrity_check": "torchvision may read test_batch file bytes to verify its MD5, even with train=True; no test samples/labels are decoded or evaluated.",
                    "validation_origin": "stratified holdout from official training partition; not official validation"},
        "seeds": {"split_seed": 20261018,
                  "class_order_seed": integers["class_order_seed"],
                  "subset_seed": integers["subset_seed"],
                  "future_training_seeds": training_seeds},
        "effective_integer_settings": integers,
        "shared_subset_for_all_methods_and_training_seeds": True,
        "class_names": list(dataset.classes), "labels_remapped": False,
        "class_order_most_to_least_frequent": class_order.tolist(),
        "head3classes": class_order[:3].tolist(), "tail3classes": class_order[-3:].tolist(),
        "train_pool_size": int(train_pool.size), "selected_train_size": int(selected.size),
        "validation_size": int(validation.size),
        "train_pool_counts_by_class": pool_counts.tolist(),
        "selected_train_counts_by_class": counts.tolist(),
        "selected_train_counts_by_rank": counts_by_rank.tolist(),
        "validation_counts_by_class": validation_counts.tolist(),
        "realized_imbalance_ratio": float(counts.max() / counts.min()),
        "target_weights_by_class": weights.tolist(),
        "target_weights_by_rank": weights[class_order].tolist(),
        "expected_weight_under_training_distribution": float(np.dot(counts, weights) / counts.sum()),
        "weight_normalization": "sum(n_c * w_c) / sum(n_c) = 1; not arithmetic class mean",
        "loss_definition": "mean_i(w_epoch[y_i] * cross_entropy_i); divide by batch size",
        "count_definition": "round(4500 * 10 ** (-rank / 9)); rank=0..9",
        "alpha_definition": "clip((epoch - warmup_epochs) / (ramp_end_epoch - warmup_epochs), 0, 1); epoch starts at 1",
        "progressive_weight_definition": "(1 - alpha_epoch) + alpha_epoch * target_weight",
        "indices_sha256": {name: indices_hash(value) for name, value in indices.items()},
        "sample_sha256": {"selected_train": _sample_hash(dataset.data, labels, selected),
                          "validation": _sample_hash(dataset.data, labels, validation)},
        "sample_hash_definition": "original indices as little-endian int64, then contiguous uint8 image bytes, then little-endian int64 labels; ascending original index",
        "config": config, "config_sha256": json_hash(config),
        "source_files_sha256": {p.relative_to(PROJECT_ROOT).as_posix():
                                 hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "interpretation_limit": "Figures establish the constructed class distribution and predefined weights only; minority-class performance has not been measured.",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "data_indices.npz", **indices)
    _save_figures(output, list(dataset.classes), class_order, pool_counts, counts,
                  validation_counts, config)
    write_json(output / "data_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare controlled imbalance and weights; no training.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    manifest = prepare_problem(args.config, args.output_dir)
    print(json.dumps({"status": manifest["status"], "output_dir": str(project_path(args.output_dir)),
                      "selected_train_size": manifest["selected_train_size"],
                      "class_order": manifest["class_order_most_to_least_frequent"],
                      "test_data_loaded": manifest["test_data_loaded"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
