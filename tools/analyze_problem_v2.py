"""核对九次训练和测试预测，导出分类指标、配对差值与图表。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import PROJECT_ROOT, project_path, utc_now, write_json
from src.problem_v2.design import METHODS
from src.problem_v2.evaluate import file_hash, read_json
from tools.run_problem_v2 import verify_all_training

LABELS = {"plain_ce": "Plain CE", "static_reweight": "Static weighting",
          "progressive_reweight": "Progressive weighting"}
CN_LABELS = {"plain_ce": "普通训练", "static_reweight": "静态加权",
             "progressive_reweight": "渐进加权"}
COLORS = {"plain_ce": "#3973AC", "static_reweight": "#D98435",
          "progressive_reweight": "#369979"}
METRICS = ("macro_f1", "tail_recall", "head_recall", "accuracy")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("不允许导出空汇总表。")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("样本标准差需要至少两个有限观测。")
    return float(values.mean()), float(values.std(ddof=1))


def normalized_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """组指标名称在导出中固定为 head_recall/tail_recall。"""
    result = dict(metrics)
    for group in ("head", "tail"):
        if f"{group}_recall" not in result:
            for alternative in (f"{group}_mean_recall", f"{group}3_recall"):
                if alternative in result:
                    result[f"{group}_recall"] = result[alternative]
                    break
    return result


def verify_test_files(test_dir: Path, run_dir: Path, run: dict,
                      class_names: list[str], head: list[int], tail: list[int]
                      ) -> tuple[dict, list[dict[str, str]], np.ndarray]:
    """从 CSV 概率重算指标；不读取 CIFAR 图像或调用模型。"""
    from src.problem_v2.runtime import metrics_with_groups
    manifest = read_json(test_dir / "test_manifest.json")
    metrics = normalized_metrics(read_json(test_dir / "test_metrics.json"))
    if (manifest.get("status") != "completed" or manifest.get("test_data_loaded") is not True or
            manifest.get("all_nine_training_completed_before_test") is not True or
            manifest.get("test_used_for_model_selection") is not False):
        raise ValueError("测试评价的完成状态或训练门槛记录无效。")
    for name in ("test_predictions", "test_metrics"):
        suffix = "csv" if name == "test_predictions" else "json"
        if file_hash(test_dir / f"{name}.{suffix}") != manifest.get(f"{name}_sha256"):
            raise ValueError(f"测试文件哈希不一致：{test_dir}/{name}")
    checkpoint_sha = file_hash(run_dir / "best.pt")
    if any(value != checkpoint_sha for value in
           (manifest.get("checkpoint_sha256"), metrics.get("checkpoint_sha256"),
            run.get("checkpoint_sha256", {}).get("best.pt"))):
        raise ValueError("测试 checkpoint 与训练最佳 checkpoint 哈希不一致。")
    for metadata in (manifest, metrics):
        if (metadata.get("purpose") != "formal" or metadata.get("split") != "official_test" or
                metadata.get("method") != run["method"] or metadata.get("seed") != run["seed"] or
                metadata.get("config_sha256") != run["config_sha256"] or
                metadata.get("checkpoint_epoch") != run["best_epoch"]):
            raise ValueError("测试元数据与训练清单不一致。")
    rows = read_csv(test_dir / "test_predictions.csv")
    indices = np.asarray([int(row["sample_index"]) for row in rows])
    labels = np.asarray([int(row["true_label"]) for row in rows])
    predictions = np.asarray([int(row["pred_label"]) for row in rows])
    probabilities = np.asarray([[float(row[f"prob_{name}"]) for name in class_names] for row in rows])
    if (not np.array_equal(indices, np.arange(10000)) or probabilities.shape != (10000, 10) or
            not np.isfinite(probabilities).all() or np.any(probabilities < 0) or
            np.any(probabilities > 1) or
            not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0) or
            not np.array_equal(probabilities.argmax(axis=1), predictions) or
            np.any(labels < 0) or np.any(labels >= 10) or
            not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 1000))):
        raise ValueError("测试预测不含完整、合法的官方测试样本与概率。")
    if not np.allclose([float(row["confidence"]) for row in rows],
                       probabilities.max(axis=1), atol=1e-7, rtol=0):
        raise ValueError("置信度与预测概率不一致。")
    actual = normalized_metrics(metrics_with_groups(labels, predictions, class_names, head, tail))
    for metric in METRICS:
        if not math.isclose(float(metrics[metric]), float(actual[metric]), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"{metric} 与原始逐图预测重算不同。")
    if (not np.array_equal(metrics["confusion_matrix"], actual["confusion_matrix"]) or
            metrics["sample_count"] != 10000):
        raise ValueError("混淆矩阵或样本数与预测文件不符。")
    for saved, computed in zip(metrics["per_class"], actual["per_class"]):
        for metric in ("recall", "precision", "f1", "support"):
            if not math.isclose(float(saved[metric]), float(computed[metric]), abs_tol=1e-12, rel_tol=0):
                raise ValueError("逐类识别指标与预测文件不一致。")
    return metrics, rows, labels


def summarize(per_run: list[dict]) -> tuple[list[dict], list[dict]]:
    summary, paired = [], []
    for method in METHODS:
        records = [row for row in per_run if row["method"] == method]
        if sorted(row["seed"] for row in records) != [0, 1, 2]:
            raise ValueError("汇总必须包含全部三种子，不能选择最好一次。")
        record = {"method": method, "seeds": "0;1;2", "n": 3}
        for metric in METRICS:
            record[f"{metric}_mean"], record[f"{metric}_sample_std"] = mean_std([r[metric] for r in records])
        summary.append(record)
    for treatment, reference in (("static_reweight", "plain_ce"),
                                 ("progressive_reweight", "plain_ce"),
                                 ("progressive_reweight", "static_reweight")):
        lookup = {(r["method"], r["seed"]): r for r in per_run}
        for metric in METRICS:
            differences = [lookup[treatment, seed][metric] - lookup[reference, seed][metric]
                           for seed in (0, 1, 2)]
            mean, std = mean_std(differences)
            paired.append({"comparison": f"{treatment}_minus_{reference}", "metric": metric,
                           "seed0_difference": differences[0], "seed1_difference": differences[1],
                           "seed2_difference": differences[2], "difference_mean": mean,
                           "difference_sample_std": std,
                           "difference_mean_percentage_points": mean * 100,
                           "difference_sample_std_percentage_points": std * 100})
    return summary, paired


def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_curves(histories: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for axis, key, title in zip(axes, ("train_macro_f1", "val_macro_f1"),
                                ("Training macro-F1 (augmented)", "Validation macro-F1")):
        for method in METHODS:
            arrays = np.asarray([[float(row[key]) for row in histories[method, seed]] for seed in (0, 1, 2)])
            mean, std = arrays.mean(axis=0), arrays.std(axis=0, ddof=1)
            epochs = np.arange(1, len(mean) + 1)
            axis.plot(epochs, mean, color=COLORS[method], label=LABELS[method], linewidth=1.8)
            axis.fill_between(epochs, mean - std, mean + std, color=COLORS[method], alpha=.13)
        axis.set(xlabel="Epoch", ylabel="Macro-F1", title=title, ylim=(0, 1))
        axis.axvline(10, color="gray", linestyle=":", linewidth=1)
        axis.axvline(20, color="gray", linestyle=":", linewidth=1)
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Same model and subset; mean +/- sample SD over seeds 0, 1, 2")
    save_figure(figure, path)


def plot_recalls(tests: dict, class_names: list[str], order: list[int], summary: list, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), constrained_layout=True,
                                gridspec_kw={"width_ratios": [1.6, 1]})
    positions = np.arange(10)
    for offset, method in enumerate(METHODS):
        arrays = np.asarray([[tests[method, seed]["per_class"][index]["recall"] for index in order]
                             for seed in (0, 1, 2)])
        axes[0].errorbar(positions + (offset - 1) * .12, arrays.mean(axis=0),
                         yerr=arrays.std(axis=0, ddof=1), label=LABELS[method],
                         color=COLORS[method], marker="o", markersize=4, capsize=3)
    axes[0].set(xticks=positions, xticklabels=[class_names[c] for c in order],
                ylabel="Recall", ylim=(0, 1), title="Classes ordered by training frequency: head to tail")
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.2)
    lookup = {row["method"]: row for row in summary}
    for offset, method in enumerate(METHODS):
        record = lookup[method]
        axes[1].bar(np.arange(2) + (offset - 1) * .23,
                     [record[f"{g}_recall_mean"] for g in ("head", "tail")],
                     yerr=[record[f"{g}_recall_sample_std"] for g in ("head", "tail")],
                     width=.21, capsize=3, color=COLORS[method], label=LABELS[method])
    axes[1].set(xticks=[0, 1], xticklabels=["Head (3 classes)", "Tail (3 classes)"],
                ylabel="Mean class recall", ylim=(0, 1), title="Predefined head/tail groups")
    axes[1].grid(axis="y", alpha=.2)
    figure.suptitle("Official test recognition: mean +/- sample SD, n=3 seeds")
    save_figure(figure, path)


def plot_confusions(tests: dict, class_names: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 5), constrained_layout=True)
    for axis, method in zip(axes, METHODS):
        matrix = np.asarray(tests[method, 0]["confusion_matrix"]) / 1000
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for row in range(10):
            for column in range(10):
                if matrix[row, column] >= .01:
                    axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center",
                              fontsize=6, color="white" if matrix[row, column] > .55 else "black")
        axis.set(xticks=np.arange(10), yticks=np.arange(10), xticklabels=class_names,
                 yticklabels=class_names, title=f"{LABELS[method]} | seed 0",
                 xlabel="Predicted class", ylabel="True class")
        plt.setp(axis.get_xticklabels(), rotation=55, ha="right", fontsize=7)
        plt.setp(axis.get_yticklabels(), fontsize=7)
    figure.colorbar(image, ax=list(axes), label="Recall fraction within true class", shrink=.8)
    save_figure(figure, path)


def plot_examples(images: np.ndarray, predictions: dict, class_names: list[str], path: Path) -> dict:
    """固定前六张；失败例按每方法原编号排序取前两张，绝不挑好看样本。"""
    figure, axes = plt.subplots(2, 6, figsize=(18, 7), constrained_layout=True)
    for index in range(6):
        axis = axes[0, index]
        axis.imshow(images[index], interpolation="nearest")
        true = class_names[int(predictions["plain_ce"][index]["true_label"])]
        text = [f"Test #{index} | true: {true}"]
        for method in METHODS:
            pred = int(predictions[method][index]["pred_label"])
            text.append(f"{LABELS[method]}: {class_names[pred]}")
        axis.set_title("\n".join(text), fontsize=8)
        axis.axis("off")
    failures = {}
    for method_index, method in enumerate(METHODS):
        errors = [row for row in predictions[method] if row["true_label"] != row["pred_label"]][:2]
        failures[method] = [int(row["sample_index"]) for row in errors]
        for offset in range(2):
            axis = axes[1, method_index * 2 + offset]
            if offset < len(errors):
                row = errors[offset]
                index = int(row["sample_index"])
                axis.imshow(images[index], interpolation="nearest")
                axis.set_title(f"{LABELS[method]} error #{index}\n"
                               f"true: {row['true_class']} | pred: {row['pred_class']}\n"
                               f"confidence: {float(row['confidence']):.2f}", fontsize=8)
            axis.axis("off")
    figure.suptitle("Seed 0 | top: first six official test images; bottom: first two errors per method")
    save_figure(figure, path)
    return {"fixed_examples": list(range(6)), "first_errors_by_method": failures}


def analyze(suite_dir: str | Path, report_dir: str | Path) -> Path:
    suite_dir, report_dir = project_path(suite_dir), project_path(report_dir)
    suite, runs = verify_all_training(suite_dir, check_sources=False)
    if suite.get("status") != "completed" or any(e.get("test_status") != "completed" for e in suite["runs"]):
        raise ValueError("九次训练与独立测试全部完成后才能汇总。")
    if report_dir.exists():
        raise FileExistsError("分析输出目录已存在，不覆盖已有结论与证据。")
    prepared = read_json(project_path(suite["prepared_dir"]) / "data_manifest.json")
    names, head, tail = prepared["class_names"], prepared["head3classes"], prepared["tail3classes"]
    per_run, evidence, tests, predictions, histories, label_hashes = [], [], {}, {}, {}, set()
    audit_files = {}
    for entry, run in zip(suite["runs"], runs):
        method, seed = entry["method"], entry["seed"]
        run_dir = project_path(entry["run_dir"])
        test_dir = project_path(entry.get("test_dir", str(run_dir / "test")))
        metrics, rows, labels = verify_test_files(test_dir, run_dir, run, names, head, tail)
        label_hashes.add(hashlib.sha256(np.asarray(labels, dtype="<i8").tobytes()).hexdigest())
        tests[method, seed] = metrics
        if seed == 0:
            predictions[method] = rows
        history = read_csv(run_dir / "history.csv")
        if [int(r["epoch"]) for r in history] != list(range(1, int(suite["config"]["epochs"]) + 1)):
            raise ValueError("训练记录缺少连续、完整的预设轮次。")
        best_row = min(history, key=lambda r: (-float(r["val_macro_f1"]), float(r["val_loss"]), int(r["epoch"])))
        if int(best_row["epoch"]) != run["best_epoch"]:
            raise ValueError("checkpoint 不是按验证 macro-F1 / 无权重CE 预定规则选取。")
        histories[method, seed] = history
        per_run.append({"method": method, "seed": seed,
                        **{key: metrics[key] for key in METRICS},
                        "best_epoch": run["best_epoch"], "run_dir": entry["run_dir"]})
        training = run["training_evidence"]
        evidence.append({"method": method, "seed": seed,
                         "epochs": run["epochs_completed"], "optimizer_steps": run["optimizer_steps"],
                         "skipped_amp_steps": run.get("skipped_amp_steps", 0),
                         "parameter_delta_l2": training["parameter_delta_l2"],
                         "initial_state_sha256": run["initial_model_state_sha256"],
                         "final_state_sha256": run["final_model_state_sha256"],
                         "best_checkpoint_sha256": file_hash(run_dir / "best.pt"),
                         "wall_seconds": run.get("wall_seconds"),
                         "epoch_seconds_mean": run.get("epoch_seconds_mean"),
                         "peak_vram_allocated_bytes": run.get("peak_vram_allocated_bytes")})
        for path in (run_dir / "run_manifest.json", run_dir / "history.csv", run_dir / "best.pt",
                     test_dir / "test_manifest.json", test_dir / "test_metrics.json", test_dir / "test_predictions.csv"):
            audit_files[path.relative_to(PROJECT_ROOT).as_posix()] = file_hash(path)
    if len(label_hashes) != 1:
        raise ValueError("各方法读取的测试标签或官方顺序不同。")
    summary, paired = summarize(per_run)
    report_dir.mkdir(parents=True, exist_ok=False)
    figures = report_dir / "figures"
    figures.mkdir()
    write_csv(report_dir / "per_run.csv", per_run)
    write_csv(report_dir / "summary.csv", summary)
    write_csv(report_dir / "paired_differences.csv", paired)
    write_csv(report_dir / "training_evidence.csv", evidence)
    per_class = [{"method": method, "class_index": index, "class_name": names[index],
                  "training_count": prepared["selected_train_counts_by_class"][index],
                  "group": "head" if index in head else "tail" if index in tail else "middle",
                  "recall_mean": mean_std([tests[method, seed]["per_class"][index]["recall"] for seed in (0, 1, 2)])[0],
                  "recall_sample_std": mean_std([tests[method, seed]["per_class"][index]["recall"] for seed in (0, 1, 2)])[1]}
                 for method in METHODS for index in range(10)]
    write_csv(report_dir / "per_class_recall.csv", per_class)
    plot_curves(histories, figures / "macro_f1_curves.png")
    plot_recalls(tests, names, prepared["class_order_most_to_least_frequent"], summary, figures / "class_and_group_recalls.png")
    plot_confusions(tests, names, figures / "confusions_seed0.png")
    # 图像仅用于已完成评价的固定示例，统计与训练设计均已冻结。
    from torchvision.datasets import CIFAR10
    dataset = CIFAR10(str(project_path(suite["config"].get("data_root", "data"))), train=False, download=False)
    if not np.array_equal(np.asarray(dataset.targets), labels):
        raise ValueError("可视化图像与预测文件对应的官方标签不一致。")
    example_selection = plot_examples(dataset.data, predictions, names, figures / "examples_and_first_errors_seed0.png")
    columns = ("宏平均 F1", "少数类召回率", "多数类召回率", "准确率")
    lines = [
        "# 类别不均衡图像分类实验结果", "",
        "三种方法使用相同的训练子集、网络和 SGD 设置。每种方法使用种子 0、1、2 分别训练 30 轮。",
        "按验证集宏平均 F1 选择模型，同分时取验证交叉熵较低者，再同分则取较早轮次。",
        "", "## 测试集表现", "",
        "以下为三个种子的均值 ± 样本标准差，单位为百分数。", "",
        "| 方法 | " + " | ".join(columns) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for record in summary:
        cells = [f"{record[key + '_mean'] * 100:.2f} ± {record[key + '_sample_std'] * 100:.2f}"
                 for key in METRICS]
        lines.append("| " + " | ".join([CN_LABELS[record["method"]], *cells]) + " |")

    lines.extend([
        "", "## 同种子配对差值", "",
        "每个种子先用前一种方法的原始指标减去后一种，再汇总三个差值，单位为百分点。", "",
        "| 方法之差 | " + " | ".join(columns) + " |",
        "|---|---:|---:|---:|---:|",
    ])
    for comparison in dict.fromkeys(row["comparison"] for row in paired):
        left, right = comparison.split("_minus_")
        label = f"{CN_LABELS[left]} − {CN_LABELS[right]}"
        values = {r["metric"]: r for r in paired if r["comparison"] == comparison}
        cells = [f"{values[key]['difference_mean_percentage_points']:+.2f} ± "
                 f"{values[key]['difference_sample_std_percentage_points']:.2f}" for key in METRICS]
        lines.append("| " + " | ".join([label, *cells]) + " |")

    lines.extend([
        "", "## 评价范围", "",
        "按训练样本数排序，船、鹿、飞机为多数类，猫、鸟、汽车为少数类。"
        "实验仅使用一种类别频率分配和三个训练种子。基础网络和 SGD 设置沿用了查看过测试表现的均衡数据实验，"
        "这限制了测试评价的独立性。",
        "", "[训练曲线](figures/macro_f1_curves.png) · [逐类召回率](figures/class_and_group_recalls.png) · "
        "[混淆矩阵](figures/confusions_seed0.png) · [预测示例](figures/examples_and_first_errors_seed0.png)",
        "", "[逐次指标](per_run.csv) · [汇总](summary.csv) · [配对差值](paired_differences.csv) · "
        "[逐类统计](per_class_recall.csv) · [训练记录](training_evidence.csv)", "",
    ])
    (report_dir / "实验结果说明.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(report_dir / "analysis_manifest.json", {
        "status": "completed", "analyzed_at_utc": utc_now(), "suite_dir": suite_dir.relative_to(PROJECT_ROOT).as_posix(),
        "config_sha256": suite["config_sha256"], "source_files_sha256": suite["source_files_sha256"],
        "analysis_source_sha256": file_hash(Path(__file__)), "runs_verified": 9,
        "sample_std_ddof": 1, "test_predictions_recomputed": True,
        "shared_test_labels_sha256": next(iter(label_hashes)),
        "same_seed_initialization_and_shared_split_verified": True,
        "example_selection": example_selection, "input_files_sha256": audit_files,
        "test_image_load_for_fixed_visualization": True,
        "claims": "Course-scale controlled experiment; no universal superiority or significance claim."})
    return report_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()
    print(f"REPORT_DIR={analyze(args.suite_dir, args.report_dir)}", flush=True)


if __name__ == "__main__":
    main()
