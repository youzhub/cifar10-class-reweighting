"""仅用 Python 标准库复算论文表 5 至表 7，并核对训练记录和发布文件。"""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/problem_v2_experiment_v1"
METRICS = ("macro_f1", "tail_recall", "head_recall", "accuracy")


def read_rows(filename):
    with (REPORT / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(row, field, expected):
    actual = float(row[field])
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{field} 记录为 {actual}，复算为 {expected}")


def scores(samples, column, experiment):
    matrix = [[0] * 10 for _ in range(10)]
    for sample in samples:
        label, prediction = int(sample["true_label"]), int(sample[column])
        check(0 <= label < 10 and 0 <= prediction < 10, f"{column} 类别编号越界")
        matrix[label][prediction] += 1
    support = [sum(row) for row in matrix]
    check(support == [1000] * 10, "测试类别数量不符")
    predicted = [sum(col) for col in zip(*matrix)]
    correct = [matrix[i][i] for i in range(10)]
    recall = [correct[i] / support[i] for i in range(10)]
    f1 = [2 * correct[i] / (support[i] + predicted[i]) for i in range(10)]
    return {
        "macro_f1": mean(f1),
        "tail_recall": mean(recall[i] for i in experiment["tail"]),
        "head_recall": mean(recall[i] for i in experiment["head"]),
        "accuracy": sum(correct) / len(samples),
        "recall": recall,
    }


def run_key(row):
    return row["method"], int(row["seed"])


def verify_runs(experiment, config):
    samples = read_rows("predictions.csv")
    check([int(row["sample_index"]) for row in samples] == list(range(10000)), "测试索引不完整")
    expected = {(method, seed) for method in config["methods"] for seed in config["seeds"]}
    runs = read_rows("per_run.csv")
    evidence = read_rows("training_evidence.csv")
    for records in (runs, evidence, experiment["runs"]):
        check(Counter(map(run_key, records)) == Counter(expected), "方法和种子组合重复或缺失")
    history = defaultdict(list)
    for row in read_rows("history.csv"):
        history[run_key(row)].append(row)
    check(set(history) == expected, "训练记录与配置不一致")
    checkpoints = {run_key(row): row for row in experiment["runs"]}
    training = {run_key(row): row for row in evidence}
    initial = {}
    results = {}
    for row in runs:
        method, seed = key = run_key(row)
        epochs = history[key]
        check([int(e["epoch"]) for e in epochs] == list(range(1, config["epochs"] + 1)),
              f"{key} 轮次不连续")
        best = min(epochs, key=lambda e: (-float(e["val_macro_f1"]), float(e["val_loss"])))
        record, origin = training[key], checkpoints[key]
        check(int(row["best_epoch"]) == int(best["epoch"]) == origin["best_epoch"],
              f"{key} 验证集选模结果不一致")
        check(Path(row["run_dir"]).name == origin["run_id"] and
              record["best_checkpoint_sha256"] == origin["best_checkpoint_sha256"],
              f"{key} 模型记录不一致")
        check(int(record["epochs"]) == len(epochs) and
              int(record["optimizer_steps"]) == int(epochs[-1]["optimizer_steps"]) == 2160 and
              int(record["skipped_amp_steps"]) == 0 and float(record["parameter_delta_l2"]) > 0,
              f"{key} 参数更新记录不符")
        check(initial.setdefault(seed, record["initial_state_sha256"]) == record["initial_state_sha256"],
              f"{key} 同一种子初始权重不一致")
        result = scores(samples, f"{method}_seed{seed}", experiment)
        for metric in METRICS:
            compare(row, metric, result[metric])
        results[key] = result
    return results


def verify_tables(results, seeds):
    for row in read_rows("summary.csv"):
        method = row["method"]
        for metric in METRICS:
            values = [results[method, s][metric] for s in seeds]
            compare(row, metric + "_mean", mean(values))
            compare(row, metric + "_sample_std", stdev(values))
        print(f"{method:22} Macro-F1 = {float(row['macro_f1_mean']):.2%}")
    for row in read_rows("paired_differences.csv"):
        left, right = row["comparison"].split("_minus_")
        metric = row["metric"]
        differences = [results[left, s][metric] - results[right, s][metric] for s in seeds]
        for seed, diff in zip(seeds, differences):
            compare(row, f"seed{seed}_difference", diff)
        compare(row, "difference_mean", mean(differences))
        compare(row, "difference_sample_std", stdev(differences))
        compare(row, "difference_mean_percentage_points", mean(differences) * 100)
        compare(row, "difference_sample_std_percentage_points", stdev(differences) * 100)
    for row in read_rows("per_class_recall.csv"):
        recalls = [results[row["method"], s]["recall"][int(row["class_index"])] for s in seeds]
        compare(row, "recall_mean", mean(recalls))
        compare(row, "recall_sample_std", stdev(recalls))


def main():
    manifest = json.loads((REPORT / "provenance.json").read_text(encoding="utf-8"))
    for name, expected in manifest["release_sha256"].items():
        path = ROOT / name
        data = path.read_bytes()
        if path.suffix != ".png":
            data = data.replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == expected, f"发布文件校验失败：{name}")
    config = json.loads((ROOT / "configs/experiment_problem_v2.json").read_text(encoding="utf-8"))
    encoded = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    experiment = manifest["original_experiment"]
    check(hashlib.sha256(encoded.encode()).hexdigest() == experiment["config_sha256"],
          "正式实验配置与原始记录不符")
    results = verify_runs(experiment, config)
    verify_tables(results, config["seeds"])
    print("通过：9 次训练、270 轮记录、90,000 条预测及表 5 至表 7 的指标一致。")


if __name__ == "__main__":
    main()
