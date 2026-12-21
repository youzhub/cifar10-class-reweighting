"""固定三方法和三种子；先完成全部训练，再统一进行测试评价。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common import PROJECT_ROOT, json_hash, project_path, utc_now, write_json
from src.problem_v2.design import METHODS


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sources() -> dict[str, str]:
    return {relative(path): file_hash(path)
            for path in sorted((PROJECT_ROOT / "src").rglob("*.py"))
            if "__pycache__" not in path.parts}


def load_manifest(suite_dir: str | Path, check_sources: bool = True) -> dict[str, Any]:
    directory = project_path(suite_dir)
    suite = read_json(directory / "suite_manifest.json")
    if json_hash(read_json(project_path(suite["config_path"]))) != suite["config_sha256"]:
        raise ValueError("运行配置已改变，请新建实验目录。")
    prepared = project_path(suite["prepared_dir"])
    if (file_hash(prepared / "data_manifest.json") != suite["prepared_manifest_sha256"] or
            file_hash(prepared / "data_indices.npz") != suite["prepared_indices_file_sha256"]):
        raise ValueError("已冻结的数据定义或索引发生变化。")
    if check_sources and (current_sources() != suite["source_files_sha256"] or
                          file_hash(Path(__file__)) != suite["runner_sha256"]):
        raise ValueError("实验源码已改变，请新建实验目录。")
    return suite


def verify_run(run_dir: Path, entry: dict[str, Any], suite: dict[str, Any]) -> dict[str, Any]:
    run = read_json(run_dir / "run_manifest.json")
    if (run.get("status") != "completed" or run.get("purpose") != "formal" or
            run.get("epochs_completed") != suite["config"]["epochs"] or
            run.get("method") != entry["method"] or run.get("seed") != entry["seed"] or
            run.get("config_sha256") != suite["config_sha256"]):
        raise ValueError(f"训练尚未完整完成或协议不一致：{run_dir}")
    if run.get("source_files_sha256") != suite["source_files_sha256"]:
        raise ValueError(f"训练源码与冻结源码不同：{run_dir}")
    evidence = run.get("training_evidence", {})
    if run.get("optimizer_steps", 0) <= 0 or evidence.get("parameter_delta_l2", 0) <= 0:
        raise ValueError(f"缺少真实参数更新证据：{run_dir}")
    if run.get("initial_model_state_sha256") == run.get("final_model_state_sha256"):
        raise ValueError("初始与最终模型状态相同。")
    prepared = read_json(project_path(suite["prepared_dir"]) / "data_manifest.json")
    if run.get("data", {}).get("indices_sha256") != prepared["indices_sha256"]:
        raise ValueError("训练未使用预先保存的数据索引。")
    expected_steps = suite["config"]["epochs"] * math.ceil(
        prepared["selected_train_size"] / suite["config"]["batch_size"])
    if run.get("expected_batch_steps") != expected_steps:
        raise ValueError("实际训练批次数与预设预算不同。")
    if not suite["config"].get("amp", False) and (
            run.get("optimizer_steps") != expected_steps or run.get("skipped_amp_steps") != 0):
        raise ValueError("FP32正式训练必须完整执行全部预设更新。")
    for name in ("best.pt", "last.pt", "history.csv", "epoch_class_weights.csv",
                 "val_metrics.json", "val_predictions.csv"):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)
    return run


def verify_all_training(suite_dir: str | Path, check_sources: bool = True
                        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    suite = load_manifest(suite_dir, check_sources)
    expected = {(method, seed) for seed in (0, 1, 2) for method in METHODS}
    actual = {(entry["method"], entry["seed"]) for entry in suite["runs"]}
    if actual != expected or len(suite["runs"]) != 9:
        raise ValueError("实验必须恰好包含预先指定的三方法和三种子。")
    runs, initializations, data_hashes = [], {}, set()
    for entry in suite["runs"]:
        if entry.get("status") != "completed" or not entry.get("run_dir"):
            raise ValueError("全部九次训练完成后才可评价测试集。")
        run = verify_run(project_path(entry["run_dir"]), entry, suite)
        initializations.setdefault(entry["seed"], set()).add(run["initial_model_state_sha256"])
        data_hashes.add(json_hash(run["data"]["indices_sha256"]))
        runs.append(run)
    if len(data_hashes) != 1 or any(len(values) != 1 for values in initializations.values()):
        raise ValueError("各方法的数据划分或同种子初始参数不一致。")
    return suite, runs


def discover(entry: dict[str, Any], suite: dict[str, Any], suite_dir: Path) -> None:
    completed, attempts = [], []
    prefix = f"{entry['method']}_seed{entry['seed']}_"
    for path in sorted((suite_dir / "runs").glob(prefix + "*/run_manifest.json")):
        run = read_json(path)
        if run.get("config_sha256") != suite["config_sha256"]:
            raise ValueError(f"同一实验目录混入不同配置：{path}")
        attempts.append({"run_dir": relative(path.parent), "status": run.get("status")})
        if run.get("status") == "completed":
            verify_run(path.parent, entry, suite)
            completed.append(path.parent)
    if len(completed) > 1:
        raise ValueError("同一方法/种子存在多个完成结果，禁止选择最优一次。")
    entry["attempts"] = attempts
    if completed:
        entry.update({"run_dir": relative(completed[0]), "status": "completed"})
    elif entry.get("status") == "completed":
        raise ValueError("已登记完成的训练记录缺失。")


def run_suite(config_path: str | Path, prepared_dir: str | Path,
              suite_dir: str | Path, stage: str = "all") -> Path:
    config_path, prepared_dir, suite_dir = map(project_path, (config_path, prepared_dir, suite_dir))
    config = read_json(config_path)
    if (config.get("purpose") != "formal" or config.get("methods") != list(METHODS) or
            config.get("seeds") != [0, 1, 2] or config.get("epochs") != 30):
        raise ValueError("本入口只执行已预设的三方法、种子0/1/2、30轮正式实验。")
    manifest_path = suite_dir / "suite_manifest.json"
    if manifest_path.exists():
        suite = load_manifest(suite_dir)
        if suite["config_sha256"] != json_hash(config) or suite["prepared_dir"] != relative(prepared_dir):
            raise ValueError("配置或准备目录不同，请使用新的实验目录。")
    else:
        if suite_dir.exists() and any(suite_dir.iterdir()):
            raise FileExistsError("实验目录非空且没有清单，不能覆盖。")
        suite_dir.mkdir(parents=True, exist_ok=True)
        sources = current_sources()
        suite = {"format_version": 2, "task_version": "problem_v2", "purpose": "formal",
                 "status": "planned", "created_at_utc": utc_now(),
                 "suite_dir": relative(suite_dir), "config_path": relative(config_path),
                 "config": config, "config_sha256": json_hash(config),
                 "methods": list(METHODS), "seeds": [0, 1, 2],
                 "prepared_dir": relative(prepared_dir),
                 "prepared_manifest_sha256": file_hash(prepared_dir / "data_manifest.json"),
                 "prepared_indices_file_sha256": file_hash(prepared_dir / "data_indices.npz"),
                 "source_files_sha256": sources, "source_bundle_sha256": json_hash(sources),
                 "runner_sha256": file_hash(Path(__file__)),
                 "run_order": "seed first, then methods in predefined order",
                 "selection_rule": "all predefined seeds; highest validation macro-F1 checkpoint; no best-seed selection",
                 "test_access_history": config["test_access_history"],
                 "runs": [{"method": method, "seed": seed, "status": "pending",
                           "run_dir": None, "test_status": "pending", "attempts": []}
                          for seed in config["seeds"] for method in METHODS]}
        write_json(manifest_path, suite)
    try:
        for entry in suite["runs"]:
            discover(entry, suite, suite_dir)
        write_json(manifest_path, suite)
        if stage in ("train", "all"):
            from src.problem_v2.train import train
            suite["status"] = "training"
            write_json(manifest_path, suite)
            for entry in suite["runs"]:
                if entry["status"] == "completed":
                    print(f"SKIP {entry['method']} seed={entry['seed']}", flush=True)
                    continue
                load_manifest(suite_dir)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                destination = suite_dir / "runs" / f"{entry['method']}_seed{entry['seed']}_{stamp}"
                entry.update({"status": "running", "run_dir": relative(destination)})
                write_json(manifest_path, suite)
                train(config_path, prepared_dir, entry["method"], entry["seed"], destination)
                verify_run(destination, entry, suite)
                entry["status"] = "completed"
                write_json(manifest_path, suite)
            verify_all_training(suite_dir)
            suite["status"] = "trained"
            suite.setdefault("all_training_completed_at_utc", utc_now())
            write_json(manifest_path, suite)
        if stage in ("evaluate", "all"):
            from src.problem_v2.evaluate import evaluate
            verify_all_training(suite_dir)
            suite["status"] = "evaluating"
            write_json(manifest_path, suite)
            for entry in suite["runs"]:
                destination = project_path(entry["run_dir"])
                test_manifest_path = destination / "test" / "test_manifest.json"
                if test_manifest_path.exists():
                    test_manifest = read_json(test_manifest_path)
                    if test_manifest.get("status") != "completed":
                        raise ValueError("已有未完成的测试评价，保留记录，请检查后处理。")
                    if (test_manifest.get("config_sha256") != suite["config_sha256"] or
                            test_manifest.get("method") != entry["method"] or
                            test_manifest.get("seed") != entry["seed"] or
                            test_manifest.get("source_files_sha256") != suite["source_files_sha256"] or
                            test_manifest.get("checkpoint_sha256") != file_hash(destination / "best.pt") or
                            test_manifest.get("all_nine_training_completed_before_test") is not True):
                        raise ValueError("已有测试记录不属于当前冻结实验。")
                    for name, hash_key in (("test_metrics.json", "test_metrics_sha256"),
                                           ("test_predictions.csv", "test_predictions_sha256")):
                        artifact = test_manifest_path.parent / name
                        if not artifact.is_file() or file_hash(artifact) != test_manifest.get(hash_key):
                            raise ValueError(f"已有测试文件缺失或校验失败：{artifact}")
                else:
                    evaluate(destination, suite_dir=suite_dir)
                entry["test_status"] = "completed"
                entry["test_dir"] = relative(destination / "test")
                write_json(manifest_path, suite)
            suite.update({"status": "completed", "completed_at_utc": utc_now()})
            write_json(manifest_path, suite)
        return suite_dir
    except BaseException as error:
        suite.update({"status": "interrupted_or_failed", "last_error_type": type(error).__name__,
                      "last_error": str(error), "last_error_at_utc": utc_now()})
        write_json(manifest_path, suite)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_problem_v2.json")
    parser.add_argument("--prepared-dir", default="outputs/problem_v2/design_v2")
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    args = parser.parse_args()
    result = run_suite(args.config, args.prepared_dir, args.suite_dir, args.stage)
    print(f"SUITE_DIR={result}", flush=True)


if __name__ == "__main__":
    main()
