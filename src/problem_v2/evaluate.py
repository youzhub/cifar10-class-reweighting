"""全部预设训练完成后，独立评价最佳验证 macro-F1 checkpoint。"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common import (choose_device, environment_info, json_hash, project_path,
                        seed_everything, sync_device, utc_now, write_json,
                        write_predictions)
from src.data import BatchPreprocessor, load_test_data
from src.model import build_model


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_evaluation_gate(run_dir: Path, suite_dir: Path) -> tuple[dict, dict, dict]:
    """先核对九次完整训练、同种子初始化和划分；此函数不读取测试数据。"""
    from tools.run_problem_v2 import verify_all_training
    suite, runs = verify_all_training(suite_dir, check_sources=True)
    if suite.get("status") not in ("trained", "evaluating", "completed"):
        raise ValueError("suite 尚未记录全部训练完成，禁止访问测试集。")
    if json_hash(suite["config"]) != suite["config_sha256"]:
        raise ValueError("suite 配置副本的哈希不一致。")
    matches = [(entry, run) for entry, run in zip(suite["runs"], runs)
               if project_path(entry["run_dir"]) == run_dir]
    if len(matches) != 1:
        raise ValueError("待评价 run 必须且只能属于冻结 suite 一次。")
    entry, run = matches[0]
    if run.get("purpose") != "formal" or run.get("epochs_completed") != int(suite["config"]["epochs"]):
        raise ValueError("仅完整正式训练可以评价测试集。")
    if run.get("config_sha256") != json_hash(run.get("config")):
        raise ValueError("run 的配置副本与哈希不一致。")
    prepared = read_json(project_path(suite["prepared_dir"]) / "data_manifest.json")
    return suite, run, prepared


def verify_checkpoint(checkpoint: dict, checkpoint_path: Path, run: dict) -> None:
    expected = run.get("checkpoint_sha256", {}).get("best.pt")
    if not expected or file_hash(checkpoint_path) != expected:
        raise ValueError("最佳 checkpoint 文件 SHA256 与训练清单不同。")
    for name in ("method", "seed", "config_sha256", "source_files_sha256"):
        if checkpoint.get(name) != run.get(name):
            raise ValueError(f"checkpoint 与训练清单的 {name} 不一致。")
    if (checkpoint.get("epoch") != run.get("best_epoch") or
            not 1 <= int(checkpoint.get("epoch", 0)) <= int(run["epochs_completed"]) or
            checkpoint.get("config") != run.get("config") or
            checkpoint.get("model_config") != run["config"]["model"]):
        raise ValueError("checkpoint 轮数、配置或模型结构不一致。")


def evaluate(run_dir: str | Path, output_dir: str | Path | None = None,
             suite_dir: str | Path | None = None) -> Path:
    run_dir = project_path(run_dir)
    provisional = read_json(run_dir / "run_manifest.json")
    if suite_dir is None:
        suite_dir = provisional.get("suite_dir")
    if suite_dir is None:
        raise ValueError("评价需要 suite_dir，以审计全部九次训练已完成。")
    suite_dir = project_path(suite_dir)
    suite, run, prepared = verify_evaluation_gate(run_dir, suite_dir)
    destination = project_path(output_dir) if output_dir is not None else run_dir / "test"
    if destination.exists():
        raise FileExistsError("测试输出目录已存在，保留之前的访问与评价记录，不覆盖。")
    checkpoint_path = run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    verify_checkpoint(checkpoint, checkpoint_path, run)
    if checkpoint["class_names"] != prepared["class_names"]:
        raise ValueError("checkpoint 的类别名与冻结数据定义不同。")
    config = checkpoint["config"]
    torch.set_num_threads(int(config.get("num_threads", 4)))
    seed_everything(int(checkpoint["seed"]), bool(config.get("deterministic", True)))
    device = choose_device(config.get("device", "auto"))
    amp_enabled = bool(config.get("amp", False)) and device.type == "cuda"
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    preprocessor = BatchPreprocessor(config, device)
    from src.problem_v2.runtime import evaluate_batches
    destination.mkdir(parents=True, exist_ok=False)
    started = utc_now()
    evaluation = {
        "status": "starting", "purpose": "formal", "split": "official_test",
        "method": checkpoint["method"], "seed": checkpoint["seed"],
        "config_sha256": run["config_sha256"], "source_files_sha256": run["source_files_sha256"],
        "suite_dir": suite_dir.as_posix(), "run_dir": run_dir.as_posix(),
        "checkpoint": "best.pt", "checkpoint_sha256": file_hash(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"], "started_at_utc": started,
        "test_data_loaded": True,
        "test_access_record_meaning": "Reading is about to start; this flag remains true if reading fails.",
        "all_nine_training_completed_before_test": True,
        "all_training_completed_at_utc": suite.get("all_training_completed_at_utc"),
        "test_used_for_model_selection": False,
        "test_access_history": config.get("test_access_history"),
    }
    # 在读取测试数据之前落盘，即使随后失败也保留接触测试集的事实。
    write_json(destination / "test_manifest.json", evaluation)
    try:
        data, class_names = load_test_data(project_path(config.get("data_root", "data")), device, download=False)
        if class_names != checkpoint["class_names"]:
            raise ValueError("实际测试数据类别与训练 checkpoint 不一致。")
        if len(data) != 10000 or not np.array_equal(data.sample_indices, np.arange(10000)):
            raise ValueError("正式测试必须按原顺序包含全部10000张官方测试图像。")
        sync_device(device)
        start = time.perf_counter()
        results = evaluate_batches(model, data, preprocessor,
                                   int(config.get("eval_batch_size", 512)), device,
                                   amp_enabled, class_names, prepared["head3classes"],
                                   prepared["tail3classes"], collect_predictions=True)
        sync_device(device)
        elapsed = time.perf_counter() - start
        probabilities = results.pop("probabilities")
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
        probabilities = np.asarray(probabilities)
        if (probabilities.shape != (len(data), len(class_names)) or
                not np.isfinite(probabilities).all() or np.any(probabilities < 0) or
                np.any(probabilities > 1) or
                not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
            raise ValueError("测试预测概率形状、数值范围或归一化不正确。")
        metrics = dict(results)
        metrics.update({"purpose": "formal", "split": "official_test", "method": run["method"],
                        "seed": run["seed"], "checkpoint": "best.pt",
                        "checkpoint_epoch": checkpoint["epoch"],
                        "checkpoint_sha256": evaluation["checkpoint_sha256"],
                        "config_sha256": run["config_sha256"],
                        "test_used_for_model_selection": False,
                        "head_classes": prepared["head3classes"], "tail_classes": prepared["tail3classes"],
                        "evaluated_at_utc": utc_now(), "wall_seconds": elapsed,
                        "environment": environment_info(device)})
        write_predictions(destination / "test_predictions.csv", data.sample_indices,
                          data.labels.cpu().numpy(), probabilities, class_names)
        write_json(destination / "test_metrics.json", metrics)
        evaluation.update({"status": "completed", "finished_at_utc": utc_now(),
                           "sample_count": len(data),
                           "test_predictions_sha256": file_hash(destination / "test_predictions.csv"),
                           "test_metrics_sha256": file_hash(destination / "test_metrics.json")})
        write_json(destination / "test_manifest.json", evaluation)
    except BaseException as error:
        evaluation.update({"status": "failed", "error_type": type(error).__name__,
                           "error": str(error), "failed_at_utc": utc_now()})
        write_json(destination / "test_manifest.json", evaluation)
        raise
    print(f"TEST_DIR={destination}", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    evaluate(args.run_dir, args.output_dir, args.suite_dir)


if __name__ == "__main__":
    main()
