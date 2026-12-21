"""From-scratch imbalance training; validation selects models, never the test set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..common import (choose_device, cpu_state, environment_info, json_hash, parameter_delta,
                      project_path, seed_everything, state_hash, sync_device, utc_now,
                      write_json, write_predictions)
from ..data import BatchPreprocessor
from ..model import build_model
from .design import METHODS, method_class_weights, schedule_alpha, target_class_weights, weighted_cross_entropy
from .runtime import (evaluate_batches, is_better_checkpoint, load_prepared_training,
                      read_training_config, source_fingerprints_recursive)


def _checkpoint(model: torch.nn.Module, config: dict[str, Any], method: str, seed: int,
                class_names: list[str], epoch: int, validation: dict[str, Any],
                sources: dict[str, str], data: dict[str, Any]) -> dict[str, Any]:
    return {"format_version": 2, "task_version": "problem_v2", "model_type": "SmallCNN",
            "model_config": config["model"], "model_state_dict": cpu_state(model),
            "class_names": class_names, "epoch": epoch, "method": method, "seed": seed,
            "config": config, "config_sha256": json_hash(config),
            "source_files_sha256": sources, "indices_sha256": data["indices_sha256"],
            "prepared_manifest_sha256": data["prepared_manifest_sha256"],
            "validation": {key: validation[key] for key in
                           ("loss", "accuracy", "macro_f1", "head_recall", "tail_recall")},
            "trained_from_random_initialization": True, "pretrained_weights": None}


def train(config_path: str | Path, prepared_dir: str | Path, method: str, seed: int,
          output_dir: str | Path, max_epochs: int | None = None) -> Path:
    config_path = project_path(config_path)
    config = read_training_config(config_path)
    if method not in METHODS or method not in config["methods"]:
        raise ValueError(f"Unknown method: {method}")
    if type(seed) is not int or seed not in config["seeds"]:
        raise ValueError("seed must be one of the predefined training seeds.")
    planned_epochs = config["epochs"]
    if max_epochs is not None and (type(max_epochs) is not int or not 1 <= max_epochs < planned_epochs):
        raise ValueError("max_epochs is only a shorter pilot; it must be below planned epochs.")
    epochs = max_epochs if max_epochs is not None else planned_epochs
    purpose = "pilot" if max_epochs is not None else config["purpose"]
    run_dir = project_path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    sources = source_fingerprints_recursive()
    manifest: dict[str, Any] = {
        "format_version": 2, "task_version": "problem_v2", "status": "starting", "completed": False,
        "purpose": purpose, "config_purpose": config["purpose"], "started_at_utc": utc_now(),
        "config_path": str(config_path), "config": config, "config_sha256": json_hash(config),
        "source_files_sha256": sources, "source_bundle_sha256": json_hash(sources),
        "prepared_dir": str(project_path(prepared_dir)), "method": method, "seed": seed,
        "planned_epochs": planned_epochs, "requested_epochs": epochs, "epochs_completed": 0,
        "completed_epochs": 0, "scheduler_T_max": planned_epochs,
        "trained_from_random_initialization": True, "pretrained_weights": None,
        "test_accessed": False, "test_samples_deserialized": False,
        "test_used_for_model_selection": False,
        "selection_rule": "highest validation macro_f1; exact ties choose lower unweighted validation cross entropy",
        "loss_definition": "mean_i(w_epoch[y_i] * cross_entropy_i); division by batch size",
        "optimizer_steps": 0, "skipped_amp_steps": 0,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    wall_start = time.perf_counter()
    try:
        torch.set_num_threads(config.get("num_threads", 4))
        seed_everything(seed, bool(config.get("deterministic", True)))
        device = choose_device(config.get("device", "auto"))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        amp_enabled = bool(config.get("amp", False)) and device.type == "cuda"
        model = build_model(config["model"]).to(device)
        initial_state = cpu_state(model)
        initial_parameters = {name: parameter.detach().cpu().clone()
                              for name, parameter in model.named_parameters()}
        arguments = {key: value for key, value in config["optimizer"].items() if key != "name"}
        if arguments.get("lr", 0) <= 0 or arguments.get("weight_decay", 0) < 0:
            raise ValueError("Invalid optimizer learning rate or decay.")
        optimizer = torch.optim.SGD(model.parameters(), **arguments)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=planned_epochs, eta_min=float(config["scheduler"]["min_lr"]))
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        order_generator = torch.Generator(device="cpu").manual_seed(seed + 101)
        augmentation_generator = torch.Generator(device=device).manual_seed(seed + 202)
        preprocessor = BatchPreprocessor(config, device, augmentation_generator)
        train_data, validation_data, class_names, data_info = load_prepared_training(config, prepared_dir, device)
        counts = np.asarray(data_info["selected_train_class_counts"], dtype=np.int64)
        head, tail = data_info["head3classes"], data_info["tail3classes"]
        initial_hash = state_hash(initial_state)
        manifest.update({
            "status": "training", "environment": environment_info(device), "data": data_info,
            "class_names": class_names, "amp_enabled": amp_enabled,
            "prepared_manifest_sha256": data_info["prepared_manifest_sha256"],
            "initial_model_state_sha256": initial_hash, "initial_state_sha256": initial_hash,
            "random_stream_seeds": {"model_and_dropout": seed, "sample_order": seed + 101,
                                    "augmentation": seed + 202},
            "model": {"name": "SmallCNN", "config": config["model"],
                      "parameter_count": sum(p.numel() for p in model.parameters())},
            "target_class_weights": target_class_weights(counts, config["weight_power"]).tolist(),
            "expected_batch_steps": math.ceil(len(train_data) / config["batch_size"]) * epochs,
            "planned_batch_steps": math.ceil(len(train_data) / config["batch_size"]) * planned_epochs,
            "history_file": "history.csv", "epoch_weights_file": "epoch_class_weights.csv",
        })
        write_json(run_dir / "run_manifest.json", manifest)
        best_f1, best_loss, best_epoch = -math.inf, math.inf, 0
        optimizer_steps, skipped_steps, epoch_times = 0, 0, []
        fields = ["epoch", "lr", "alpha", "train_loss", "train_accuracy", "train_macro_f1",
                  "val_loss", "val_accuracy", "val_macro_f1", "val_head_recall", "val_tail_recall",
                  "epoch_seconds", "optimizer_steps", "skipped_amp_steps"]
        with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as history_file, \
                (run_dir / "epoch_class_weights.csv").open("w", encoding="utf-8", newline="") as weights_file:
            history_writer = csv.DictWriter(history_file, fieldnames=fields)
            history_writer.writeheader()
            weights_writer = csv.writer(weights_file)
            weights_writer.writerow(["epoch", "method", "alpha", "expected_training_weight"] +
                                     [f"weight_class_{index}" for index in range(len(class_names))])
            for epoch in range(1, epochs + 1):
                sync_device(device)
                epoch_start = time.perf_counter()
                model.train()
                weights_np = method_class_weights(method, counts, epoch, config["weight_power"],
                                                  config["warmup_epochs"], config["ramp_end_epoch"])
                alpha = (0.0 if method == "plain_ce" else 1.0 if method == "static_reweight" else
                         schedule_alpha(epoch, config["warmup_epochs"], config["ramp_end_epoch"]))
                class_weights = torch.as_tensor(weights_np, dtype=torch.float32, device=device)
                weights_writer.writerow([epoch, method, alpha, float(np.dot(counts, weights_np) / counts.sum())]
                                        + weights_np.tolist())
                lr = optimizer.param_groups[0]["lr"]
                total_loss = torch.zeros((), device=device, dtype=torch.float64)
                confusion = torch.zeros((len(class_names), len(class_names)), device=device, dtype=torch.int64)
                for raw_images, labels in train_data.batches(config["batch_size"], device, order_generator, shuffle=True):
                    images = preprocessor(raw_images, training=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                        logits = model(images)
                    # Float32 loss even if the optional forward autocast is enabled.
                    loss = weighted_cross_entropy(logits.float(), labels, class_weights)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}.")
                    previous_scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < previous_scale:
                        skipped_steps += 1
                    else:
                        optimizer_steps += 1
                    total_loss += loss.detach().double() * len(labels)
                    predictions = logits.detach().argmax(1)
                    confusion += torch.bincount(labels * len(class_names) + predictions,
                                                minlength=len(class_names)**2).reshape(confusion.shape)
                matrix = confusion.cpu().numpy()
                tp = np.diag(matrix).astype(np.float64)
                denominators = matrix.sum(0) + matrix.sum(1)
                training_f1 = float(np.divide(2 * tp, denominators, out=np.zeros_like(tp), where=denominators > 0).mean())
                validation = evaluate_batches(model, validation_data, preprocessor, config["eval_batch_size"],
                                              device, amp_enabled, class_names, head, tail)
                if is_better_checkpoint(validation, best_f1, best_loss):
                    best_f1, best_loss, best_epoch = validation["macro_f1"], validation["loss"], epoch
                    torch.save(_checkpoint(model, config, method, seed, class_names, epoch,
                                           validation, sources, data_info), run_dir / "best.pt")
                scheduler.step()
                sync_device(device)
                elapsed = time.perf_counter() - epoch_start
                epoch_times.append(elapsed)
                row = {"epoch": epoch, "lr": lr, "alpha": alpha,
                       "train_loss": total_loss.item() / len(train_data),
                       "train_accuracy": float(tp.sum() / len(train_data)), "train_macro_f1": training_f1,
                       "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
                       "val_macro_f1": validation["macro_f1"], "val_head_recall": validation["head_recall"],
                       "val_tail_recall": validation["tail_recall"], "epoch_seconds": elapsed,
                       "optimizer_steps": optimizer_steps, "skipped_amp_steps": skipped_steps}
                history_writer.writerow(row)
                history_file.flush()
                weights_file.flush()
                manifest.update(epochs_completed=epoch, completed_epochs=epoch, optimizer_steps=optimizer_steps,
                                skipped_amp_steps=skipped_steps, best_epoch=best_epoch)
                write_json(run_dir / "run_manifest.json", manifest)
                print(f"{method} seed={seed} epoch={epoch}/{epochs} train_loss={row['train_loss']:.4f} "
                      f"val_macro_f1={validation['macro_f1']:.4f} tail_recall={validation['tail_recall']:.4f}", flush=True)
        final_state = cpu_state(model)
        final_hash = state_hash(final_state)
        evidence = parameter_delta(model, initial_parameters)
        if optimizer_steps <= 0 or evidence["parameter_delta_l2"] <= 0:
            raise RuntimeError("No actual parameter update; training cannot be marked completed.")
        torch.save(_checkpoint(model, config, method, seed, class_names, epochs,
                               validation, sources, data_info), run_dir / "last.pt")
        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        best_validation = evaluate_batches(model, validation_data, preprocessor, config["eval_batch_size"],
                                           device, amp_enabled, class_names, head, tail, collect_predictions=True)
        probabilities = best_validation.pop("probabilities")
        write_predictions(run_dir / "val_predictions.csv", validation_data.sample_indices,
                          validation_data.labels.cpu().numpy(), probabilities, class_names)
        write_json(run_dir / "val_metrics.json", best_validation)
        total_seconds = time.perf_counter() - wall_start
        mean_epoch_seconds = float(np.mean(epoch_times))
        peak_allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        manifest.update({
            "status": "completed", "completed": True, "completed_at_utc": utc_now(),
            "epochs_completed": epochs, "completed_epochs": epochs,
            "optimizer_steps": optimizer_steps, "skipped_amp_steps": skipped_steps,
            "training_evidence": evidence, "final_model_state_sha256": final_hash,
            "final_state_sha256": final_hash, "best_model_state_sha256": state_hash(best["model_state_dict"]),
            "best_epoch": best_epoch, "best_validation": best_validation,
            "checkpoint_sha256": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
                                  for name in ("best.pt", "last.pt")},
            "average_epoch_seconds": mean_epoch_seconds, "total_seconds": total_seconds,
            "peak_cuda_allocated_bytes": peak_allocated,
            "epoch_seconds_mean": mean_epoch_seconds, "wall_seconds": total_seconds,
            "peak_vram_allocated_bytes": peak_allocated,
            "train_metrics_definition": "augmented images in training mode; macro F1 from aggregate per-batch predictions",
        })
        write_json(run_dir / "run_manifest.json", manifest)
        return run_dir
    except BaseException as error:
        manifest.update(status="failed", completed=False, failed_at_utc=utc_now(),
                        error_type=type(error).__name__, error=str(error))
        write_json(run_dir / "run_manifest.json", manifest)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the problem-led class-imbalance experiment.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-epochs", type=int)
    args = parser.parse_args()
    print(train(args.config, args.prepared_dir, args.method, args.seed, args.output_dir, args.max_epochs))


if __name__ == "__main__":
    main()
