"""Hiệu chỉnh cách trộn mô hình phụ theo độ tin cậy, chỉ dùng tập validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend
from scenario_report import show_report
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)


CHECKPOINTS = ("D32_01.pt", "D32_02.pt", "D32_03.pt")
AUXILIARY_WEIGHTS = (0.25, 0.50, 2 / 3, 0.75, 1.0)
ROUTE_BUDGETS = (0.0, 0.05, 0.10, 0.15)
MAX_AVERAGE_CALLS = 1.315


@torch.inference_mode()
def collect_probabilities(models, frontend, loader, batch_size):
    rows, targets = [], []
    for waveforms, labels in loader:
        features = frontend(waveforms)
        rows.append(torch.stack([
            torch.cat([model(part).softmax(dim=1) for part in features.split(batch_size)])
            for model in models
        ], dim=1))
        targets.append(labels)
    return torch.cat(rows), torch.cat(targets)


def margin(probability):
    top = probability.topk(2, dim=1).values
    return top[:, 0] - top[:, 1]


def thresholds_for(probability):
    ordered = margin(probability).sort().values
    thresholds = {0.0}
    for budget in ROUTE_BUDGETS[1:]:
        index = min(len(ordered) - 1, int(len(ordered) * budget))
        thresholds.add(float(ordered[index]))
    return sorted(thresholds)


def predict_cached(probability_rows, threshold, aux_weight):
    main = probability_rows[:, 0]
    routed = margin(main) < threshold
    predictions = main.argmax(dim=1)
    if routed.any():
        auxiliary = probability_rows[:, 1:, :].mean(dim=1)
        blended = main[routed].lerp(auxiliary[routed], aux_weight)
        predictions[routed] = blended.argmax(dim=1)
    return predictions, routed


def select_policy(probability_rows, targets):
    main = probability_rows[:, 0]
    candidates = []
    for weight in AUXILIARY_WEIGHTS:
        for threshold in thresholds_for(main):
            predictions, routed = predict_cached(probability_rows, threshold, weight)
            calls = 1 + 2 * routed.float().mean().item()
            if calls > MAX_AVERAGE_CALLS + 1e-8:
                continue
            candidates.append({
                "auxiliary_weight": weight,
                "threshold": threshold,
                "validation_correct": int(predictions.eq(targets).sum()),
                "validation_accuracy": 100 * predictions.eq(targets).float().mean().item(),
                "validation_routed": int(routed.sum()),
                "validation_routed_percent": 100 * routed.float().mean().item(),
                "validation_average_model_calls": calls,
            })
    if not candidates:
        raise RuntimeError("No weighted cascade candidate satisfies the call budget")
    selected = max(candidates, key=lambda row: (
        row["validation_correct"],
        -row["validation_average_model_calls"],
        -row["auxiliary_weight"],
    ))
    return selected, candidates


@torch.inference_mode()
def evaluate_policy(models, frontend, loader, threshold, aux_weight, batch_size):
    predictions_all, targets_all = [], []
    routed_count = total_calls = 0
    for waveforms, targets in loader:
        features = frontend(waveforms)
        main = torch.cat([
            models[0](part).softmax(dim=1) for part in features.split(batch_size)
        ])
        predictions = main.argmax(dim=1)
        routed = margin(main) < threshold
        calls = len(targets)
        if routed.any():
            auxiliary = []
            for model in models[1:]:
                auxiliary.append(torch.cat([
                    model(part).softmax(dim=1)
                    for part in features[routed].split(batch_size)
                ]))
            auxiliary_mean = torch.stack(auxiliary).mean(dim=0)
            predictions[routed] = main[routed].lerp(auxiliary_mean, aux_weight).argmax(dim=1)
            routed_count += int(routed.sum())
            calls += 2 * int(routed.sum())
        predictions_all.append(predictions)
        targets_all.append(targets)
        total_calls += calls
    predictions = torch.cat(predictions_all)
    targets = torch.cat(targets_all)
    classes = len(loader.dataset.labels)
    confusion = torch.bincount(
        targets * classes + predictions, minlength=classes ** 2,
    ).reshape(classes, classes)
    metrics = metrics_from_confusion(confusion)
    del metrics["loss"]
    metrics["routed"] = routed_count
    metrics["routed_percent"] = 100 * routed_count / len(targets)
    metrics["average_model_calls"] = total_calls / len(targets)
    return metrics, predictions, targets


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_l_weighted_cascade.json"))
    args = parser.parse_args()
    if min(args.batch_size, args.threads) <= 0:
        parser.error("--batch-size and --threads must be positive")
    return args


@torch.inference_mode()
def main():
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    root = resolve_data_root(args.data_root, "gsc_v2")
    frontend = MelFrontend().eval()
    validation = build_loader(
        "gsc_v2", "validation", root=root, batch_size=args.batch_size, data_seed=args.data_seed,
    )
    labels = list(validation.dataset.labels)
    paths = [resolve_checkpoint(name, args.weights_root) for name in CHECKPOINTS]
    loaded = [load_checked_model(path, "gsc_v2", labels, "cpu") for path in paths]
    models = [model.eval() for model, _ in loaded]

    print(f"Đang lưu kết quả dự đoán từ ba checkpoint cho {len(validation.dataset):,} mẫu xác thực.")
    probability_rows, validation_targets = collect_probabilities(
        models, frontend, validation, args.batch_size,
    )
    selected, candidates = select_policy(probability_rows, validation_targets)
    print(
        f"Trọng số được chọn từ tập xác thực={selected['auxiliary_weight']:.4f} "
        f"ngưỡng={selected['threshold']:.6f} "
        f"độ chính xác={selected['validation_accuracy']:.4f}% "
        f"lượt gọi mô hình={selected['validation_average_model_calls']:.3f}/mẫu"
    )
    del probability_rows, validation_targets

    test = build_loader(
        "gsc_v2", "testing", root=root, batch_size=args.batch_size, data_seed=args.data_seed,
    )
    if list(test.dataset.labels) != labels:
        raise ValueError("validation and test class orders differ")
    metrics, predictions, targets = evaluate_policy(
        models, frontend, test, selected["threshold"], selected["auxiliary_weight"], args.batch_size,
    )
    main_predictions = []
    for waveforms, _ in test:
        features = frontend(waveforms)
        main_predictions.append(torch.cat([
            models[0](part).argmax(dim=1) for part in features.split(args.batch_size)
        ]))
    main_predictions = torch.cat(main_predictions)
    baseline_confusion = torch.bincount(
        targets * len(labels) + main_predictions, minlength=len(labels) ** 2,
    ).reshape(len(labels), len(labels))
    baseline = metrics_from_confusion(baseline_confusion)
    del baseline["loss"]
    corrected = int((~main_predictions.eq(targets) & predictions.eq(targets)).sum())
    regressed = int((main_predictions.eq(targets) & ~predictions.eq(targets)).sum())

    report = {
        "dataset": "gsc_v2",
        "data_seed": args.data_seed,
        "checkpoint_paths": [str(path) for path in paths],
        "checkpoints": [
            {"path": str(path), "parameters": info["parameters"]}
            for path, (_, info) in zip(paths, loaded)
        ],
        "max_average_model_calls": MAX_AVERAGE_CALLS,
        "selection": "validation accuracy maximized over blend weights and confidence thresholds under a model-call budget",
        "validation": {
            "provenance": validation.dataset.provenance(),
            "selected": selected,
            "candidates": candidates,
        },
        "test": {
            "provenance": test.dataset.provenance(),
            "baseline": baseline,
            "cascade": metrics,
            "corrected": corrected,
            "regressed": regressed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print()
    show_report("L", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
