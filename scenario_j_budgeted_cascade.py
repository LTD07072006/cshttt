"""Chọn cascade checkpoint có chọn lọc với chi phí thấp hơn, chỉ hiệu chỉnh trên tập validation."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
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
ROUTE_BUDGETS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
MAX_AVERAGE_CALLS = 1.25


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


def predicted_margin(probability):
    values = probability.topk(2, dim=1).values
    return values[:, 0] - values[:, 1]


def predict_from_cached(probabilities, auxiliary, threshold):
    main = probabilities[:, 0]
    routed = predicted_margin(main) < threshold
    predictions = main.argmax(dim=1)
    if routed.any():
        selected = probabilities[:, (0, *auxiliary), :][routed].mean(dim=1)
        predictions[routed] = selected.argmax(dim=1)
    return predictions, routed


def accuracy(predictions, targets):
    return int(predictions.eq(targets).sum())


def candidate_thresholds(margins):
    ordered = margins.sort().values
    values = {0.0}
    for budget in ROUTE_BUDGETS[1:]:
        index = min(len(ordered) - 1, int(len(ordered) * budget))
        values.add(float(ordered[index]))
    return sorted(values)


def choose_policy(probabilities, targets):
    main = probabilities[:, 0]
    margins = predicted_margin(main)
    candidates = []
    for count in (1, 2):
        for auxiliary in combinations((1, 2), count):
            for threshold in candidate_thresholds(margins):
                predictions, routed = predict_from_cached(probabilities, auxiliary, threshold)
                average_calls = 1 + len(auxiliary) * routed.float().mean().item()
                if average_calls > MAX_AVERAGE_CALLS + 1e-8:
                    continue
                candidates.append({
                    "auxiliary_indices": list(auxiliary),
                    "threshold": threshold,
                    "validation_correct": accuracy(predictions, targets),
                    "validation_accuracy": 100 * accuracy(predictions, targets) / len(targets),
                    "validation_routed": int(routed.sum()),
                    "validation_routed_percent": 100 * routed.float().mean().item(),
                    "validation_average_model_calls": average_calls,
                })
    if not candidates:
        raise RuntimeError("No cascade candidate satisfies the model-call budget")
    # Độ chính xác is primary. Ties favor fewer expected calls, then fewer auxiliary models.
    selected = max(candidates, key=lambda row: (
        row["validation_correct"],
        -row["validation_average_model_calls"],
        -len(row["auxiliary_indices"]),
    ))
    return selected, candidates


@torch.inference_mode()
def evaluate_policy(models, frontend, loader, auxiliary, threshold, batch_size):
    all_predictions, all_targets, routed_count = [], [], 0
    total_calls = 0
    for waveforms, targets in loader:
        features = frontend(waveforms)
        main = torch.cat([
            models[0](part).softmax(dim=1) for part in features.split(batch_size)
        ])
        routed = predicted_margin(main) < threshold
        predictions = main.argmax(dim=1)
        calls = len(targets)
        if routed.any():
            routed_features = features[routed]
            ensemble = main[routed].clone()
            for index in auxiliary:
                ensemble += torch.cat([
                    models[index](part).softmax(dim=1)
                    for part in routed_features.split(batch_size)
                ])
            ensemble /= 1 + len(auxiliary)
            predictions[routed] = ensemble.argmax(dim=1)
            routed_count += int(routed.sum())
            calls += len(auxiliary) * int(routed.sum())
        all_predictions.append(predictions)
        all_targets.append(targets)
        total_calls += calls
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    confusion = torch.bincount(
        targets * len(loader.dataset.labels) + predictions,
        minlength=len(loader.dataset.labels) ** 2,
    ).reshape(len(loader.dataset.labels), len(loader.dataset.labels))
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
    parser.add_argument("--output", type=Path, default=Path("results/scenario_j_budgeted_cascade.json"))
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
    checkpoint_paths = [resolve_checkpoint(name, args.weights_root) for name in CHECKPOINTS]
    loaded = [load_checked_model(path, "gsc_v2", labels, "cpu") for path in checkpoint_paths]
    models = [model.eval() for model, _ in loaded]

    print(f"Đang lưu kết quả dự đoán từ ba checkpoint cho {len(validation.dataset):,} mẫu xác thực.")
    validation_probabilities, validation_targets = collect_probabilities(
        models, frontend, validation, args.batch_size,
    )
    selected, candidates = choose_policy(validation_probabilities, validation_targets)
    auxiliary = selected["auxiliary_indices"]
    threshold = selected["threshold"]
    print(
        f"Tập xác thực: checkpoint phụ được chọn={auxiliary}, ngưỡng={threshold:.6f} "
        f"độ chính xác={selected['validation_accuracy']:.4f}% "
        f"lượt gọi mô hình={selected['validation_average_model_calls']:.3f}/mẫu"
    )
    del validation_probabilities, validation_targets

    test = build_loader(
        "gsc_v2", "testing", root=root, batch_size=args.batch_size, data_seed=args.data_seed,
    )
    if list(test.dataset.labels) != labels:
        raise ValueError("validation and test class orders differ")
    metrics, cascade_predictions, targets = evaluate_policy(
        models, frontend, test, auxiliary, threshold, args.batch_size,
    )

    # The baseline is the already-required main-model pass from the same evaluation.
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
    corrected = int((~main_predictions.eq(targets) & cascade_predictions.eq(targets)).sum())
    regressed = int((main_predictions.eq(targets) & ~cascade_predictions.eq(targets)).sum())

    report = {
        "dataset": "gsc_v2",
        "data_seed": args.data_seed,
        "checkpoint_paths": [str(path) for path in checkpoint_paths],
        "checkpoints": [
            {"path": str(path), "parameters": info["parameters"]}
            for path, (_, info) in zip(checkpoint_paths, loaded)
        ],
        "max_average_model_calls": MAX_AVERAGE_CALLS,
        "selection": "highest validation accuracy subject to average model-call budget; ties favor fewer calls",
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
    show_report("J", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
