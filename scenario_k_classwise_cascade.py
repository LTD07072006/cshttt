"""Chọn ngưỡng cascade riêng cho từng lớp theo ngân sách tính toán trên tập validation."""

from __future__ import annotations

import argparse
import json
import math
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
AUXILIARY_SETS = ((1,), (2,), (1, 2))
PER_CLASS_ROUTE_BUDGETS = (0.0, 0.10, 0.20, 0.30, 0.40)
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


def options_for_class(probabilities, targets, predicted_classes, class_id):
    rows = predicted_classes.eq(class_id).nonzero(as_tuple=True)[0]
    main = probabilities[rows, 0]
    target = targets[rows]
    margins = predicted_margin(main)
    ordered = margins.sort().values
    candidate_rows = []
    for auxiliary in AUXILIARY_SETS:
        thresholds = [0.0]
        for budget in PER_CLASS_ROUTE_BUDGETS[1:]:
            index = min(len(ordered) - 1, int(len(ordered) * budget))
            thresholds.append(float(ordered[index]))
        for threshold in sorted(set(thresholds)):
            routed = margins < threshold
            predicted = main.argmax(dim=1)
            if routed.any():
                ensemble = probabilities[rows[routed]][:, (0, *auxiliary), :].mean(dim=1)
                predicted[routed] = ensemble.argmax(dim=1)
            candidate_rows.append({
                "auxiliary_indices": list(auxiliary),
                "threshold": threshold,
                "routed": int(routed.sum()),
                "extra_calls": int(routed.sum()) * len(auxiliary),
                "correct": int(predicted.eq(target).sum()),
                "class_samples": len(rows),
            })
    # Keep the best option for each compute cost; fewer auxiliaries win chính xác ties.
    by_cost = {}
    for row in candidate_rows:
        cost = row["extra_calls"]
        prior = by_cost.get(cost)
        rank = (row["correct"], -len(row["auxiliary_indices"]))
        if prior is None or rank > (prior["correct"], -len(prior["auxiliary_indices"])):
            by_cost[cost] = row
    return list(by_cost.values())


def choose_policy(probabilities, targets, num_classes):
    main_predictions = probabilities[:, 0].argmax(dim=1)
    per_class_options = [
        options_for_class(probabilities, targets, main_predictions, class_id)
        for class_id in range(num_classes)
    ]
    max_extra_calls = math.floor(MAX_AVERAGE_CALLS * len(targets) - len(targets) + 1e-9)
    # Dynamic programming over extra model calls. Each predicted class contributes
    # chính xácly one threshold/auxiliary policy, selected using validation labels only.
    states = {0: (0, [])}
    for options in per_class_options:
        updated = {}
        for spent, (correct, choices) in states.items():
            for option_index, option in enumerate(options):
                new_spent = spent + option["extra_calls"]
                if new_spent > max_extra_calls:
                    continue
                score = correct + option["correct"]
                prior = updated.get(new_spent)
                if prior is None or score > prior[0]:
                    updated[new_spent] = (score, choices + [option_index])
        states = updated
        if not states:
            raise RuntimeError("No classwise policy satisfies the average model-call budget")
    spent, (correct, choices) = max(states.items(), key=lambda item: (item[1][0], -item[0]))
    policy = []
    for class_id, (options, choice) in enumerate(zip(per_class_options, choices)):
        row = dict(options[choice])
        row["predicted_class"] = class_id
        row["validation_routed_percent"] = 100 * row["routed"] / row["class_samples"]
        policy.append(row)
    return policy, {
        "correct": correct,
        "accuracy": 100 * correct / len(targets),
        "extra_calls": spent,
        "average_model_calls": 1 + spent / len(targets),
        "max_extra_calls": max_extra_calls,
    }


@torch.inference_mode()
def evaluate_policy(models, frontend, loader, policy, batch_size):
    all_predictions, all_targets = [], []
    routed_count = total_extra_calls = 0
    for waveforms, targets in loader:
        features = frontend(waveforms)
        main = torch.cat([
            models[0](part).softmax(dim=1) for part in features.split(batch_size)
        ])
        predictions = main.argmax(dim=1)
        initial_predictions = predictions.clone()
        margins = predicted_margin(main)
        for row in policy:
            candidate = initial_predictions.eq(row["predicted_class"])
            route_local = candidate & (margins < row["threshold"])
            indices = route_local.nonzero(as_tuple=True)[0]
            if not len(indices):
                continue
            ensemble = main[indices].clone()
            for model_index in row["auxiliary_indices"]:
                ensemble += torch.cat([
                    models[model_index](part).softmax(dim=1)
                    for part in features[indices].split(batch_size)
                ])
                total_extra_calls += len(indices)
            ensemble /= 1 + len(row["auxiliary_indices"])
            predictions[indices] = ensemble.argmax(dim=1)
            routed_count += len(indices)
        all_predictions.append(predictions)
        all_targets.append(targets)
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    classes = len(loader.dataset.labels)
    confusion = torch.bincount(
        targets * classes + predictions, minlength=classes ** 2,
    ).reshape(classes, classes)
    metrics = metrics_from_confusion(confusion)
    del metrics["loss"]
    metrics["routed"] = routed_count
    metrics["routed_percent"] = 100 * routed_count / len(targets)
    metrics["average_model_calls"] = 1 + total_extra_calls / len(targets)
    return metrics, predictions, targets


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_k_classwise_cascade.json"))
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
    policy, validation_summary = choose_policy(
        validation_probabilities, validation_targets, len(labels),
    )
    validation_summary["routed"] = sum(row["routed"] for row in policy)
    validation_summary["routed_percent"] = 100 * validation_summary["routed"] / len(validation_targets)
    print(
        f"Chính sách theo lớp trên tập xác thực: {validation_summary['accuracy']:.4f}% "
        f"| lượt gọi mô hình={validation_summary['average_model_calls']:.3f}/mẫu "
        f"| tỷ lệ chuyển tiếp={validation_summary['routed_percent']:.2f}%"
    )
    del validation_probabilities, validation_targets

    test = build_loader(
        "gsc_v2", "testing", root=root, batch_size=args.batch_size, data_seed=args.data_seed,
    )
    if list(test.dataset.labels) != labels:
        raise ValueError("validation and test class orders differ")
    metrics, predictions, targets = evaluate_policy(
        models, frontend, test, policy, args.batch_size,
    )
    # Compute the main checkpoint baseline from the same test examples.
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
        "checkpoint_paths": [str(path) for path in checkpoint_paths],
        "checkpoints": [
            {"path": str(path), "parameters": info["parameters"]}
            for path, (_, info) in zip(checkpoint_paths, loaded)
        ],
        "max_average_model_calls": MAX_AVERAGE_CALLS,
        "selection": "per-predicted-class gates via dynamic programming; validation accuracy maximized under a global extra-call budget",
        "validation": {
            "provenance": validation.dataset.provenance(),
            "summary": validation_summary,
            "policy_by_class": policy,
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
    show_report("K", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
