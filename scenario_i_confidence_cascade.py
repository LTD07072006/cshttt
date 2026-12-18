"""Đánh giá liệu kết hợp checkpoint có chọn lọc theo độ tin cậy có cải thiện độ chính xác trên GSC v2 hay không."""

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
VALIDATION_BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


@torch.inference_mode()
def load_features(loader, frontend):
    features, labels = [], []
    for waveforms, targets in loader:
        features.append(frontend(waveforms))
        labels.append(targets)
    return torch.cat(features), torch.cat(labels)


def probabilities(model, features, batch_size):
    return torch.cat([model(batch).softmax(dim=1) for batch in features.split(batch_size)])


def predicted_margin(probability):
    top_two = probability.topk(2, dim=1).values
    return top_two[:, 0] - top_two[:, 1]


def ensemble_probabilities(main_probability, auxiliary_models, features, batch_size):
    total = main_probability.clone()
    for model in auxiliary_models:
        total += probabilities(model, features, batch_size)
    return total / (1 + len(auxiliary_models))


def select_threshold(main_probability, auxiliary_models, features, targets, batch_size):
    margin = predicted_margin(main_probability)
    ordered_margin = margin.sort().values
    # A strict comparison keeps tied margins on the same side of the gate.
    thresholds = [(0.0, 0.0)] + [
        (budget, float(ordered_margin[int(len(targets) * budget)]))
        for budget in VALIDATION_BUDGETS
    ]
    max_mask = margin < thresholds[-1][1]
    main_labels = main_probability.argmax(dim=1)
    ensemble_labels = main_labels.clone()
    if max_mask.any():
        ensemble_labels[max_mask] = ensemble_probabilities(
            main_probability[max_mask], auxiliary_models, features[max_mask], batch_size,
        ).argmax(dim=1)
    candidates = []
    for budget, threshold in thresholds:
        mask = margin < threshold
        predicted = torch.where(mask, ensemble_labels, main_labels)
        candidates.append({
            "budget": budget,
            "threshold": threshold,
            "routed": int(mask.sum()),
            "correct": int(predicted.eq(targets).sum()),
        })
    selected = max(candidates, key=lambda row: (row["correct"], -row["routed"]))
    return selected, candidates


def cascade_predictions(main_probability, auxiliary_models, features, threshold, batch_size):
    """Run auxiliary models only for clips with a top-two margin below threshold."""
    routed = predicted_margin(main_probability) < threshold
    result = main_probability.argmax(dim=1)
    if routed.any():
        result[routed] = ensemble_probabilities(
            main_probability[routed], auxiliary_models, features[routed], batch_size,
        ).argmax(dim=1)
    return result, routed


def metrics(predictions, targets, num_classes):
    confusion = torch.bincount(
        targets * num_classes + predictions, minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    result = metrics_from_confusion(confusion)
    del result["loss"]
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_i_confidence_cascade.json"))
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
    models = [model for model, _ in loaded]
    print(f"Đang hiệu chỉnh trên {len(validation.dataset):,} mẫu xác thực GSC v2.")
    features, targets = load_features(validation, frontend)
    main_probability = probabilities(models[0], features, args.batch_size)
    selected, candidates = select_threshold(
        main_probability, models[1:], features, targets, args.batch_size,
    )
    del features, targets, main_probability
    threshold = selected["threshold"]
    print(
        f"Ngưỡng trên tập xác thực={threshold:.6f} | số mẫu chuyển tiếp={selected['routed']:,}"
        f" | dự đoán đúng {candidates[0]['correct']:,} → {selected['correct']:,}",
    )

    test = build_loader(
        "gsc_v2", "testing", root=root, batch_size=args.batch_size, data_seed=args.data_seed,
    )
    if list(test.dataset.labels) != labels:
        raise ValueError("validation and test class orders differ")
    print(f"Đang đánh giá ngưỡng cố định trên {len(test.dataset):,} mẫu kiểm tra.")
    features, targets = load_features(test, frontend)
    main_probability = probabilities(models[0], features, args.batch_size)
    original = main_probability.argmax(dim=1)
    cascade, routed = cascade_predictions(
        main_probability, models[1:], features, threshold, args.batch_size,
    )
    baseline_metrics = metrics(original, targets, len(labels))
    cascade_metrics = metrics(cascade, targets, len(labels))
    original_correct = original.eq(targets)
    cascade_correct = cascade.eq(targets)
    report = {
        "dataset": "gsc_v2",
        "data_seed": args.data_seed,
        "device": "cpu",
        "torch": torch.__version__,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "checkpoints": [
            {"path": str(path), "parameters": info["parameters"]}
            for path, (_, info) in zip(paths, loaded)
        ],
        "validation": {
            "data": validation.dataset.provenance(),
            "candidates": candidates,
            "selected": selected,
        },
        "test": {
            "data": test.dataset.provenance(),
            "baseline": baseline_metrics,
            "cascade": cascade_metrics,
            "routed": int(routed.sum()),
            "routed_percent": 100 * routed.float().mean().item(),
            "average_model_calls": 1 + (len(models) - 1) * routed.float().mean().item(),
            "corrected": int((~original_correct & cascade_correct).sum()),
            "regressed": int((original_correct & ~cascade_correct).sum()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print()
    show_report("I", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
