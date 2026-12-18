"""Hiệu chỉnh nhiệt độ gộp đường đi mà không sửa mã mô hình CircleMatch."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from scenario_report import show_report
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    configure_terminal,
    load_checked_model,
    resolve_checkpoint,
    resolve_data_root,
)
from scenario_m_soft_gap_path import (
    accuracy,
    classification_metrics,
    collect_path_features,
    load_split_features,
    logits_with_path,
)


TEMPERATURES = (0.05, 0.10, 0.15, 0.25, 0.40, 0.75, 1.00)


def ordered_path_score_at_temperature(emissions, states, temperature):
    if emissions.ndim != 4 or emissions.shape[2] != states:
        raise ValueError("emissions must be [batch, class, state, time]")
    frames = emissions.shape[-1]
    if frames < states or temperature <= 0:
        raise ValueError("invalid frames, states, or path temperature")
    with torch.autocast(device_type=emissions.device.type, enabled=False):
        work = emissions.float()
        score = work[:, :, 0, :]
        impossible_path = score.new_full((*score.shape[:-1], 1), -1.0e4)
        for state_index in range(1, states):
            prefix = temperature * torch.logcumsumexp(score / temperature, dim=-1)
            strictly_before = torch.cat((impossible_path, prefix[..., :-1]), dim=-1)
            score = work[:, :, state_index, :] + strictly_before
        log_path_count = (
            math.lgamma(frames + 1)
            - math.lgamma(states + 1)
            - math.lgamma(frames - states + 1)
        )
        final = temperature * torch.logsumexp(score / temperature, dim=-1)
        return ((final - temperature * log_path_count) / states).to(emissions.dtype)


@torch.inference_mode()
def score_logits(head, phase_features, emissions, batch_size, temperature):
    logits = []
    for begin in range(0, len(phase_features), batch_size):
        end = min(len(phase_features), begin + batch_size)
        path_score = ordered_path_score_at_temperature(
            emissions[begin:end], head.num_states, temperature,
        )
        logits.append(logits_with_path(head, phase_features[begin:end], path_score))
    return torch.cat(logits)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_n_path_temperature.json"))
    args = parser.parse_args()
    if min(args.batch_size, args.threads) <= 0:
        parser.error("batch size and threads must be positive")
    return args


def main():
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    root = resolve_data_root(args.data_root, "gsc_v2")
    checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root)
    validation = load_split_features(root, "validation", args.batch_size, args.data_seed)
    model, info = load_checked_model(checkpoint, "gsc_v2", validation.labels, "cpu")
    model.eval()
    phase_features, emissions, original_logits = collect_path_features(
        model, validation, args.batch_size,
    )
    baseline_temperature = float(model.circular_head.path_temperature)
    candidate_temperatures = sorted(set((*TEMPERATURES, baseline_temperature)))
    candidates = []
    identity_error = None
    for temperature in candidate_temperatures:
        logits = score_logits(
            model.circular_head, phase_features, emissions, args.batch_size, temperature,
        )
        if abs(temperature - baseline_temperature) < 1e-12:
            identity_error = float((logits - original_logits).abs().max())
            if identity_error > 2e-5:
                raise RuntimeError(f"reference temperature differs by {identity_error:.3g} logits")
        candidates.append({
            "path_temperature": temperature,
            "validation_accuracy": accuracy(logits, validation.targets),
            "kind": "original" if abs(temperature - baseline_temperature) < 1e-12 else "alternate pooling temperature",
        })
    selected = max(candidates, key=lambda row: (
        row["validation_accuracy"],
        -abs(row["path_temperature"] - baseline_temperature),
    ))
    if identity_error is None:
        raise RuntimeError("baseline path temperature was not included in the search")

    test = load_split_features(root, "testing", args.batch_size, args.data_seed)
    if test.labels != validation.labels:
        raise ValueError("validation and test class orders differ")
    test_features, test_emissions, test_original_logits = collect_path_features(
        model, test, args.batch_size,
    )
    selected_logits = score_logits(
        model.circular_head, test_features, test_emissions, args.batch_size,
        selected["path_temperature"],
    )
    baseline_metrics = classification_metrics(test_original_logits, test.targets)
    selected_metrics = classification_metrics(selected_logits, test.targets)
    report = {
        "dataset": "gsc_v2",
        "checkpoint": str(checkpoint),
        "parameters": info["parameters"],
        "data_seed": args.data_seed,
        "selection": "highest clean-validation accuracy; ties prefer the original temperature",
        "temperature_candidates": candidate_temperatures,
        "validation": {
            "provenance": validation.provenance,
            "baseline_temperature": baseline_temperature,
            "baseline_accuracy": accuracy(original_logits, validation.targets),
            "identity_max_logit_error": identity_error,
            "candidates": candidates,
            "selected": selected,
        },
        "test": {
            "provenance": test.provenance,
            "baseline": baseline_metrics,
            "selected_variant": selected_metrics,
            "delta_accuracy_pp": selected_metrics["accuracy"] - baseline_metrics["accuracy"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print()
    show_report("N", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
