"""Khảo sát mức phạt khoảng cách tối thiểu mềm cho đường đi prototype có thứ tự.

Không sửa phần cài đặt CircleMatch gốc hay checkpoint. Kịch bản chỉ thay điểm đường đi có thứ tự trên bản sao thử nghiệm khi chạy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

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


PREFERRED_GAPS = (1, 2, 3, 4)
PENALTIES = (0.0, 0.25, 0.5, 1.0, 2.0)


def soft_gap_path_score(emissions, states, temperature, preferred_gap, penalty):
    """Log-mean-exp over ordered paths, softly downweighting adjacent states."""
    if emissions.ndim != 4 or emissions.shape[2] != states:
        raise ValueError("emissions must be [batch, class, state, time]")
    frames = emissions.shape[-1]
    if frames < states or preferred_gap < 1 or preferred_gap >= frames:
        raise ValueError("invalid frame, state, or preferred gap count")
    if temperature <= 0 or penalty < 0:
        raise ValueError("temperature must be positive and penalty nonnegative")

    def transition(previous):
        components = []
        if frames > preferred_gap:
            prefix = torch.logcumsumexp(previous, dim=-1)
            long_gap = torch.cat(
                (
                    previous.new_full((*previous.shape[:-1], preferred_gap), -torch.inf),
                    prefix[..., :frames - preferred_gap],
                ),
                dim=-1,
            )
            components.append(long_gap)
        for gap in range(1, preferred_gap):
            shifted = F.pad(previous[..., :-gap], (gap, 0), value=-torch.inf)
            relative_shortfall = (preferred_gap - gap) / preferred_gap
            components.append(
                shifted - (penalty * relative_shortfall * relative_shortfall / temperature)
            )
        return torch.logsumexp(torch.stack(components, dim=-2), dim=-2)

    with torch.autocast(device_type=emissions.device.type, enabled=False):
        scaled = emissions.float() / temperature
        path = scaled[:, :, 0, :]
        for state_index in range(1, states):
            path = scaled[:, :, state_index, :] + transition(path)
        log_partition = torch.logsumexp(path, dim=-1)

        # Normalize by the partition function of the same path prior with zero
        # emissions, so the prior alone does not dịch class scores.
        prior = scaled.new_zeros((1, 1, frames))
        for _ in range(1, states):
            prior = transition(prior)
        log_prior_partition = torch.logsumexp(prior, dim=-1)
        result = temperature * (log_partition - log_prior_partition) / states
    return result.to(dtype=emissions.dtype)


def make_scorer(preferred_gap, penalty):
    def scorer(head, emissions):
        return soft_gap_path_score(
            emissions,
            head.num_states,
            head.path_temperature,
            preferred_gap,
            penalty,
        )
    return scorer


@torch.inference_mode()
def load_split_features(root, subset, batch_size, data_seed):
    loader = build_loader(
        "gsc_v2", subset, root=root, batch_size=batch_size, data_seed=data_seed,
    )
    frontend = MelFrontend().eval()
    feature_rows, target_rows = [], []
    for waveforms, targets in loader:
        feature_rows.append(frontend(waveforms))
        target_rows.append(targets)
    return SimpleNamespace(
        features=torch.cat(feature_rows),
        targets=torch.cat(target_rows),
        labels=list(loader.dataset.labels),
        provenance=loader.dataset.provenance(),
    )


@torch.inference_mode()
def collect_path_features(model, feature_store, batch_size):
    phase_features, emissions, base_logits = [], [], []
    for features in feature_store.features.split(batch_size):
        logits, details = model.forward_with_details(features)
        phase_features.append(details["phase_features"])
        emissions.append(details["emissions"])
        base_logits.append(logits)
    return torch.cat(phase_features), torch.cat(emissions), torch.cat(base_logits)


def logits_with_path(head, phase_features, ordered_score):
    features = phase_features.clone()
    features[..., -1] = ordered_score
    scorer_features = head.dropout(features)
    logits = head.phase_scorer(scorer_features).squeeze(-1)
    if head.class_phase_residual is not None:
        logits = logits + torch.einsum(
            "bkf,kf->bk", scorer_features, head.class_phase_residual,
        )
    return logits + head.keyword_bias


def accuracy(logits, targets):
    return 100.0 * logits.argmax(dim=1).eq(targets).float().mean().item()


def classification_metrics(logits, targets):
    classes = logits.shape[1]
    predictions = logits.argmax(dim=1)
    confusion = torch.bincount(
        targets * classes + predictions, minlength=classes ** 2,
    ).reshape(classes, classes)
    result = metrics_from_confusion(confusion)
    del result["loss"]
    return result


@torch.inference_mode()
def evaluate_candidates(model, store, phase_features, emissions, batch_size):
    candidates = []
    base_logits = []
    for begin in range(0, len(store.targets), batch_size):
        end = min(len(store.targets), begin + batch_size)
        base_logits.append(logits_with_path(
            model.circular_head,
            phase_features[begin:end],
            model.circular_head.ordered_path_score(emissions[begin:end]),
        ))
    base_logits = torch.cat(base_logits)
    identity_scorer = make_scorer(preferred_gap=2, penalty=0.0)
    identity_errors = []
    for begin in range(0, len(store.targets), batch_size):
        end = min(len(store.targets), begin + batch_size)
        original_score = model.circular_head.ordered_path_score(emissions[begin:end])
        identity_score = identity_scorer(model.circular_head, emissions[begin:end])
        identity_errors.append((original_score - identity_score).abs().max())
    identity_error = torch.stack(identity_errors).max().item()
    if identity_error > 2e-5:
        raise RuntimeError(f"zero-penalty scorer differs from original by {identity_error:.3g}")
    candidates.append({
        "preferred_gap": 1,
        "penalty": 0.0,
        "accuracy": accuracy(base_logits, store.targets),
        "kind": "original ordered path",
        "zero_penalty_max_score_error": identity_error,
    })

    for preferred_gap in PREFERRED_GAPS[1:]:
        for penalty in PENALTIES[1:]:
            scorer = make_scorer(preferred_gap, penalty)
            candidate_logits = []
            for begin in range(0, len(store.targets), batch_size):
                end = min(len(store.targets), begin + batch_size)
                path_score = scorer(model.circular_head, emissions[begin:end])
                logits = logits_with_path(
                    model.circular_head, phase_features[begin:end], path_score,
                )
                candidate_logits.append(logits)
            candidate_logits = torch.cat(candidate_logits)
            candidates.append({
                "preferred_gap": preferred_gap,
                "penalty": penalty,
                "accuracy": accuracy(candidate_logits, store.targets),
                "kind": "soft minimum-gap prior",
            })
    selected = max(candidates, key=lambda row: (
        row["accuracy"], -row["penalty"], -row["preferred_gap"],
    ))
    return candidates, selected, base_logits


@torch.inference_mode()
def selected_logits(model, store, phase_features, emissions, batch_size, selected):
    scorer = make_scorer(selected["preferred_gap"], selected["penalty"])
    logits = []
    for begin in range(0, len(store.targets), batch_size):
        end = min(len(store.targets), begin + batch_size)
        path_score = scorer(model.circular_head, emissions[begin:end])
        logits.append(logits_with_path(
            model.circular_head, phase_features[begin:end], path_score,
        ))
    return torch.cat(logits)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_m_soft_gap_path.json"))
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
    candidates, selected, baseline_validation_logits = evaluate_candidates(
        model, validation, phase_features, emissions, args.batch_size,
    )
    if abs(accuracy(original_logits, validation.targets) - accuracy(baseline_validation_logits, validation.targets)) > 1e-5:
        raise RuntimeError("cached baseline readout differs from the original model output")
    test = load_split_features(root, "testing", args.batch_size, args.data_seed)
    if test.labels != validation.labels:
        raise ValueError("validation and test class orders differ")
    test_features, test_emissions, test_original_logits = collect_path_features(
        model, test, args.batch_size,
    )
    selected_test_logits = selected_logits(
        model, test, test_features, test_emissions, args.batch_size, selected,
    )
    test_metrics = classification_metrics(selected_test_logits, test.targets)
    baseline_test_metrics = classification_metrics(test_original_logits, test.targets)
    report = {
        "dataset": "gsc_v2",
        "checkpoint": str(checkpoint),
        "parameters": info["parameters"],
        "data_seed": args.data_seed,
        "selection": "highest clean-validation accuracy; ties prefer weaker and smaller gap prior",
        "algorithm": {
            "description": "soft prior discouraging short gaps between adjacent ordered prototype states; no learned parameters are added",
            "preferred_gap_candidates_frames": list(PREFERRED_GAPS),
            "penalty_candidates": list(PENALTIES),
            "normalization": "subtract log partition of the same gap prior with zero emissions",
        },
        "validation": {
            "provenance": validation.provenance,
            "baseline_accuracy": accuracy(original_logits, validation.targets),
            "candidates": candidates,
            "selected": selected,
        },
        "test": {
            "provenance": test.provenance,
            "baseline": baseline_test_metrics,
            "selected_variant": test_metrics,
            "delta_accuracy_pp": test_metrics["accuracy"] - baseline_test_metrics["accuracy"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print()
    show_report("M", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
