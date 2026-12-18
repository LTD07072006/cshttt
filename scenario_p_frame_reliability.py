"""Đánh giá trọng số độ tin cậy frame trong Circle Matching trên các cặp âm thanh GSC v2."""

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT, DEFAULT_WEIGHTS_ROOT, add_white_noise, configure_terminal,
    load_checked_model, metrics_from_confusion, resolve_checkpoint, resolve_data_root,
)
from scenario_report import show_report


TASK = "gsc_v2"
SNRS = (20, 10, 0)
TARGET_CONDITION = "white_10db"
MAX_CLEAN_DROP_PP = 0.5
POLICIES = tuple(product(("spectral_excess", "low_band_energy"), (0.5, 1.0, 2.0, 4.0), (False, True)))


def frame_reliability(features):
    """Relative speech cues from the clip's log-Mel features, with a nonzero floor."""
    db = features[:, 0]
    floor = torch.quantile(db, 0.2, dim=-1, keepdim=True)
    spectral_excess = (db - floor - 3).clamp_min(0).mean(dim=1)
    db_to_log_power = math.log(10) / 10
    low_db = torch.logsumexp(db[:, :16] * db_to_log_power, dim=1) / db_to_log_power
    low_excess = (low_db - torch.quantile(low_db, 0.2, dim=-1, keepdim=True)).clamp_min(0)

    def normalize(salience):
        smoothed = F.avg_pool1d(salience.unsqueeze(1), 5, stride=1, padding=2, count_include_pad=False).squeeze(1)
        scale = torch.quantile(smoothed, 0.9, dim=-1, keepdim=True).clamp_min(6)
        return 0.10 + 0.90 * (smoothed / scale).clamp(0, 1)

    return {"spectral_excess": normalize(spectral_excess), "low_band_energy": normalize(low_excess)}


def weighted_descriptor(head, details, log_weight, weight_path):
    emissions = details["emissions"]
    prior = log_weight[:, None, None, :]
    evidence = torch.logsumexp(emissions + prior, dim=-1) - torch.logsumexp(prior, dim=-1)
    locations = (emissions / head.location_temperature + prior).softmax(dim=-1)
    real, imag = head.circular_moments(locations)
    magnitude = (real.square() + imag.square() + 1e-8).sqrt().flatten(start_dim=2)
    r, i = real[..., 0], imag[..., 0]
    cross_real = r[:, :, 1:] * r[:, :, :-1] + i[:, :, 1:] * i[:, :, :-1]
    cross_imag = i[:, :, 1:] * r[:, :, :-1] - r[:, :, 1:] * i[:, :, :-1]
    ordered = details["ordered_score"]
    if weight_path:
        # Reweight paths by the product of their frame weights. Subtract the
        # score with zero emissions to normalize by the weighted path count.
        path_prior = head.path_temperature * prior
        normalizer = head.ordered_path_score(path_prior.expand(-1, 1, head.num_states, -1))
        ordered = head.ordered_path_score(emissions + path_prior) - normalizer
    return torch.cat((evidence, magnitude, cross_real, cross_imag, ordered.unsqueeze(-1)), dim=-1)


def descriptor_logits(head, descriptor):
    logits = head.phase_scorer(descriptor).squeeze(-1) + head.keyword_bias
    if head.class_phase_residual is not None:
        logits = logits + torch.einsum("bkf,kf->bk", descriptor, head.class_phase_residual)
    return logits


def weighted_logits(head, details, log_weight, weight_path):
    return descriptor_logits(head, weighted_descriptor(head, details, log_weight, weight_path))


@torch.inference_mode()
def evaluate(model, frontend, waveforms, targets, batch_size, policies):
    predictions = {policy: [] for policy in (None, *policies)}
    identity_error = None
    for batch in waveforms.split(batch_size):
        features = frontend(batch)
        logits, details = model.forward_with_details(features)
        predictions[None].append(logits.argmax(dim=1))
        if identity_error is None:
            reproduced = weighted_logits(model.circular_head, details, torch.zeros_like(features[:, 0, 0]), True)
            identity_error = (reproduced - logits).abs().max().item()
            torch.testing.assert_close(reproduced, logits, atol=1e-5, rtol=1e-5)
        cues = frame_reliability(features)
        for policy in policies:
            cue, strength, weight_path = policy
            updated = weighted_logits(model.circular_head, details, strength * cues[cue].log(), weight_path)
            predictions[policy].append(updated.argmax(dim=1))

    classes = model.circular_head.num_classes
    original_correct = torch.cat(predictions[None]).eq(targets)
    results = {}
    for policy, chunks in predictions.items():
        predicted = torch.cat(chunks)
        confusion = torch.bincount(targets * classes + predicted, minlength=classes ** 2).reshape(classes, classes)
        metrics = metrics_from_confusion(confusion)
        del metrics["loss"]
        correct = predicted.eq(targets)
        metrics["fixed"] = int((~original_correct & correct).sum())
        metrics["broken"] = int((original_correct & ~correct).sum())
        results[policy] = metrics
    return results, identity_error


def load_split(root, split, args):
    loader = build_loader(TASK, split, root=root, batch_size=args.batch_size, data_seed=args.data_seed)
    waveforms, targets = zip(*loader)
    return torch.cat(waveforms), torch.cat(targets), list(loader.dataset.labels), loader.dataset.provenance()


def noise_conditions(waveforms, seed, levels):
    yield "clean", waveforms
    for index, snr in enumerate(SNRS):
        if snr in levels:
            yield f"white_{snr}db", add_white_noise(waveforms, snr, seed + index)


def policy_description(policy):
    cue, strength, weight_path = policy
    return {"cue": cue, "strength": strength, "weight_ordered_path": weight_path}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--noise-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_p_frame_reliability.json"))
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    return args


def main():
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    root = resolve_data_root(args.data_root, TASK)
    checkpoint = resolve_checkpoint("D16_09.pt", args.weights_root, TASK)
    validation_seed = args.noise_seed + 1000
    print("Đang nạp âm thanh xác thực.", flush=True)
    waveforms, targets, labels, val_data = load_split(root, "validation", args)
    model, info = load_checked_model(checkpoint, TASK, labels, "cpu")
    head = model.circular_head
    if model.model_args["ablation"] != "full" or head.pace_features or head.circular_feature_mode != "full":
        raise ValueError("scenario P requires the standard full CircleMatch descriptor")
    frontend = MelFrontend().eval()
    validation, identity_errors = {}, {}
    for condition, audio in noise_conditions(waveforms, validation_seed, (10,)):
        print(f"Tập xác thực {condition}: {len(targets):,} mẫu, {len(POLICIES)} cấu hình trọng số.", flush=True)
        validation[condition], identity_errors[f"validation_{condition}"] = evaluate(
            model, frontend, audio, targets, args.batch_size, POLICIES,
        )
    del waveforms, targets, audio

    clean, noisy = validation["clean"], validation[TARGET_CONDITION]
    eligible = [policy for policy in POLICIES
                if clean[policy]["accuracy"] >= clean[None]["accuracy"] - MAX_CLEAN_DROP_PP
                and noisy[policy]["false_alarm_rate"] <= noisy[None]["false_alarm_rate"]]
    selected = max(eligible or POLICIES,
                   key=lambda policy: (noisy[policy]["accuracy"], clean[policy]["accuracy"], -policy[1]))
    print(f"Cấu hình chọn theo tập xác thực: {policy_description(selected)}. Đang nạp tập kiểm tra.", flush=True)

    waveforms, targets, test_labels, test_data = load_split(root, "testing", args)
    if test_labels != labels:
        raise ValueError("validation and test class orders differ")
    test = {}
    for condition, audio in noise_conditions(waveforms, args.noise_seed, SNRS):
        print(f"Tập kiểm tra {condition}: so hai bản trên {len(targets):,} dạng sóng giống nhau.", flush=True)
        rows, identity_errors[f"test_{condition}"] = evaluate(model, frontend, audio, targets, args.batch_size, (selected,))
        test[condition] = {"baseline": rows[None], "weighted": rows[selected]}

    report = {
        "dataset": TASK, "checkpoint": str(checkpoint), "parameters": info["parameters"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "data_seed": args.data_seed, "validation_noise_seed": validation_seed, "test_noise_seed": args.noise_seed,
        "snr_db": SNRS, "max_validation_clean_drop_pp": MAX_CLEAN_DROP_PP,
        "zero_weight_max_logit_error": identity_errors,
        "validation": {
            "data": val_data, "selected": policy_description(selected), "constraints_met": selected in eligible,
            "baseline": {"clean": clean[None], TARGET_CONDITION: noisy[None]},
            "candidates": [{**policy_description(policy), "clean_accuracy": clean[policy]["accuracy"],
                            "noisy_accuracy": noisy[policy]["accuracy"], "noisy_far": noisy[policy]["false_alarm_rate"],
                            "eligible": policy in eligible} for policy in POLICIES],
        },
        "test_data": test_data, "test": test,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    show_report("P", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
