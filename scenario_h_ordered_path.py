"""Đánh giá quy hoạch động đường đi có thứ tự giới hạn dải so với CircleMatch gốc."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import statistics
import time
from copy import deepcopy
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from circlematch.models import CircleMatch
from circlematch.models.circular import CircularKeywordStateHead
from scenario_report import show_report
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    configure_terminal,
    load_checked_model,
    load_feature_store,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
)


def ordered_path_banded(head: CircularKeywordStateHead, emissions: torch.Tensor) -> torch.Tensor:
    """Score all strictly increasing paths, omitting infeasible state/frame pairs."""
    states = head.num_states
    if emissions.ndim != 4 or emissions.shape[2] != states:
        raise ValueError("emissions must be [B, keyword, state, time]")
    frames = emissions.shape[-1]
    if frames < states:
        raise ValueError("time dimension is shorter than the state chain")

    temperature = head.path_temperature
    inverse_temperature = 1.0 / temperature
    width = frames - states + 1
    with torch.autocast(device_type=emissions.device.type, enabled=False):
        work = emissions.float()
        score = work[:, :, 0, :width] * inverse_temperature
        for state in range(1, states):
            # At state m, j indexes absolute frame m+j. At the previous
            # state, an absolute frame (m-1)+i precedes m+j iff i <= j.
            current = work[:, :, state, state:state + width]
            prefix = torch.logcumsumexp(score, dim=-1)
            score = torch.add(prefix, current, alpha=inverse_temperature)
        log_path_count = (
            math.lgamma(frames + 1)
            - math.lgamma(states + 1)
            - math.lgamma(frames - states + 1)
        )
        log_partition = torch.logsumexp(score, dim=-1)
        result = (temperature / states) * (log_partition - log_path_count)
    return result.to(dtype=emissions.dtype)


def optimized_copy(model: CircleMatch) -> CircleMatch:
    """Install the experimental scorer on a single copy of the loaded model."""
    copy = deepcopy(model)
    head = copy.circular_head
    head.ordered_path_score = MethodType(ordered_path_banded, head)
    return copy


def check_exact_paths() -> list[dict]:
    """Check the score and input gradient against explicit path enumeration."""
    results = []
    generator = torch.Generator().manual_seed(19)
    for states, frames, temperature in ((2, 2, 0.25), (3, 7, 0.37), (5, 12, 1.0)):
        head = CircularKeywordStateHead(num_states=states, path_temperature=temperature)
        emissions = torch.randn(2, 3, states, frames, generator=generator, requires_grad=True)
        actual = ordered_path_banded(head, emissions)
        paths = list(itertools.combinations(range(frames), states))
        scores = torch.stack(
            [sum(emissions[:, :, state, frame] for state, frame in enumerate(path)) for path in paths],
            dim=-1,
        )
        expected = (temperature / states) * (
            torch.logsumexp(scores / temperature, dim=-1) - math.log(len(paths))
        )
        actual_grad, = torch.autograd.grad(actual.sum(), emissions)
        expected_grad, = torch.autograd.grad(expected.sum(), emissions)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=1e-5)
        results.append({
            "states": states,
            "frames": frames,
            "temperature": temperature,
            "paths": len(paths),
            "max_score_error": (actual - expected).abs().max().item(),
            "max_gradient_error": (actual_grad - expected_grad).abs().max().item(),
        })
    return results


def classification_metrics(logits, targets):
    classes = logits.shape[1]
    confusion = torch.bincount(
        targets * classes + logits.argmax(dim=1), minlength=classes ** 2,
    ).reshape(classes, classes)
    return metrics_from_confusion(confusion, F.cross_entropy(logits, targets, reduction="sum").item())


@torch.inference_mode()
def evaluate_pair(original, optimized, store, batch_size):
    original_logits, optimized_logits = [], []
    for features in store.features.split(batch_size):
        original_logits.append(original(features))
        optimized_logits.append(optimized(features))
    before, after = torch.cat(original_logits), torch.cat(optimized_logits)
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)
    expected_labels, actual_labels = before.argmax(dim=1), after.argmax(dim=1)
    return {
        "original": classification_metrics(before, store.targets),
        "optimized": classification_metrics(after, store.targets),
        "changed_predictions": int((expected_labels != actual_labels).sum()),
        "max_logit_error": (before - after).abs().max().item(),
    }


def paired_latency(original, optimized, inputs, repeats, warmup):
    times = [[], []]
    methods = (original, optimized)
    for iteration in range(warmup + repeats):
        value = inputs[iteration % len(inputs)]
        # Alternate order to balance the effect of warm caches and CPU drift.
        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            started = time.perf_counter_ns()
            methods[index](value)
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            if iteration >= warmup:
                times[index].append(elapsed_ms)

    def summarize(values):
        return {
            "p50_ms": statistics.median(values),
            "p95_ms": sorted(values)[math.ceil(len(values) * 0.95) - 1],
        }

    before, after = map(summarize, times)
    return {
        "original": before,
        "optimized": after,
        "p50_reduction_percent": 100 * (1 - after["p50_ms"] / before["p50_ms"]),
    }


@torch.inference_mode()
def benchmark_pair(original, optimized, features, repeats, warmup):
    results = {}
    for batch in (1, len(features)):
        feature_batches = features.split(batch)
        emissions = [
            original.circular_head.state_emissions(original.encode(inputs))
            for inputs in feature_batches
        ]
        results[str(batch)] = {
            "ordered_path": paired_latency(
                original.circular_head.ordered_path_score,
                optimized.circular_head.ordered_path_score,
                emissions, repeats, warmup,
            ),
            "log_mel_to_logits": paired_latency(
                original, optimized, feature_batches, repeats, warmup,
            ),
        }
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", action="append", help="lặp lại để so sánh nhiều checkpoint")
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=160)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_h_ordered_path.json"))
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.repeats) < 1 or args.warmup < 0:
        parser.error("batch size, threads and repeats must be positive; warmup must be nonnegative")
    return args


def main():
    configure_terminal()
    args = parse_args()
    torch.set_num_threads(args.threads)
    checks = check_exact_paths()
    print(f"Đã duyệt hết các đường đi: đạt {len(checks)} phép thử điểm số và gradient.")
    root = resolve_data_root(args.data_root, "gsc_v2")
    store = load_feature_store("gsc_v2", root, "cpu", args.batch_size, 0, args.data_seed)
    # Time the same real keyword clips with both implementations.
    benchmark_indices = (store.targets >= 2).nonzero(as_tuple=True)[0][:32]
    if len(benchmark_indices) < 2:
        raise ValueError("need at least two keyword clips for the latency benchmark")
    benchmark_features = store.features[benchmark_indices]
    print(f"GSC v2 tập kiểm tra chính thức | {len(store):,} mẫu | số luồng CPU={args.threads} | FP32")
    results = []
    for filename in args.checkpoint or ("D16_09.pt", "D32_01.pt"):
        checkpoint = resolve_checkpoint(filename, args.weights_root)
        original, info = load_checked_model(checkpoint, "gsc_v2", store.labels, "cpu")
        if not isinstance(original, CircleMatch):
            raise ValueError(f"{checkpoint} is not a CircleMatch model")
        optimized = optimized_copy(original)
        print(f"{checkpoint.name}: đang đánh giá dự đoán trên toàn bộ tập kiểm tra.", flush=True)
        classification = evaluate_pair(original, optimized, store, args.batch_size)
        latency = benchmark_pair(original, optimized, benchmark_features, args.repeats, args.warmup)
        frames = store.features.shape[-1]
        states = original.circular_head.num_states
        results.append({
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "parameters": info["parameters"],
            "states": states,
            "frames_per_state": {"original": frames, "optimized": frames - states + 1},
            "classification": classification,
            "latency_by_batch": latency,
        })
    report = {
        "dataset": "gsc_v2",
        "split": "testing",
        "data_seed": args.data_seed,
        "data": store.provenance,
        "chính xác_path_checks": checks,
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "threads": args.threads,
        "evaluation_batch_size": args.batch_size,
        "benchmark_repeats_per_variant": args.repeats,
        "benchmark_warmup_per_variant": args.warmup,
        "benchmark_inputs": [store.paths[index] for index in benchmark_indices.tolist()],
        "latency_unit": "milliseconds per batch",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print()
    show_report("H", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
