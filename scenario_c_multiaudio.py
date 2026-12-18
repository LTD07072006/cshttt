"""Kịch bản C mở rộng: độ bền vững theo thời gian trên nhiều mẫu âm thanh.

Đánh giá một số mẫu của từng lớp từ khóa GSC v2 đã biết. Báo cáo độ chính xác, độ tin cậy, độ dịch đỉnh và mức giữ thứ tự prototype. Kịch bản C gốc được giữ nguyên."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend, WaveformPreprocessor
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    choose_device,
    configure_terminal,
    load_checked_model,
    relative_l2,
    resolve_checkpoint,
    resolve_data_root,
)


def parse_int_list(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values:
        raise argparse.ArgumentTypeError("the list cannot be empty")
    return values


def shift_features(features: torch.Tensor, shift_frames: int) -> torch.Tensor:
    length = int(features.shape[-1])
    if abs(shift_frames) >= length:
        return torch.zeros_like(features)
    output = torch.zeros_like(features)
    if shift_frames > 0:
        output[..., shift_frames:] = features[..., :length - shift_frames]
    elif shift_frames < 0:
        amount = abs(shift_frames)
        output[..., :length - amount] = features[..., amount:]
    else:
        output.copy_(features)
    return output


def order_from_weights(weights: torch.Tensor) -> list[int]:
    peaks = weights.argmax(dim=-1).cpu().tolist()
    return [index + 1 for index in sorted(range(len(peaks)), key=lambda i: peaks[i])]


def collect_examples(loader, labels: list[str], per_class: int) -> list[dict]:
    selected: dict[int, list[dict]] = defaultdict(list)
    for index, record in enumerate(loader.dataset.records):
        target = int(record["label"])
        # GSC labels 0 and 1 are unknown/silence; this extension focuses on
        # the fixed keyword classes used by the paper's qualitative example.
        if target < 2 or len(selected[target]) >= per_class:
            continue
        waveform, _ = loader.dataset.load_origin(index)
        selected[target].append({
            "index": index,
            "label_id": target,
            "label": labels[target],
            "path": str(record["path"]),
            "waveform": WaveformPreprocessor(training=False)(waveform),
        })
    examples = [item for target in sorted(selected) for item in selected[target]]
    if not examples:
        raise ScenarioError("no known keyword examples were selected")
    return examples


@torch.inference_mode()
def evaluate_condition(model, frontend, examples: list[dict], features: torch.Tensor,
                       labels: list[str], device: str, batch_size: int,
                       condition: str) -> dict:
    predictions, confidences, peak_displacements = [], [], []
    orders, descriptors = [], []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        batch_features = features[start:start + len(batch)].to(device)
        logits, details = model.forward_with_details(batch_features)
        probabilities = logits.float().softmax(dim=-1)
        predicted_ids = probabilities.argmax(dim=-1).cpu()
        predictions.extend(int(value) for value in predicted_ids)
        confidences.extend(float(probabilities[i, predicted_ids[i]].item()) for i in range(len(batch)))
        for i, example in enumerate(batch):
            weights = details["location_weights"][i, example["label_id"]]
            peaks = weights.argmax(dim=-1).cpu()
            orders.append(order_from_weights(weights))
            descriptors.append(torch.cat((details["moment_real"][i, example["label_id"]].flatten(),
                                          details["moment_imag"][i, example["label_id"]].flatten())).cpu())
            if condition == "original":
                peak_displacements.append(0.0)
            else:
                peak_displacements.append(float(torch.tensor(example["original_peaks"], dtype=torch.float32).sub(peaks.float()).abs().mean().item()))
    targets = [example["label_id"] for example in examples]
    accuracy = 100.0 * sum(pred == target for pred, target in zip(predictions, targets)) / len(targets)
    return {
        "condition": condition,
        "samples": len(examples),
        "accuracy": accuracy,
        "mean_confidence": statistics.mean(confidences),
        "predicted_changes_vs_original": None,
        "mean_peak_displacement_frames": statistics.mean(peak_displacements),
        "prototype_order_retention_percent": None,
        "predictions": predictions,
        "orders": orders,
        "descriptors": descriptors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--shift-frames", type=parse_int_list, default=[-20, -10, 10, 20])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results") / "scenario_c_multiaudio.json")
    return parser.parse_args()


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.per_class <= 0 or args.batch_size <= 0 or args.threads <= 0:
            raise ScenarioError("per-class, batch-size and threads must be positive")
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2")
        loader = build_loader("gsc_v2", "validation", batch_size=1, workers=0,
                              data_seed=args.data_seed, root=root)
        labels = list(loader.dataset.labels)
        examples = collect_examples(loader, labels, args.per_class)
        checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
        model, info = load_checked_model(checkpoint, "gsc_v2", labels, args.device)
        if not hasattr(model, "forward_with_details"):
            raise ScenarioError("selected checkpoint has no circular head/details")
        frontend = MelFrontend().to(args.device).eval()
        waveforms = torch.stack([example["waveform"] for example in examples])
        with torch.inference_mode():
            original_features = frontend(waveforms.to(args.device)).cpu()
        # Record original target-class peak positions once, then reuse them.
        with torch.inference_mode():
            for start in range(0, len(examples), args.batch_size):
                batch = examples[start:start + args.batch_size]
                _, details = model.forward_with_details(original_features[start:start + len(batch)].to(args.device))
                for i, example in enumerate(batch):
                    example["original_peaks"] = details["location_weights"][i, example["label_id"]].argmax(dim=-1).cpu().tolist()
        conditions = [("Gốc", original_features)]
        for shift in args.shift_frames:
            conditions.append((f"dịch {shift:+d} frame", shift_features(original_features, shift)))
        results = []
        original_result = None
        for name, transformed in conditions:
            result = evaluate_condition(model, frontend, examples, transformed, labels,
                                        args.device, args.batch_size, name)
            if original_result is None:
                original_result = result
            else:
                result["predicted_changes_vs_original"] = 100.0 * sum(
                    a != b for a, b in zip(result["predictions"], original_result["predictions"])
                ) / len(examples)
                result["prototype_order_retention_percent"] = 100.0 * sum(
                    a == b for a, b in zip(result["orders"], original_result["orders"])
                ) / len(examples)
            results.append(result)
        print("=" * 112)
        print("KỊCH BẢN C+ — ĐỘ BỀN VỮNG DỊCH THỜI GIAN TRÊN NHIỀU MẪU ÂM THANH")
        print("=" * 112)
        print(f"Tập dữ liệu: từ khóa đã biết trong tập xác thực GSC v2 | số mẫu={len(examples):,} | số lớp={len(set(e['label_id'] for e in examples))} | mỗi lớp={args.per_class}")
        print(f"Checkpoint: {checkpoint.name} | số tham số={info['parameters']:,} | thiết bị={args.device} | FP32")
        print("  Điều kiện             Độ chính xác   Chênh lệch độ chính xác  Độ tin cậy  Độ lệch đỉnh (khung hình)  Số dự đoán thay đổi  Giữ thứ tự")
        print("  " + "-" * 105)
        for result in results:
            delta = result["accuracy"] - results[0]["accuracy"]
            changes = "không có" if result["predicted_changes_vs_original"] is None else f"{result['predicted_changes_vs_original']:.2f}%"
            retained = "không có" if result["prototype_order_retention_percent"] is None else f"{result['prototype_order_retention_percent']:.2f}%"
            print(f"  {result['condition']:22s} {result['accuracy']:>8.2f}% {delta:>+10.2f} {result['mean_confidence']:>11.3f} {result['mean_peak_displacement_frames']:>16.2f} {changes:>19s} {retained:>15s}")
        payload = {
            "checkpoint": str(checkpoint), "dataset": "gsc_v2", "split": "validation",
            "samples": len(examples), "per_class": args.per_class, "shift_frames": args.shift_frames,
            "results": [{k: v for k, v in result.items() if k not in {"predictions", "orders", "descriptors"}} for result in results],
            "classes": sorted({example["label"] for example in examples}),
        }
        output = args.output if args.output.is_absolute() else Path(__file__).resolve().parent / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu kết quả tổng hợp tại {output.resolve()}")
        print("Diễn giải: phần mở rộng này đo độ bền vững trên nhiều mẫu, không thay thế kịch bản C định tính trên một mẫu.")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, RuntimeError, ValueError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
