"""Evaluate the trained Mean pooling + linear baseline on GSC v2.

The repository's scenario scripts target the full CircleMatch circular head;
this evaluator handles the separate ``mean_pooling_linear`` checkpoint format.
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend
from train_missing import MeanPoolingLinearBaseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../DATA/speech_commands_v0.02"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/gsc_v2"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--latency-repeats", type=int, default=100)
    return parser.parse_args()


def collect_test(root: Path, batch_size: int, workers: int, max_samples: int):
    loader = build_loader("gsc_v2", "testing", batch_size=batch_size,
                          workers=workers, data_seed=59185, root=root)
    waveforms, targets = [], []
    remaining = max_samples if max_samples > 0 else None
    for audio, labels in loader:
        take = len(labels) if remaining is None else min(remaining, len(labels))
        waveforms.append(audio[:take].float().cpu())
        targets.append(labels[:take].long().cpu())
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    if not targets:
        raise RuntimeError("empty GSC v2 testing split")
    return torch.cat(waveforms), torch.cat(targets), list(loader.dataset.labels)


def transform_shift(waveforms: torch.Tensor, max_ms: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    max_samples = int(max_ms * 16)
    shifts = torch.randint(-max_samples, max_samples + 1, (len(waveforms),), generator=generator)
    output = torch.empty_like(waveforms)
    for index, amount in enumerate(shifts.tolist()):
        value = torch.roll(waveforms[index], amount, dims=-1)
        if amount > 0:
            value[..., :amount] = 0
        elif amount < 0:
            value[..., amount:] = 0
        output[index] = value
    return output


def transform_stretch(waveforms: torch.Tensor, factor: float) -> torch.Tensor:
    samples = waveforms.shape[-1]
    resized = F.interpolate(waveforms, size=max(1, round(samples * factor)),
                            mode="linear", align_corners=False)
    if resized.shape[-1] >= samples:
        left = (resized.shape[-1] - samples) // 2
        return resized[..., left:left + samples]
    padding = samples - resized.shape[-1]
    left = padding // 2
    return F.pad(resized, (left, padding - left))


def transform_noise(waveforms: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(waveforms.shape, generator=generator, dtype=waveforms.dtype)
    power = waveforms.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise_rms = noise.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    return waveforms + noise * (noise_power.sqrt() / noise_rms).to(waveforms.dtype)


@torch.inference_mode()
def evaluate(model, frontend, waveforms, targets, device, batch_size, return_predictions=False):
    confusion = torch.zeros(12, 12, dtype=torch.long)
    predictions, confidences = [], []
    started = time.perf_counter()
    for start in range(0, len(targets), batch_size):
        audio = waveforms[start:start + batch_size].to(device)
        labels = targets[start:start + batch_size].to(device)
        logits = model(frontend(audio)).float()
        pred = logits.argmax(1)
        indices = labels.cpu() * 12 + pred.cpu()
        confusion += torch.bincount(indices, minlength=144).reshape(12, 12)
        predictions.append(pred.cpu())
        confidences.append(logits.softmax(1).amax(1).cpu())
    matrix = confusion.double()
    tp = matrix.diag()
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    recall = tp / matrix.sum(1).clamp_min(1)
    result = {
        "accuracy": 100.0 * tp.sum().item() / len(targets),
        "macro_f1": 100.0 * f1.mean().item(),
        "macro_recall": 100.0 * recall.mean().item(),
        "mean_confidence": torch.cat(confidences).mean().item(),
        "ms_per_audio": 1000.0 * (time.perf_counter() - started) / len(targets),
    }
    if return_predictions:
        result["predictions"] = torch.cat(predictions)
    return result


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.workers < 0 or args.max_samples < 0:
        raise ValueError("invalid batch size/workers/max samples")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    root = args.data_root.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    waveforms, targets, labels = collect_test(root, args.batch_size, args.workers, args.max_samples)
    frontend = MelFrontend().to(device).eval()
    checkpoints = sorted(checkpoint_dir.glob("D16_mean_linear_*_best.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no mean-pooling checkpoints in {checkpoint_dir}")
    print(f"GSC v2 testing samples: {len(targets):,} | device: {device} | labels: {labels}")
    print("\nCLEAN TEST")
    print("  checkpoint                         epoch  seed  params   accuracy   macro-F1  recall")
    clean_rows = []
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = MeanPoolingLinearBaseline(**{
            "num_classes": payload["model_args"]["num_classes"],
            "width": payload["model_args"]["width"],
            "depth": payload["model_args"]["depth"],
        }).to(device).eval()
        model.load_state_dict(payload["model"], strict=True)
        metrics = evaluate(model, frontend, waveforms, targets, device, args.batch_size, True)
        clean_rows.append(metrics)
        print(f"  {checkpoint.name:34s} {payload.get('epoch', 0):5d} {payload.get('seed', 0):5d} "
              f"{sum(p.numel() for p in model.parameters()):7,d} {metrics['accuracy']:9.2f}% "
              f"{metrics['macro_f1']:9.2f}% {metrics['macro_recall']:7.2f}%")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        del model
    print(f"  mean ± std accuracy: {statistics.mean(r['accuracy'] for r in clean_rows):.2f} ± "
          f"{statistics.stdev(r['accuracy'] for r in clean_rows) if len(clean_rows) > 1 else 0.0:.2f}%")

    # Robustness and latency use the first (best) checkpoint as a representative run.
    payload = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    model = MeanPoolingLinearBaseline(num_classes=12, width=16, depth=2).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    clean = evaluate(model, frontend, waveforms, targets, device, args.batch_size, True)
    print(f"\nROBUSTNESS ({checkpoints[0].name})")
    print("  condition                         accuracy  delta    macro-F1  prediction changes")
    conditions = [("clean", waveforms)]
    conditions += [(f"shift +/-{ms} ms", transform_shift(waveforms, ms, 59185 + ms)) for ms in (50, 100, 200)]
    conditions += [(f"time-stretch {factor:.1f}x", transform_stretch(waveforms, factor)) for factor in (0.8, 0.9, 1.1, 1.2)]
    conditions += [(f"white noise {snr:g} dB", transform_noise(waveforms, snr, 59185 + int(snr))) for snr in (20.0, 10.0, 0.0)]
    for name, values in conditions:
        metrics = evaluate(model, frontend, values, targets, device, args.batch_size, True)
        changes = 100.0 * (metrics["predictions"] != clean["predictions"]).float().mean().item()
        print(f"  {name:32s} {metrics['accuracy']:8.2f}% {metrics['accuracy'] - clean['accuracy']:+7.2f} "
              f"{metrics['macro_f1']:9.2f}% {changes:18.2f}%")

    # Small-batch latency benchmark after warm-up; include frontend + baseline.
    batch = waveforms[: min(64, len(waveforms))].to(device)
    for _ in range(10):
        _ = model(frontend(batch))
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(max(10, args.latency_repeats)):
        started = time.perf_counter()
        _ = model(frontend(batch))
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000.0 / len(batch))
    times.sort()
    print(f"\nLATENCY ({checkpoints[0].name}, batch={len(batch)})")
    print(f"  median: {statistics.median(times):.3f} ms/audio | p99: {times[min(len(times)-1, int(.99*len(times))):][0]:.3f} ms/audio")


if __name__ == "__main__":
    main()
