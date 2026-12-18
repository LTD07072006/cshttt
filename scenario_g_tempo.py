"""So sánh CircleMatch với cách kết hợp các mức tempo trên những đoạn âm thanh GSC v2 được ghép cặp."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend
from scenario_report import show_report
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    choose_device,
    configure_terminal,
    load_checked_model,
    metrics_from_confusion,
    resolve_checkpoint,
    resolve_data_root,
    stretch_waveforms,
)


DURATION_FACTORS = (0.8, 1.2)
VIEW_FACTORS = (0.8, 1.25)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_CLEAN_DROP_PP = 0.5


def center_fit(signal, length, pad_value=0.0):
    difference = signal.shape[-1] - length
    if difference >= 0:
        start = difference // 2
        return signal[..., start:start + length]
    left = (-difference) // 2
    return F.pad(signal, (left, -difference - left), value=pad_value)


def tempo_perturbations(waveforms):
    """Change duration using STFT phase propagation at a fixed sample rate."""
    samples = waveforms.shape[-1]
    n_fft, hop = 512, 128
    flat = waveforms.flatten(0, 1)
    window = torch.hann_window(n_fft, device=flat.device, dtype=flat.dtype)
    stft = torch.stft(flat, n_fft, hop, window=window, return_complex=True)
    phase = torch.linspace(
        0, torch.pi * hop, stft.shape[-2], device=flat.device, dtype=flat.dtype,
    ).unsqueeze(-1)
    for factor in DURATION_FACTORS:
        stretched = torchaudio.functional.phase_vocoder(stft, 1 / factor, phase)
        audio = torch.istft(stretched, n_fft, hop, window=window, length=round(samples * factor))
        yield f"tempo_{factor:g}x", center_fit(audio, samples).unsqueeze(1)


def alternate_probabilities(model, features, silence_db):
    """Average scores from two resizes of the same log-Mel time axis."""
    frames = features.shape[-1]
    total = None
    for factor in VIEW_FACTORS:
        resized = F.interpolate(
            features.flatten(1, 2), size=round(frames * factor),
            mode="linear", align_corners=False,
        ).unsqueeze(1)
        scores = model(center_fit(resized, frames, silence_db)).softmax(dim=1)
        total = scores if total is None else total + scores
    return total / len(VIEW_FACTORS)


def conditions(waveforms):
    yield "clean", waveforms
    yield from tempo_perturbations(waveforms)
    for factor in DURATION_FACTORS:
        yield f"resample_{factor:g}x", stretch_waveforms(waveforms, factor)


@torch.inference_mode()
def evaluate(model, frontend, loader, device, weights, include_resample=False):
    classes = len(loader.dataset.labels)
    silence_db = frontend(torch.zeros(1, 1, 16000, device=device)).amin().item()
    counts = {}
    paired = {}
    for waveforms, targets in loader:
        for name, audio in conditions(waveforms.to(device)):
            if name.startswith("resample_") and not include_resample:
                break
            features = frontend(audio)
            original = model(features).softmax(dim=1)
            baseline_correct = original.argmax(dim=1).cpu().eq(targets)
            alternative = (
                alternate_probabilities(model, features, silence_db) if any(weights) else None
            )
            for weight in weights:
                probability = original if weight == 0 else original.lerp(alternative, weight)
                predicted = probability.argmax(dim=1).cpu()
                correct = predicted.eq(targets)
                key = (name, weight)
                if key not in counts:
                    counts[key] = torch.zeros(classes, classes, dtype=torch.long)
                    paired[key] = [0, 0]
                counts[key] += torch.bincount(
                    targets * classes + predicted, minlength=classes ** 2,
                ).reshape(classes, classes)
                paired[key][0] += int((correct & ~baseline_correct).sum())
                paired[key][1] += int((~correct & baseline_correct).sum())

    result = {weight: {} for weight in weights}
    for (name, weight), confusion in counts.items():
        metrics = metrics_from_confusion(confusion)
        del metrics["loss"]  # Evaluation accumulates predictions, not cross-entropy.
        metrics["corrected"], metrics["regressed"] = paired[(name, weight)]
        result[weight][name] = metrics
    return result


def select_weight(validation):
    clean_floor = validation[0.0]["clean"]["accuracy"] - MAX_CLEAN_DROP_PP
    eligible = [w for w, rows in validation.items() if rows["clean"]["accuracy"] >= clean_floor]

    def rank(weight):
        rows = validation[weight]
        tempo_accuracy = sum(rows[f"tempo_{f:g}x"]["accuracy"] for f in DURATION_FACTORS)
        return tempo_accuracy / len(DURATION_FACTORS), -weight

    return max(eligible, key=rank)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D16_09.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--output", type=Path, default=Path("results/scenario_g_tempo.json"))
    args = parser.parse_args()
    if min(args.threads, args.batch_size) <= 0:
        parser.error("--threads and --batch-size must be positive")
    return args


def main():
    configure_terminal()
    args = parse_args()
    args.device = choose_device(args.device)
    torch.set_num_threads(args.threads)
    root = resolve_data_root(args.data_root, "gsc_v2")
    checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root)
    validation_loader, test_loader = (
        build_loader("gsc_v2", split, root=root, batch_size=args.batch_size, data_seed=args.data_seed)
        for split in ("validation", "testing")
    )
    model, info = load_checked_model(checkpoint, "gsc_v2", list(test_loader.dataset.labels), args.device)
    frontend = MelFrontend().to(args.device).eval()

    print(f"{checkpoint.name} | {info['parameters']:,} tham số | số mẫu xác thực: {len(validation_loader.dataset):,}")
    validation = evaluate(model, frontend, validation_loader, args.device, WEIGHTS)
    weight = select_weight(validation)
    print(f"Trọng số được chọn từ tập xác thực {weight:g}. Đang đánh giá {len(test_loader.dataset):,} mẫu kiểm tra.")
    test = evaluate(
        model, frontend, test_loader, args.device, tuple(dict.fromkeys((0.0, weight))),
        include_resample=True,
    )
    report = {
        "dataset": "gsc_v2",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "parameters": info["parameters"],
        "data_seed": args.data_seed,
        "splits": {
            "validation": validation_loader.dataset.provenance(),
            "testing": test_loader.dataset.provenance(),
        },
        "duration_factors": DURATION_FACTORS,
        "view_factors": VIEW_FACTORS,
        "max_validation_clean_drop_pp": MAX_CLEAN_DROP_PP,
        "selected_weight": weight,
        "model_passes_per_clip": 1 + len(VIEW_FACTORS) * bool(weight),
        "validation_by_weight": validation,
        "test_baseline": test[0.0],
        "test_selected": test[weight],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print()
    show_report("G", report)
    print(f"\nKết quả: {args.output.resolve()}")


if __name__ == "__main__":
    main()
