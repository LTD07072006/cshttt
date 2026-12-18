"""Kịch bản D: độ bền vững với nhiễu trắng trên tập kiểm tra GSC v2."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from circlematch.preprocessing import MelFrontend
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    add_white_noise,
    choose_device,
    configure_terminal,
    evaluate_waveforms,
    load_checked_model,
    load_waveform_store,
    resolve_checkpoint,
    resolve_data_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D16_09.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--noise-seed", type=int, default=59185)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[20.0, 10.0, 0.0])
    return parser.parse_args()


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0 or args.workers < 0 or args.batch_size <= 0 or args.max_samples < 0:
            raise ScenarioError("threads/batch-size must be positive; workers/max-samples cannot be negative")
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2")
        store = load_waveform_store(
            "gsc_v2", root, args.batch_size, args.workers,
            args.data_seed, args.max_samples,
        )
        checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
        model, info = load_checked_model(checkpoint, "gsc_v2", store.labels, args.device)
        frontend = MelFrontend().to(args.device).eval()
        clean = evaluate_waveforms(
            model, store, args.device, args.batch_size, store.waveforms,
            frontend=frontend,
        )
        rows = [("Sạch", clean)]
        for index, snr in enumerate(args.snr_levels):
            noisy = add_white_noise(store.waveforms, snr, args.noise_seed + index)
            metrics = evaluate_waveforms(
                model, store, args.device, args.batch_size, noisy,
                frontend=frontend,
            )
            rows.append((f"Nhiễu trắng {snr:g} dB", metrics))
            del noisy

        print(f"Kịch bản D | GSC v2, kiểm tra | {checkpoint.name} | {len(store):,} mẫu | {info['parameters']:,} tham số")
        print(
            f"{'Điều kiện':<21} {'Độ chính xác':>10} {'Chênh lệch so với sạch (điểm %)':>20} "
            f"{'Tỷ lệ báo nhầm':>16} {'Độ tin cậy trung bình':>15}"
        )
        for condition, metrics in rows:
            accuracy = metrics["accuracy"]
            far = metrics["false_alarm_rate"]
            far_text = "không có" if far is None else f"{far:.2f}%"
            confidence = metrics["mean_confidence"]
            print(
                f"{condition:<21} {accuracy:>9.2f}% {accuracy - clean['accuracy']:>+20.2f} "
                f"{far_text:>16} {confidence:>15.3f}"
            )
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2
    finally:
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
