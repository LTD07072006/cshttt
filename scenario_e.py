"""Kịch bản E: đo chi phí chạy trên CPU theo từng phần của pipeline."""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import time
from pathlib import Path

import torch

from circlematch.preprocessing import MelFrontend, WaveformPreprocessor, load_audio
from scenario_common import (
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    choose_device,
    configure_terminal,
    resolve_checkpoint,
)
from circlematch.weights import load_model

try:
    import psutil
except ImportError:  # pragma: no cover - optional measurement dependency
    psutil = None


WIDTH_CHECKPOINTS = {
    "Circle-D4": "D4_01.pt",
    "Circle-D8": "D8_01.pt",
    "Circle-D16": "D16_09.pt",
    "Circle-D32": "D32_01.pt",
    "Trung bình-pool-D16": "checkpoints/gsc_v2/D16_mean_linear_01_best.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--audio", type=Path, help="tệp WAV tùy chọn; nếu bỏ qua sẽ dùng âm thanh số 0 tổng hợp dài một giây")
    return parser.parse_args()


def benchmark(function, repeats: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        with torch.inference_mode():
            function()
    values = []
    for _ in range(repeats):
        started = time.perf_counter()
        with torch.inference_mode():
            function()
        values.append((time.perf_counter() - started) * 1000.0)
    values.sort()
    p50 = statistics.median(values)
    p99_index = min(len(values) - 1, max(0, int(round(0.99 * len(values))) - 1))
    return float(p50), float(values[p99_index])


def process_ram_mb() -> float | None:
    if psutil is None:
        return None
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))


def source_waveform(audio: Path | None, device: str) -> tuple[torch.Tensor, str, object]:
    if audio is None:
        waveform = torch.zeros(1, 1, 16000, dtype=torch.float32, device=device)
        return waveform, "âm thanh số 0 tổng hợp (1 s)", lambda: waveform.clone()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    waveform = WaveformPreprocessor(training=False)(load_audio(audio))
    prepared = waveform.unsqueeze(0).float().to(device)
    return prepared, str(audio), lambda: WaveformPreprocessor(training=False)(load_audio(audio))


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0 or args.repeats <= 0 or args.warmup < 0:
            raise ScenarioError("threads/repeats must be positive and warmup cannot be negative")
        args.device = choose_device(args.device)
        if args.device != "cpu":
            raise ScenarioError("Scenario E measures deployment cost on CPU; use --device cpu")
        torch.set_num_threads(args.threads)
        waveform, source, io_function = source_waveform(args.audio, args.device)
        frontend = MelFrontend().to(args.device).eval()
        print("=" * 120)
        print("KỊCH BẢN E — CHI PHÍ CHẠY TRÊN CPU")
        print("=" * 120)
        print(f"Đầu vào: {source} | thiết bị=cpu | luồng={args.threads} | lượt đo={args.repeats} | khởi động={args.warmup} | FP32")
        print("Mỗi cột độ trễ ghi P50/P99 theo ms. I/O chỉ tính khâu chuẩn bị waveform, không tính thời gian nạp checkpoint.")
        print("\n  Mô hình  Tham số  Checkpoint (KB)  Tiền xử lý ms  Mã hóa ms  Đầu Circular ms  Tổng ms  Mẫu/giây  RAM đỉnh MB")
        print("  " + "-" * 116)
        for name, filename in WIDTH_CHECKPOINTS.items():
            checkpoint = resolve_checkpoint(filename, args.weights_root, "gsc_v2")
            if not checkpoint.is_file():
                print(f"  {name:11s} thiếu checkpoint {checkpoint}")
                continue
            model, info = load_model(checkpoint, args.device)
            model = model.float().eval()
            with torch.inference_mode():
                mel = frontend(waveform)
                encoded = model.encode(mel) if hasattr(model, "encode") else None
            io_p50, io_p99 = benchmark(io_function, args.repeats, args.warmup)
            f_p50, f_p99 = benchmark(lambda: frontend(waveform), args.repeats, args.warmup)
            if encoded is None:
                e_p50, e_p99 = benchmark(lambda: model(mel), args.repeats, args.warmup)
                h_p50, h_p99 = 0.0, 0.0
            else:
                e_p50, e_p99 = benchmark(lambda: model.encode(mel), args.repeats, args.warmup)
                h_p50, h_p99 = benchmark(lambda: model.circular_head(encoded), args.repeats, args.warmup)
            full_p50, full_p99 = benchmark(lambda: model(frontend(waveform)), args.repeats, args.warmup)
            throughput = 1000.0 / full_p50 if full_p50 > 0 else 0.0
            ram = process_ram_mb()
            ram_text = "không có" if ram is None else f"{ram:.1f}"
            ckpt_kb = checkpoint.stat().st_size / 1024.0
            head_text = "không có" if encoded is None else f"{h_p50:.2f}/{h_p99:.2f}"
            print(f"  {name:11s} {info['parameters']:>7,} {ckpt_kb:>14.1f} {f'{f_p50:.2f}/{f_p99:.2f}':>16s} {f'{e_p50:.2f}/{e_p99:.2f}':>16s} {head_text:>18s} {f'{full_p50:.2f}/{full_p99:.2f}':>16s} {throughput:>13.1f} {ram_text:>12s}")
            component_sum = f_p50 + e_p50 + h_p50 if encoded is not None else f_p50 + full_p50
            print(f"      Chuẩn bị I/O P50/P99={io_p50:.2f}/{io_p99:.2f} ms | tổng các thành phần={component_sum:.2f} ms")
            del model, mel, encoded
            gc.collect()
        print("\nThời gian thành phần gồm tiền xử lý, mã hóa và đầu Circular. Thời gian tổng bao gồm cả ba tầng.")
        print("RAM đỉnh là RSS của tiến trình nên gồm cả chi phí Python/PyTorch; nếu thiếu psutil, giá trị hiện là “không có”.")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
