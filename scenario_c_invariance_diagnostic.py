"""Tách riêng tính bất biến của thống kê vòng và độ bền vững của toàn bộ mô hình.

Với từng âm thanh validation, so sánh (1) dịch trực tiếp đường đáp ứng đã học, nơi tính bất biến vòng của bài báo cần được giữ, và (2) dịch chuỗi đặc trưng đầu vào rồi chạy lại encoder và head. Kịch bản không sửa Scenario C gốc hay checkpoint."""
from __future__ import annotations

import argparse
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
    resolve_checkpoint,
    resolve_data_root,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    p.add_argument("--checkpoint", default="D32_01.pt")
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--shift-frames", type=int, nargs="+", default=[-20, -10, 10, 20])
    p.add_argument(
        "--input-shift-mode",
        choices=("zero", "circular"),
        default="zero",
        help="Cách dịch đầu vào log-Mel cho nhánh toàn mô hình.",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--data-seed", type=int, default=59185)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def collect(loader, labels, per_class):
    selected = defaultdict(list)
    for index, record in enumerate(loader.dataset.records):
        target = int(record["label"])
        if target < 2 or len(selected[target]) >= per_class:
            continue
        waveform, _ = loader.dataset.load_origin(index)
        selected[target].append((WaveformPreprocessor(training=False)(waveform), target))
    items = [item for target in sorted(selected) for item in selected[target]]
    if not items:
        raise ScenarioError("no known validation examples found")
    return items


def shift_zero(features, amount):
    frames = features.shape[-1]
    out = torch.zeros_like(features)
    if amount > 0:
        out[..., amount:] = features[..., :frames - amount]
    elif amount < 0:
        amount = abs(amount)
        out[..., :frames - amount] = features[..., amount:]
    else:
        out.copy_(features)
    return out


def shift_input(features, amount, mode):
    if mode == "circular":
        return torch.roll(features, shifts=amount, dims=-1)
    return shift_zero(features, amount)


def descriptor_from_details(details):
    """Return only the circular quantities claimed invariant in the paper.

    Raw real/imaginary moments carry a common phase under a circular dịch,
    so comparing them directly would incorrectly label a valid dịch as a
    failure.  Magnitudes and adjacent-prototype cross moments remove that
    common phase and are the quantities used by the circular head.
    """
    return torch.cat(
        (
            details["concentration"].flatten(start_dim=1),
            details["relative_real"].flatten(start_dim=1),
            details["relative_imag"].flatten(start_dim=1),
        ),
        dim=1,
    )


def batch_relative_l2(value, reference):
    """Trung bình per-sample relative L2 error for tensors with a batch dimension."""
    value = value.flatten(start_dim=1)
    reference = reference.flatten(start_dim=1)
    numerator = (value - reference).norm(dim=1)
    denominator = reference.norm(dim=1).clamp_min(1e-8)
    return numerator / denominator


def circular_response_roll(details, shift):
    """Roll response curves and recompute the circular descriptor."""
    rolled = dict(details)
    rolled["location_weights"] = torch.roll(details["location_weights"], shifts=shift, dims=-1)
    # The circular moments are recomputed from rolled weights using the same
    # fixed basis as the model, rather than rolling already-computed moments.
    weights = rolled["location_weights"]
    frames = weights.shape[-1]
    phase = 2.0 * torch.pi * torch.arange(frames, device=weights.device, dtype=weights.dtype) / frames
    real_parts, imag_parts = [], []
    for harmonic in range(1, details["moment_real"].shape[-1] + 1):
        angle = harmonic * phase
        real_parts.append(torch.einsum("bkmt,t->bkm", weights, angle.cos()))
        imag_parts.append(torch.einsum("bkmt,t->bkm", weights, angle.sin()))
    rolled["moment_real"] = torch.stack(real_parts, dim=-1)
    rolled["moment_imag"] = torch.stack(imag_parts, dim=-1)
    real = rolled["moment_real"]
    imag = rolled["moment_imag"]
    rolled["concentration"] = torch.sqrt(real.square() + imag.square() + 1e-8)
    first_real, first_imag = real[..., 0], imag[..., 0]
    previous_real, next_real = first_real[:, :, :-1], first_real[:, :, 1:]
    previous_imag, next_imag = first_imag[:, :, :-1], first_imag[:, :, 1:]
    rolled["relative_real"] = next_real * previous_real + next_imag * previous_imag
    rolled["relative_imag"] = next_imag * previous_real - next_real * previous_imag
    return descriptor_from_details(rolled)


@torch.inference_mode()
def run():
    args = parse_args()
    if min(args.per_class, args.batch_size, args.threads) <= 0:
        raise ScenarioError("per-class, batch-size and threads must be positive")
    args.device = choose_device(args.device)
    torch.set_num_threads(args.threads)
    root = resolve_data_root(args.data_root, "gsc_v2")
    loader = build_loader("gsc_v2", "validation", batch_size=1, workers=0,
                          data_seed=args.data_seed, root=root)
    labels = list(loader.dataset.labels)
    items = collect(loader, labels, args.per_class)
    checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
    model, info = load_checked_model(checkpoint, "gsc_v2", labels, args.device)
    frontend = MelFrontend().to(args.device).eval()
    waveforms = torch.stack([item[0] for item in items])
    base_features = frontend(waveforms.to(args.device))
    base_state = model.encode(base_features)
    base_logits, base_details = model.circular_head.forward_with_details(base_state)
    base_descriptor = descriptor_from_details(base_details)
    base_predictions = base_logits.argmax(dim=-1)
    print("=" * 112)
    print("KỊCH BẢN C — CHẨN ĐOÁN BẤT BIẾN CỦA ĐẶC TRƯNG VÀ TOÀN BỘ MÔ HÌNH")
    print("=" * 112)
    print(f"số mẫu={len(items)} | số lớp={len(set(item[1] for item in items))} | checkpoint={checkpoint.name} | số tham số={info['parameters']:,}")
    clean_accuracy = 100.0 * (base_predictions.cpu() == torch.tensor([item[1] for item in items])).float().mean().item()
    print(f"Độ chính xác E2E trên dữ liệu gốc={clean_accuracy:.2f}% | cách dịch đầu vào={args.input_shift_mode}")
    print("  Dịch   Sai khác latent-L2  Sai khác trọng số-L2  Sai khác descriptor E2E-L2  Sai khác descriptor toán học-L2  Độ chính xác E2E  E2E Δ  Dự đoán đổi")
    print("  " + "-" * 111)
    for shift in args.shift_frames:
        rolled_state = torch.roll(base_state, shifts=shift, dims=-1)
        rolled_weights = torch.roll(base_details["location_weights"], shifts=shift, dims=-1)
        rolled_descriptor = circular_response_roll(base_details, shift)
        descriptor_delta = batch_relative_l2(rolled_descriptor, base_descriptor)
        # Đầu vào dịch is applied to the log-Mel sequence and sent through the
        # complete encoder and circular head.
        shifted_features = shift_input(base_features, shift, args.input_shift_mode)
        shifted_state = model.encode(shifted_features)
        shifted_logits, shifted_details = model.circular_head.forward_with_details(shifted_state)
        shifted_predictions = shifted_logits.argmax(dim=-1)
        targets = torch.tensor([item[1] for item in items], device=shifted_predictions.device)
        e2e_accuracy = 100.0 * (shifted_predictions == targets).float().mean().item()
        changes = 100.0 * (shifted_predictions != base_predictions).float().mean().item()
        latent_delta = batch_relative_l2(shifted_state, rolled_state)
        weight_delta = batch_relative_l2(shifted_details["location_weights"], rolled_weights)
        e2e_descriptor = descriptor_from_details(shifted_details)
        e2e_descriptor_delta = batch_relative_l2(e2e_descriptor, base_descriptor)
        print(f"  {shift:+4d}     {latent_delta.mean().item():>16.8f} {weight_delta.mean().item():>16.8f} {e2e_descriptor_delta.mean().item():>13.8f} {descriptor_delta.mean().item():>13.8f} {e2e_accuracy:>13.2f}% {e2e_accuracy-clean_accuracy:>+7.2f} {changes:>12.2f}%")
    print("\nDiễn giải: sai số latent/trọng số đo tính tương đương của encoder; sai số đặc trưng E2E đo cả encoder và head; sai số đặc trưng toán học chỉ đo công thức vòng.")


def main():
    configure_terminal()
    try:
        run()
        return 0
    except (ScenarioError, FileNotFoundError, OSError, RuntimeError, ValueError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
