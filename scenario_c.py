"""Kịch bản C: độ bền vững theo thời gian và phản hồi prototype trên một mẫu âm thanh.

Tái tạo phép biến đổi định tính trong bài báo trên một mẫu “yes” của tập validation GSC v2: âm thanh gốc, dịch -20 và +20 frame, cùng đoạn âm thanh rút còn 80% ở giữa. Kết quả gồm lớp dự đoán, vị trí và thứ tự đỉnh của năm prototype, cùng thay đổi của đặc trưng vòng."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
import torch.nn.functional as F

from circlematch.preprocessing import MelFrontend, WaveformPreprocessor, load_audio
from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    ScenarioError,
    choose_device,
    circular_descriptor,
    configure_terminal,
    load_checked_model,
    relative_l2,
    resolve_checkpoint,
    resolve_data_root,
)
from circlematch.datasets import build_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--checkpoint", default="D32_01.pt")
    parser.add_argument("--audio", type=Path, help="tệp WAV tùy chọn; nếu bỏ qua sẽ dùng mẫu “yes” đầu tiên trong tập validation")
    parser.add_argument("--label", help="nhãn đã biết của --audio, dùng để báo cáo độ chính xác")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-seed", type=int, default=59185)
    return parser.parse_args()


def find_default_audio(root: Path, data_seed: int) -> tuple[torch.Tensor, str, list[str]]:
    loader = build_loader("gsc_v2", "validation", batch_size=1, workers=0,
                          data_seed=data_seed, root=root)
    labels = list(loader.dataset.labels)
    target_id = labels.index("yes")
    for index, record in enumerate(loader.dataset.records):
        if record["label"] == target_id:
            waveform, target = loader.dataset.load_origin(index)
            return WaveformPreprocessor(training=False)(waveform), str(record["path"]), labels
    raise ScenarioError("no 'yes' utterance was found in the GSC v2 validation split")


def shift_features(features: torch.Tensor, shift_frames: int) -> torch.Tensor:
    """Shift a log-Mel sequence by frames and zero-fill its boundary."""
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


def compress_features(features: torch.Tensor, factor: float) -> torch.Tensor:
    """Resize the temporal feature axis and center-crop/pad to its frame count."""
    frames = int(features.shape[-1])
    resized = F.interpolate(
        features.reshape(-1, 1, frames),
        size=max(1, int(round(frames * factor))),
        mode="linear",
        align_corners=False,
    ).reshape(*features.shape[:-1], -1)
    if resized.shape[-1] >= frames:
        left = (resized.shape[-1] - frames) // 2
        return resized[..., left:left + frames]
    padding = frames - resized.shape[-1]
    left = padding // 2
    return F.pad(resized, (left, padding - left))


def summarize_condition(model, features: torch.Tensor, labels: list[str], device: str,
                        response_class: int | None = None):
    with torch.inference_mode():
        logits, details = model.forward_with_details(features.to(device))
    probabilities = logits.float().softmax(dim=-1)[0]
    predicted_id = int(probabilities.argmax().item())
    # Prototype responses are class-specific: report the five prototypes for
    # the predicted class, matching the paper's Figure 4 ``yes`` curves.
    response_class = predicted_id if response_class is None else int(response_class)
    weights = details["location_weights"][0, response_class]
    peak_positions = weights.argmax(dim=-1).cpu().tolist()
    ordering = sorted(range(len(peak_positions)), key=lambda index: peak_positions[index])
    descriptor = circular_descriptor(details, response_class).cpu()
    return {
        "predicted": labels[predicted_id],
        "predicted_id": predicted_id,
        "response_class": labels[response_class],
        "confidence": float(probabilities[predicted_id].item()),
        "peak_positions": peak_positions,
        "ordering": [index + 1 for index in ordering],
        "descriptor": descriptor,
        "frames": int(weights.shape[-1]),
    }


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0:
            raise ScenarioError("--threads must be positive")
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2")
        expected_label = args.label
        if args.audio is not None:
            if not args.audio.is_file():
                raise FileNotFoundError(args.audio)
            waveform = WaveformPreprocessor(training=False)(load_audio(args.audio))
            source = str(args.audio)
            loader = build_loader("gsc_v2", "validation", batch_size=1, workers=0,
                                  data_seed=args.data_seed, root=root)
            labels = list(loader.dataset.labels)
        else:
            waveform, source, labels = find_default_audio(root, args.data_seed)
            expected_label = "yes"
        if expected_label is not None and expected_label not in labels:
            raise ScenarioError(f"--label {expected_label!r} is not in the GSC v2 label set")
        response_class = labels.index(expected_label) if expected_label is not None else None
        waveform = waveform.unsqueeze(0).float().contiguous()
        checkpoint = resolve_checkpoint(args.checkpoint, args.weights_root, "gsc_v2")
        model, info = load_checked_model(checkpoint, "gsc_v2", labels, args.device)
        if not hasattr(model, "forward_with_details"):
            raise ScenarioError(
                "the selected checkpoint has no circular head/details; "
                "Scenario C requires a full CircleMatch checkpoint"
            )
        frontend = MelFrontend().to(args.device).eval()
        with torch.inference_mode():
            original_features = frontend(waveform.to(args.device)).cpu()
        conditions = [
            ("Gốc", original_features),
            ("dịch -20 khung hình", shift_features(original_features, -20)),
            ("dịch +20 khung hình", shift_features(original_features, 20)),
            ("Nén còn 80%", compress_features(original_features, 0.8)),
        ]
        print("=" * 112)
        print("KỊCH BẢN C — ĐỘ BỀN VỮNG THEO THỜI GIAN TRÊN MỘT MẪU ÂM THANH")
        print("=" * 112)
        print(f"Nguồn: {source} | checkpoint={checkpoint.name} | số tham số={info['parameters']:,} | thiết bị={args.device} | FP32")
        print("Mẫu lời nói được chọn để kiểm tra định tính đường đáp ứng, tương tự Hình 4 trong bài báo.")
        results = []
        for name, transformed in conditions:
            result = summarize_condition(model, transformed, labels, args.device, response_class)
            results.append(result)
            correct = "không có nhãn" if expected_label is None else ("Có" if result["predicted"] == expected_label else "Không")
            print(f"\n{name}")
            print(f"  dự đoán={result['predicted']} | độ tin cậy={result['confidence']:.4f} | lớp phản hồi={result['response_class']} | nhận diện đúng={correct} | số khung hình={result['frames']}")
            print(f"  vị trí đáp ứng cực đại (prototype 1..5): {result['peak_positions']}")
            print(f"  thứ tự prototype theo vị trí cực đại: {result['ordering']}")
        reference = results[0]["descriptor"]
        print("\nMức thay đổi đặc trưng vòng so với ban đầu")
        print("  Điều kiện                 Chuẩn L2 tương đối của đặc trưng vòng")
        print("  " + "-" * 62)
        for (name, _), result in zip(conditions, results):
            value = float(relative_l2(reference, result["descriptor"]).mean().item())
            predicted_same = result["predicted"] == results[0]["predicted"]
            order_same = result["ordering"] == results[0]["ordering"]
            predicted_text = "Có" if predicted_same else "Không"
            order_text = "Có" if order_same else "Không"
            print(f"  {name:24s} {value:>12.5f} | dự đoán giống={predicted_text} | thứ tự giống={order_text}")
        print("\nDiễn giải: vị trí đỉnh và thứ tự chỉ mô tả mẫu lời nói này, không đại diện cho kết luận thống kê trên toàn bộ dữ liệu.")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2
    finally:
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
