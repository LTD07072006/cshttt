"""Kịch bản B: định lượng dịch thời gian, thay đổi tốc độ và thử nghiệm siêu tham số.

Kịch bản đánh giá toàn bộ tập kiểm tra GSC v2 với các mức dịch thời gian và thay đổi tốc độ ngẫu nhiên. Có thể chọn huấn luyện mới để thử số trạng thái vòng (M), số họa tần vòng (q) và nhóm dải tần. Kết quả được in ra terminal."""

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
    choose_device,
    configure_terminal,
    evaluate_waveforms,
    load_checked_model,
    load_feature_store,
    load_waveform_store,
    resolve_checkpoint,
    resolve_data_root,
    shift_waveforms,
    stretch_waveforms,
    train_variant,
)


def parse_int_list(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values:
        raise argparse.ArgumentTypeError("the list cannot be empty")
    return values


def parse_baseline(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("baseline must have the form NAME=CHECKPOINT")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("baseline name and checkpoint are required")
    return name.strip(), Path(path.strip())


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
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--transform-seed", type=int, default=59185)
    parser.add_argument(
        "--baseline", action="append", type=parse_baseline, default=[],
        metavar="NAME=CHECKPOINT",
        help="checkpoint mô hình tham chiếu tùy chọn; lặp lại để thêm các mô hình có thể chạy",
    )
    parser.add_argument("--skip-hyperparameters", action="store_true")
    parser.add_argument("--hyperparameter-epochs", type=int, default=1)
    parser.add_argument("--hyperparameter-seeds", type=parse_int_list,
                        default=[59185], metavar="SEED[,SEED...]")
    parser.add_argument("--max-train-samples", type=int, default=0)
    return parser.parse_args()


def evaluate_transforms(model, store, frontend, args):
    """Evaluate clean, deterministic random shifts, and centered time scales."""
    clean = evaluate_waveforms(
        model, store, args.device, args.batch_size, store.waveforms,
        frontend=frontend, return_predictions=True,
    )
    clean_predictions = clean["predictions"]
    clean_accuracy = clean["accuracy"]

    conditions = [("clean", store.waveforms)]
    for magnitude in (50, 100, 200):
        conditions.append((
            f"dịch ngẫu nhiên +/-{magnitude} ms",
            shift_waveforms(store.waveforms, magnitude, args.transform_seed + magnitude),
        ))
    for factor in (0.8, 0.9, 1.1, 1.2):
        conditions.append((f"time-stretch {factor:.1f}x", stretch_waveforms(store.waveforms, factor)))

    print("\nKiểm tra định lượng phép dịch và co giãn thời gian (checkpoint được chọn)")
    print("  Điều kiện                         Độ chính xác   Chênh lệch độ chính xác   Macro-F1  Macro-recall  Số dự đoán thay đổi  Độ tin cậy  ms/giây âm thanh")
    print("  " + "-" * 112)
    results = {}
    for name, waveforms in conditions:
        display_name = "Gốc" if name == "clean" else name.replace("time-stretch", "co giãn thời gian")
        metrics = evaluate_waveforms(
            model, store, args.device, args.batch_size, waveforms,
            frontend=frontend, return_predictions=True,
        )
        change_rate = 100.0 * (metrics["predictions"] != clean_predictions).float().mean().item()
        delta = metrics["accuracy"] - clean_accuracy
        print(
            f"  {display_name:34s} {metrics['accuracy']:>8.2f}% {delta:>+10.2f} "
            f"{metrics['macro_f1']:>10.2f}% {metrics['macro_recall']:>13.2f}% "
            f"{change_rate:>17.2f}% {metrics['mean_confidence']:>11.3f} "
            f"{metrics['ms_per_audio']:>9.3f}"
        )
        results[name] = (waveforms, metrics)
    return clean, results


def evaluate_optional_baselines(args, store, conditions):
    if not args.baseline:
        print("\nSo sánh với mô hình gốc: SparkNet và BC-ResNet chỉ là số liệu tham khảo trong bài báo, không kèm checkpoint trong kho mã này.")
        print("  Dùng --baseline NAME=CHECKPOINT để tính chênh lệch với checkpoint mô hình có thể chạy.")
        return
    print("\nSo sánh tùy chọn với mô hình gốc")
    print("  Mô hình                   Điều kiện                         CircleMatch   Mô hình gốc   Chênh lệch")
    print("  " + "-" * 112)
    circle_results = {condition: metrics for condition, (_, metrics) in conditions.items()}
    for name, checkpoint in args.baseline:
        path = resolve_checkpoint(checkpoint, args.weights_root, "gsc_v2")
        model, _ = load_checked_model(path, "gsc_v2", store.labels, args.device)
        frontend = MelFrontend().to(args.device).eval()
        clean = evaluate_waveforms(
            model, store, args.device, args.batch_size, store.waveforms,
            frontend=frontend, return_predictions=True,
        )
        for condition, (waveforms, _) in conditions.items():
            metrics = evaluate_waveforms(
                model, store, args.device, args.batch_size, waveforms,
                frontend=frontend, return_predictions=True,
            )
            circle_metrics = circle_results[condition]
            difference = circle_metrics["accuracy"] - metrics["accuracy"]
            print(f"  {name:25s} {condition:34s} {circle_metrics['accuracy']:>10.2f}% {metrics['accuracy']:>10.2f}% {difference:>19.2f}")
        del model, frontend
        gc.collect()


def run_hyperparameter_ablations(args, store, clean_accuracy, root):
    if args.hyperparameter_epochs <= 0 or args.max_train_samples < 0:
        raise ScenarioError("--hyperparameter-epochs must be positive and max-train-samples non-negative")
    if not args.hyperparameter_seeds:
        raise ScenarioError("--hyperparameter-seeds cannot be empty")
    feature_store = load_feature_store(
        "gsc_v2", root, args.device, args.batch_size, args.workers,
        args.data_seed, args.max_samples,
    )
    configurations = []
    for value in (3, 4, 6, 8):
        configurations.append((f"M={value}", {"prototypes": value, "harmonics": 2, "bands": 4}))
    for value in (1, 2, 3):
        configurations.append((f"q={value}", {"prototypes": 5, "harmonics": value, "bands": 4}))
    for value in (2, 4, 8):
        configurations.append((f"bands={value}", {"prototypes": 5, "harmonics": 2, "bands": value}))

    print("\nCác thử nghiệm siêu tham số mở rộng")
    print("  Cấu hình  Seed  Tham số  Độ chính xác       Chênh lệch với D16 công khai  Macro-F1  Macro-recall")
    print("  " + "-" * 96)
    print("  Các dòng này huấn luyện CircleMatch mới bằng frontend/hàm mất mát cũ của kho mã. Đây là thử nghiệm của nhóm, không phải số liệu Bảng 2 trong bài báo.")
    for name, config in configurations:
        result = train_variant(
            "gsc_v2", root, feature_store.labels, config,
            args.device, args.batch_size, args.workers, args.data_seed,
            args.hyperparameter_seeds, args.hyperparameter_epochs,
            max_train_samples=args.max_train_samples, test_store=feature_store,
        )
        accuracy = result["mean_accuracy"]
        delta = None if accuracy is None else accuracy - clean_accuracy
        accuracy_text = "không có" if accuracy is None else f"{accuracy:.2f}%"
        delta_text = "không có" if delta is None else f"{delta:+.2f}"
        f1_text = "không có" if result["mean_macro_f1"] is None else f"{result['mean_macro_f1']:.2f}%"
        recall_text = "không có" if result["mean_macro_recall"] is None else f"{result['mean_macro_recall']:.2f}%"
        print(
            f"  {name:14s} {result['seeds']:>5d} {result['parameters']:>7,} "
            f"{accuracy_text:>10s} {delta_text:>20s} {f1_text:>10s} {recall_text:>13s}"
        )
    del feature_store
    gc.collect()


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
        print("=" * 116)
        print("KỊCH BẢN B — ĐỊNH LƯỢNG DỊCH/TỈ LỆ THỜI GIAN VÀ THỬ NGHIỆM SIÊU THAM SỐ")
        print("=" * 116)
        print(f"Tập dữ liệu: GSC v2 tập kiểm tra chính thức | số mẫu={len(store):,} | checkpoint={checkpoint.name} | số tham số={info['parameters']:,} | hạt giống dữ liệu={args.data_seed} | FP32 | thiết bị={args.device}")
        clean, conditions = evaluate_transforms(model, store, frontend, args)
        evaluate_optional_baselines(args, store, conditions)
        if not args.skip_hyperparameters:
            run_hyperparameter_ablations(args, store, clean["accuracy"], root)
        else:
            print("\nCác thử nghiệm siêu tham số mở rộng đã bỏ qua (--skip-hyperparameters).")
        print("\nDiễn giải: ở mỗi mức dịch ngẫu nhiên, từng âm thanh được dịch một số nguyên cố định, phân bố đều trong [-N, N] ms. Chênh lệch so với mô hình gốc chỉ được tính khi có checkpoint tương thích.")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
