"""Kịch bản A.1: đánh giá mô hình của Bảng 1 trên một tập dữ liệu.

Mỗi kích thước mô hình được đánh giá trên năm checkpoint, sau đó tổng hợp bằng trung bình và độ lệch chuẩn mẫu."""

from __future__ import annotations

import argparse
import gc
import statistics
from pathlib import Path

import torch

from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    PAPER_TABLE_1,
    TABLE1_CHECKPOINTS,
    WIDTHS,
    ScenarioError,
    choose_device,
    configure_terminal,
    evaluate_features,
    load_checked_model,
    load_feature_store,
    resolve_checkpoint,
    resolve_data_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--mswc-root", type=Path)
    parser.add_argument("--dataset", choices=("gsc_v1", "gsc_v2", "mswc_en", "mswc_es"),
                        default="gsc_v2",
                        help="một tập dữ liệu Bảng 1 cần đánh giá (mặc định: gsc_v2)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0 or args.workers < 0 or args.batch_size <= 0 or args.max_samples < 0:
            raise ScenarioError("threads/batch-size must be positive; workers/max-samples cannot be negative")
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        print("=" * 110)
        print("KỊCH BẢN A.1 — TÁI TẠO BẢNG 1 CHO MỘT TẬP DỮ LIỆU")
        print("=" * 110)
        print(f"Tập dữ liệu: {args.dataset} | tập kiểm tra chính thức | hạt giống dữ liệu={args.data_seed} | FP32 | thiết bị={args.device}")
        print("Số liệu bài báo do tác giả công bố; số liệu của nhóm được tính từ đúng năm checkpoint cho mỗi kích thước mô hình.")
        print("Mỗi checkpoint được đánh giá một lần cho từng kích thước mô hình, sau đó tổng hợp bằng trung bình và độ lệch chuẩn giữa 5 lần chạy (ddof=1).")
        print()
        task = args.dataset
        root = resolve_data_root(args.data_root, task, args.mswc_root)
        store = load_feature_store(task, root, args.device, args.batch_size, args.workers,
                                   args.data_seed, args.max_samples)
        for width in WIDTHS:
            checkpoints = TABLE1_CHECKPOINTS[task][width]
            if len(checkpoints) != 5:
                raise ScenarioError(
                    f"Table 1 requires chính xácly five checkpoints for {task}/{width}; "
                    f"configured {len(checkpoints)}"
                )
            values = []
            print(f"\n[{task} / {width}] Kết quả từng checkpoint")
            print("  Checkpoint                 Số tham số  Độ chính xác  Macro-F1   Macro-recall   ms/giây âm thanh")
            print("  " + "-" * 86)
            for filename in checkpoints:
                path = resolve_checkpoint(filename, args.weights_root, task)
                if not path.is_file():
                    if args.allow_missing:
                        print(f"  [bỏ qua] {path}")
                        continue
                    raise ScenarioError(
                        f"thiếu checkpoint: {path}; Table 1 requires all five runs"
                    )
                model, info = load_checked_model(path, task, store.labels, args.device)
                metrics = evaluate_features(model, store, args.device, args.batch_size)
                values.append(metrics)
                print(f"  {path.name:26s} {info['parameters']:>10,}  "
                      f"{metrics['accuracy']:>8.2f}%  {metrics['macro_f1']:>9.2f}%  "
                      f"{metrics['macro_recall']:>12.2f}%  {metrics['ms_per_audio']:>8.3f}")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            paper = PAPER_TABLE_1[task][width]
            if len(values) == 5:
                accuracy = statistics.mean(row["accuracy"] for row in values)
                accuracy_std = statistics.stdev(row["accuracy"] for row in values)
                f1 = statistics.mean(row["macro_f1"] for row in values)
                recall = statistics.mean(row["macro_recall"] for row in values)
                print("  " + "-" * 86)
                print(f"  {task:8s} {width:>4s} {len(values):>4d} lần chạy | "
                      f"tham số={paper['parameters']:,} | "
                      f"{paper['accuracy']:.2f} +/- {paper['std']:.2f}%  "
                      f"{accuracy:.2f} +/- {accuracy_std:.2f}%  {accuracy - paper['accuracy']:+7.2f}  "
                      f"{f1:>8.2f}%  {recall:>11.2f}%")
                print(f"  Kết luận: {width} độ chính xác trung bình={accuracy:.2f}% +/- {accuracy_std:.2f}% "
                      f"trên 5 checkpoint; chênh lệch so với bài báo={accuracy - paper['accuracy']:+.2f} điểm phần trăm.")
            else:
                # --allow-missing is intended only for smoke tests. Keep the
                # row visible, but never present a partial aggregate as a
                # five-run reproduction.
                print("  " + "-" * 86)
                print(f"  Kết luận: {width} chưa đủ dữ liệu ({len(values)}/5 checkpoint); không báo cáo số tổng hợp.")
        del store
        gc.collect()
        print("\nKịch bản A.1 không đánh giá biểu đồ hoặc các mô hình tham chiếu bên ngoài.")
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
