"""Kịch bản A.2: tái tạo Bảng 2 và các đường cong MSWC trong Hình 3."""

from __future__ import annotations

import argparse
import gc
import html
import statistics
from pathlib import Path

import torch

from scenario_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    FIGURE3_BASELINES,
    PAPER_TABLE_1,
    PAPER_TABLE_2,
    TABLE1_CHECKPOINTS,
    TABLE2_CHECKPOINTS,
    ScenarioError,
    choose_device,
    configure_terminal,
    evaluate_features,
    load_checked_model,
    load_feature_store,
    print_paper_only_baselines,
    resolve_checkpoint,
    resolve_data_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--mswc-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-seed", type=int, default=59185)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--run-ast-baseline", action="store_true",
                        help="huấn luyện/đánh giá bộ phân loại tuyến tính trên backbone AST AudioSet cố định với MSWC EN31")
    parser.add_argument("--run-distilhubert-baseline", action="store_true",
                        help="huấn luyện/đánh giá bộ phân loại tuyến tính trên backbone DistilHuBERT công khai cố định với MSWC EN31")
    parser.add_argument("--run-external-baselines", action="store_true",
                        help="chạy cả hai mô hình tham chiếu tải về (AST và DistilHuBERT)")
    parser.add_argument("--ast-epochs", type=int, default=5)
    parser.add_argument("--ast-batch-size", type=int, default=32)
    parser.add_argument("--ast-max-train-samples", type=int, default=0)
    parser.add_argument("--ast-max-test-samples", type=int, default=0)
    parser.add_argument("--distilhubert-epochs", type=int, default=5)
    parser.add_argument("--distilhubert-batch-size", type=int, default=32)
    parser.add_argument("--distilhubert-max-train-samples", type=int, default=0)
    parser.add_argument("--distilhubert-max-test-samples", type=int, default=0)
    parser.add_argument("--plot-output", type=Path,
                        default=Path("results") / "figure3_reproduction.svg",
                        help="tạo hình SVG tái hiện Hình 3 về độ chính xác và số tham số")
    parser.add_argument("--table2-only", action="store_true",
                        help="chỉ chạy đánh giá đầy đủ Bảng 2 trên GSC v2")
    return parser.parse_args()


def write_figure3_svg(path: Path, points: dict[str, list[dict]], external: list[dict]) -> None:
    """Write a dependency-free vector plot so the result is reviewable everywhere."""
    width, height = 1100, 700
    left, right, top, bottom = 105, 45, 70, 100
    x0, x1, y0, y1 = left, width - right, height - bottom, top
    xmin, xmax, ymin, ymax = 900.0, 100_000_000.0, 70.0, 100.0
    def sx(v):
        import math
        return x0 + (math.log10(max(v, xmin)) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) * (x1 - x0)
    def sy(v): return y0 - (v - ymin) / (ymax - ymin) * (y0 - y1)
    colors = {"mswc_en": "#1769aa", "mswc_es": "#d1495b", "AST": "#2a9d8f", "DistilHuBERT": "#8e5ea2"}
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222} .grid{stroke:#ddd;stroke-width:1} .axis{stroke:#333;stroke-width:2} .line{fill:none;stroke-width:3} .pt{stroke:#fff;stroke-width:1.5}</style>',
             f'<text x="{width/2}" y="32" text-anchor="middle" font-size="22" font-weight="bold">CircleMatch Figure 3 reproduction</text>',
             f'<text x="{width/2}" y="58" text-anchor="middle" font-size="13">MSWC accuracy vs. total trainable/backbone parameters</text>']
    for y in range(70, 101, 5):
        yy = sy(y); lines.append(f'<line class="grid" x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}"/>')
        lines.append(f'<text x="{x0-12}" y="{yy+5:.1f}" text-anchor="end" font-size="12">{y}%</text>')
    for x in (1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000):
        xx = sx(x); lines.append(f'<line class="grid" x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y0}"/>')
        label = f"{x//1_000_000}M" if x >= 1_000_000 else (f"{x//1_000}k" if x >= 1_000 else str(x))
        lines.append(f'<text x="{xx:.1f}" y="{y0+24}" text-anchor="middle" font-size="12">{label}</text>')
    lines += [f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/>', f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>',
              f'<text x="{(x0+x1)/2}" y="{height-35}" text-anchor="middle" font-size="15">Total parameters (log scale)</text>',
              f'<text x="22" y="{(y0+y1)/2}" transform="rotate(-90 22 {(y0+y1)/2})" text-anchor="middle" font-size="15">Độ chính xác</text>']
    for task, rows in points.items():
        rows = [r for r in rows if r.get("accuracy") is not None]
        if not rows: continue
        color = colors[task]
        coords = [(sx(r["parameters"]), sy(r["accuracy"])) for r in rows]
        lines.append('<polyline class="line" stroke="%s" points="%s"/>' % (color, ' '.join(f'{x:.1f},{y:.1f}' for x,y in coords)))
        for r, (xx, yy) in zip(rows, coords):
            lines.append(f'<circle class="pt" cx="{xx:.1f}" cy="{yy:.1f}" r="6" fill="{color}"/>')
            lines.append(f'<text x="{xx+8:.1f}" y="{yy-8:.1f}" font-size="11">{html.escape(r["label"])}</text>')
    for r in external:
        if r.get("accuracy") is None: continue
        color = colors.get(r["label"], "#555"); xx, yy = sx(r["parameters"]), sy(r["accuracy"])
        lines.append(f'<polygon class="pt" points="{xx:.1f},{yy-8:.1f} {xx+8:.1f},{yy:.1f} {xx:.1f},{yy+8:.1f} {xx-8:.1f},{yy:.1f}" fill="{color}"/>')
        lines.append(f'<text x="{xx+10:.1f}" y="{yy+4:.1f}" font-size="11">{html.escape(r["label"])}</text>')
    legend = [("MSWC EN", colors["mswc_en"]), ("MSWC ES", colors["mswc_es"]), ("AST", colors["AST"]), ("DistilHuBERT", colors["DistilHuBERT"])]
    for i, (label, color) in enumerate(legend):
        xx, yy = x0 + i * 215, height - 70
        lines.append(f'<line class="line" stroke="{color}" x1="{xx}" y1="{yy}" x2="{xx+25}" y2="{yy}"/><text x="{xx+32}" y="{yy+5}" font-size="12">{label}</text>')
    lines.append('</svg>')
    project_dir = Path(__file__).resolve().parent
    path = path if path.is_absolute() else project_dir / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"\nĐã lưu biểu đồ Hình 3 tại: {path.resolve()}")


def print_table2(args: argparse.Namespace, store, root: Path) -> None:
    print("\nBẢNG 2 — THỬ NGHIỆM THÀNH PHẦN D16 TRÊN GSC v2")
    print("  Cấu hình                 Seed  Tham số  Độ chính xác bài báo       Chênh lệch  Độ chính xác nhóm  Chênh lệch (đầy đủ)  Macro-F1  Macro-recall  Suy luận, ms/giây âm thanh")
    print("  " + "-" * 150)
    results = {}
    for group, filenames in TABLE2_CHECKPOINTS.items():
        rows = []
        for filename in filenames:
            path = resolve_checkpoint(filename, args.weights_root, "gsc_v2")
            if not path.is_file():
                if args.allow_missing:
                    continue
                raise ScenarioError(f"thiếu checkpoint: {path}")
            model, info = load_checked_model(path, "gsc_v2", store.labels, args.device)
            metrics = evaluate_features(model, store, args.device, args.batch_size)
            rows.append({**metrics, "parameters": info["parameters"]})
            del model
        result = {"rows": rows, "seeds": len(rows)}
        for metric in ("accuracy", "macro_f1", "macro_recall", "ms_per_audio"):
            result[f"mean_{metric}"] = statistics.mean(row[metric] for row in rows) if rows else None
        result["parameters"] = rows[0]["parameters"] if rows else PAPER_TABLE_2[group]["parameters"]
        results[group] = result
    full = results["Full Circle-D16"]
    for group, result in results.items():
        paper = PAPER_TABLE_2[group]
        accuracy = result["mean_accuracy"]
        delta = None if accuracy is None or full["mean_accuracy"] is None else accuracy - full["mean_accuracy"]
        f1 = result["mean_macro_f1"]
        recall = result["mean_macro_recall"]
        timing = result["mean_ms_per_audio"]
        paper_text = f"{paper['accuracy']:.2f} +/- {paper['std']:.2f}%"
        paper_delta = paper["accuracy"] - PAPER_TABLE_2["Full Circle-D16"]["accuracy"]
        print(f"  {group:29s} {result['seeds']:>5d}  {result['parameters']:>6,}  "
              f"{paper_text:>18s}  {paper_delta:>+8.2f}  "
              f"{('không có' if accuracy is None else f'{accuracy:.2f}%'):>14s}  "
              f"{('không có' if delta is None else f'{delta:+.2f}'):>12s}  "
              f"{('không có' if f1 is None else f'{f1:.2f}%'):>9s}  "
              f"{('không có' if recall is None else f'{recall:.2f}%'):>12s}  "
              f"{('không có' if timing is None else f'{timing:.3f}'):>18s}")
    print("  Lưu ý: các nhóm thử nghiệm công khai dùng hai hạt giống. Chênh lệch chỉ mang tính mô tả, chưa đủ bằng chứng thống kê mạnh.")
    print("  Trung bình pooling + linear dùng năm checkpoint độc lập vừa huấn luyện.")


def main() -> int:
    configure_terminal()
    args = parse_args()
    try:
        if args.threads <= 0 or args.workers < 0 or args.batch_size <= 0 or args.max_samples < 0:
            raise ScenarioError("threads/batch-size must be positive; workers/max-samples cannot be negative")
        args.device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        root = resolve_data_root(args.data_root, "gsc_v2", args.mswc_root)
        store = load_feature_store("gsc_v2", root, args.device, args.batch_size, args.workers,
                                   args.data_seed, args.max_samples)
        print("=" * 110)
        print("KỊCH BẢN A.2 — BẢNG 2 + HÌNH 3 (ĐỘ CHÍNH XÁC VÀ SỐ THAM SỐ MSWC)")
        print("=" * 110)
        print(f"Cấu hình: GSC v2 tập kiểm tra chính thức cho Bảng 2 | data_seed={args.data_seed} | FP32")
        print_table2(args, store, root)
        if args.table2_only:
            return 0
        del store
        gc.collect()
        print("\nHình 3 được đánh giá trên hai nhóm tác vụ CircleMatch MSWC bên dưới; Bảng 2 là thử nghiệm thành phần trên GSC v2.")
        figure_points = {"mswc_en": [], "mswc_es": []}
        for task in ("mswc_en", "mswc_es"):
            task_root = resolve_data_root(args.data_root, task, args.mswc_root)
            task_store = load_feature_store(task, task_root, args.device, args.batch_size, args.workers,
                                             args.data_seed, args.max_samples)
            print(f"\n  {task.upper()} — Các điểm CircleMatch trên Hình 3")
            print("  Mô hình  Số tham số  Độ chính xác bài báo       Độ chính xác nhóm       Chênh lệch")
            for width in ("D4", "D8", "D16", "D32"):
                values = []
                for filename in TABLE1_CHECKPOINTS[task][width]:
                    path = resolve_checkpoint(filename, args.weights_root, task)
                    if not path.is_file():
                        if args.allow_missing:
                            continue
                        raise ScenarioError(f"thiếu checkpoint: {path}")
                    model, info = load_checked_model(path, task, task_store.labels, args.device)
                    values.append({**evaluate_features(model, task_store, args.device, args.batch_size),
                                   "parameters": info["parameters"]})
                    del model
                paper = PAPER_TABLE_1[task][width]
                accuracy = statistics.mean(row["accuracy"] for row in values) if values else None
                delta_text = "không có" if accuracy is None else f"{accuracy - paper['accuracy']:+.2f}"
                parameters = values[0].get("parameters", paper["parameters"]) if values else paper["parameters"]
                figure_points[task].append({"label": width, "parameters": parameters, "accuracy": accuracy})
                print(f"  {width:>4s}  {parameters:>6,}  {paper['accuracy']:.2f} +/- {paper['std']:.2f}%  "
                      f"{('không có' if accuracy is None else f'{accuracy:.2f}%'):>20s}  "
                      f"{delta_text:>7s}")
            del task_store
            gc.collect()
        print_paper_only_baselines(FIGURE3_BASELINES, "Figure 3")
        # Save the CircleMatch plot before optional heavyweight external
        # backbones, so a long CPU run still leaves a usable graph.
        write_figure3_svg(args.plot_output, figure_points, [])
        run_ast = args.run_ast_baseline or args.run_external_baselines
        run_distilhubert = args.run_distilhubert_baseline or args.run_external_baselines
        external_points = []
        if run_ast:
            from external_baselines import run_ast_linear_probe

            print("\nMô hình tham chiếu bên ngoài: AST AudioSet bộ mã hóa đặc trưng cố định + MSWC EN31 đầu phân loại tuyến tính")
            print("Bỏ bộ phân loại AudioSet gốc và huấn luyện đầu phân loại trên tập MSWC của kho mã này.")
            result = run_ast_linear_probe(
                resolve_data_root(args.data_root, "mswc_en", args.mswc_root),
                device=args.device,
                threads=args.threads,
                batch_size=args.ast_batch_size,
                workers=args.workers,
                epochs=args.ast_epochs,
                seed=args.data_seed,
                max_train_samples=args.ast_max_train_samples,
                max_test_samples=args.ast_max_test_samples,
            )
            print(f"  trạng thái={result['status']} mẫu huấn luyện={result['train_samples']:,} "
                  f"mẫu kiểm tra={result['test_samples']:,} số epoch={result['epochs']} "
                  f"tham số_backbone={result['backbone_parameters']:,} "
                  f"tham số_head={result['head_parameters']:,} "
                  f"tổng_tham_số={result['total_parameters']:,} độ chính xác={result['accuracy']:.2f}%")
            external_points.append({"label": "AST", "parameters": result["total_parameters"], "accuracy": result["accuracy"]})
            write_figure3_svg(args.plot_output, figure_points, external_points)
        if run_distilhubert:
            from external_baselines import run_distilhubert_linear_probe

            print("\nMô hình tham chiếu bên ngoài: DistilHuBERT bộ mã hóa đặc trưng cố định + MSWC EN31 đầu phân loại tuyến tính")
            print("Giữ cố định backbone ntu-spml/distilhubert công khai và chỉ huấn luyện đầu phân loại MSWC mới.")
            result = run_distilhubert_linear_probe(
                resolve_data_root(args.data_root, "mswc_en", args.mswc_root),
                device=args.device,
                threads=args.threads,
                batch_size=args.distilhubert_batch_size,
                workers=args.workers,
                epochs=args.distilhubert_epochs,
                seed=args.data_seed,
                max_train_samples=args.distilhubert_max_train_samples,
                max_test_samples=args.distilhubert_max_test_samples,
            )
            print(f"  trạng thái={result['status']} mẫu huấn luyện={result['train_samples']:,} "
                  f"mẫu kiểm tra={result['test_samples']:,} số epoch={result['epochs']} "
                  f"tham số_backbone={result['backbone_parameters']:,} "
                  f"tham số_head={result['head_parameters']:,} "
                  f"tổng_tham_số={result['total_parameters']:,} độ chính xác={result['accuracy']:.2f}%")
            external_points.append({"label": "DistilHuBERT", "parameters": result["total_parameters"], "accuracy": result["accuracy"]})
            write_figure3_svg(args.plot_output, figure_points, external_points)
        write_figure3_svg(args.plot_output, figure_points, external_points)
        return 0
    except (ScenarioError, FileNotFoundError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"[LỖI] {type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
