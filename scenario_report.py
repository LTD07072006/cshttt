"""Hiển thị kết quả các kịch bản cải tiến, bao gồm những tệp JSON đã có."""

import argparse
import json
import sys
from pathlib import Path, PureWindowsPath


SCENARIOS = {
    "G": ("tempo", "Đổi tempo và kết hợp các góc nhìn"),
    "H": ("ordered_path", "Tối ưu quy hoạch động cho đường đi có thứ tự"),
    "I": ("confidence_cascade", "Cascade theo độ chắc chắn"),
    "J": ("budgeted_cascade", "Cascade giới hạn lượt chạy"),
    "K": ("classwise_cascade", "Cascade với ngưỡng riêng theo classes"),
    "L": ("weighted_cascade", "Cascade trộn xác suất theo trọng số"),
    "M": ("soft_gap_path", "Phạt mềm khoảng cách prototype"),
    "N": ("path_temperature", "Điều chỉnh nhiệt độ đường đi có thứ tự"),
    "O": ("distill_d32", "Chưng cất ba checkpoint vào một D32"),
    "P": ("frame_reliability", "Ưu tiên frame có tiếng nói trong Circle Matching"),
    "Q": ("margin_reliability", "Margin loss trên Circle Matching có trọng số frame"),
}
METRICS = (
    ("accuracy", "Độ chính xác"),
    ("macro_f1", "Macro-F1"),
    ("macro_recall", "Macro-recall"),
    ("false_alarm_rate", "Tỷ lệ báo nhầm"),
)
BEFORE_AFTER = ("Chỉ số", "Trước", "Sau", "Chênh lệch")
# Sun & Gao, CircleMatch (arXiv:2609.20070v1), Bảng 1, dòng GSC v2.
# Mỗi dòng gồm accuracy trung bình (%), độ lệch chuẩn (điểm %) và số parameters.
PAPER_GSC_V2 = {
    "D4": (86.94, 1.28, 982),
    "D8": (92.11, 0.61, 1702),
    "D16": (94.99, 0.28, 3238),
    "D32": (96.23, 0.08, 6694),
}


def table(headers, rows):
    cells = [headers, *rows]
    widths = [max(map(len, column)) for column in zip(*cells)]

    def format_row(row):
        return " | ".join(cell.ljust(width) for cell, width in zip(row, widths))

    return "\n".join([
        format_row(headers),
        "-+-".join("-" * width for width in widths),
        *(format_row(row) for row in rows),
    ])


def comparison(label, before, after, unit="%", delta_unit="điểm %", digits=3, relative=False):
    suffix = f" {unit}" if unit and unit != "%" else unit
    delta = after - before
    change = f"{delta:+,.{digits}f} {delta_unit}".strip() if delta else "0 (giữ nguyên)"
    if relative and before and delta:
        change += f" ({100 * delta / before:+.1f}%)"
    return (label, f"{before:,.{digits}f}{suffix}", f"{after:,.{digits}f}{suffix}", change)


def classification_rows(before, after):
    return [comparison(label, before[key], after[key]) for key, label in METRICS]


def paper_rows(code, report):
    """Compare only the clean test result with the matching single model in the paper."""
    if report["dataset"] != "gsc_v2":
        return []

    def row(checkpoint, before, after, base_params, variant_params, estimated=False):
        name = PureWindowsPath(checkpoint).stem
        reference = next((item for item in PAPER_GSC_V2.values() if item[2] == base_params), None)
        paper, versus_paper, params = "—", "—", "—"
        if reference is not None:
            mean, sd, paper_params = reference
            paper = f"{mean:.2f} ± {sd:.2f}%"
            versus_paper = f"{after - mean:+.3f}"
            params = f"{paper_params:,}"
        after_params = f"{variant_params:,}" if variant_params is not None else "—"
        if estimated:
            after_params += "*"
        return (f"{code} / {name}", paper, f"{before:.3f}%", f"{after:.3f}%",
                versus_paper, f"{after - before:+.3f}", f"{params} → {after_params}")

    if code == "G":
        return [row(report["checkpoint"], report["test_baseline"]["clean"]["accuracy"],
                    report["test_selected"]["clean"]["accuracy"], report["parameters"], report["parameters"])]
    if code == "H":
        return [row(run["checkpoint"], run["classification"]["original"]["accuracy"],
                    run["classification"]["optimized"]["accuracy"], run["parameters"], run["parameters"])
                for run in report["results"]]

    result = report["test"]
    if code in "PQ":
        clean = result["clean"]
        variant = "weighted" if code == "P" else "margin"
        return [row(report["checkpoint"], clean["baseline"]["accuracy"], clean[variant]["accuracy"],
                    report["parameters"], report["parameters"])]
    if code == "O":
        return [row(report["teacher_checkpoints"][0], result["original"]["accuracy"],
                    result["distilled"]["accuracy"], report["parameters"]["original"],
                    report["parameters"]["distilled"])]
    if code in "IJKL":
        checkpoints = report.get("checkpoints")
        estimated = False
        if checkpoints:
            checkpoint = checkpoints[0]["path"]
            counts = [item["parameters"] for item in checkpoints]
        else:
            # The original J–L reports identify the standard D32 weights by name.
            paths = report["checkpoint_paths"]
            checkpoint = paths[0]
            estimated = all(PureWindowsPath(path).name in {"D32_01.pt", "D32_02.pt", "D32_03.pt"}
                            for path in paths)
            counts = [PAPER_GSC_V2["D32"][2]] * len(paths) if estimated else []
        return [row(checkpoint, result["baseline"]["accuracy"], result["cascade"]["accuracy"],
                    counts[0] if counts else None, sum(counts) if counts else None, estimated)]
    return [row(report["checkpoint"], result["baseline"]["accuracy"],
                result["selected_variant"]["accuracy"], report["parameters"], report["parameters"])]


def paper_sections(rows):
    if not rows:
        return []
    sections = [
        "Đối chiếu Bảng 1 của CircleMatch — GSC v2, tập kiểm tra sạch",
        table(("Kịch bản / checkpoint", "Độ chính xác trong PDF", "Chạy lại bản gốc", "Sau cải tiến",
               "Δ PDF", "Δ chạy lại", "Tham số PDF → sau"), rows),
        "PDF báo cáo trung bình ± độ lệch chuẩn của 5 lần chạy. Δ PDF so với trung bình bài báo. "
        "Δ chạy lại so với bản gốc trên cùng phép thử của nhóm. Hai cột Δ tính bằng điểm phần trăm.",
    ]
    if any(row[-1].endswith("*") for row in rows):
        sections.append("* Tổng parameters ước tính từ các checkpoint D32 trong log cũ, theo số parameters mỗi D32 ở Bảng 1.")
    return sections


def tempo_sections(report):
    original, selected = report["test_baseline"], report["test_selected"]
    factors = report["duration_factors"]
    transform_rows = [
        comparison(f"Độ chính xác ở {factor:g}x", original[f"resample_{factor:g}x"]["accuracy"],
                   original[f"tempo_{factor:g}x"]["accuracy"])
        for factor in factors
    ]
    rows = []
    conditions = [("clean", "Sạch")]
    conditions.extend((f"tempo_{factor:g}x", f"Phase vocoder {factor:g}x") for factor in factors)
    conditions.extend((f"resample_{factor:g}x", f"Nội suy {factor:g}x") for factor in factors)
    for key, condition in conditions:
        for metric, label in METRICS[:2]:
            rows.append(comparison(f"{condition} / {label}", original[key][metric], selected[key][metric]))
    tempo_keys = [f"tempo_{factor:g}x" for factor in factors]
    rows.append(comparison("Độ chính xác TB ở các mức tempo",
                           sum(original[key]["accuracy"] for key in tempo_keys) / len(tempo_keys),
                           sum(selected[key]["accuracy"] for key in tempo_keys) / len(tempo_keys)))
    rows.append(comparison("Số lượt mô hình/mẫu", 1, report["model_passes_per_clip"], "", "", 0))
    return [
        f"{original['clean']['samples']:,} mẫu kiểm tra | {report['parameters']:,} tham số",
        "Bảng 1 đo tập sạch. Các kết quả đổi tempo bên dưới dùng mốc nội suy hoặc mốc một lượt chạy trên cùng đầu vào.",
        "Phép thử 1: cùng checkpoint, thay cách tạo audio đổi tốc độ",
        table(("Chỉ số", "Nội suy waveform", "Phase vocoder", "Chênh lệch"), transform_rows),
        f"Phép thử 2: cùng đầu vào, thêm các góc nhìn (trọng số validation = {report['selected_weight']:g})",
        table(BEFORE_AFTER, rows),
    ]


def latency_sections(report):
    sections = [
        f"CPU {report['threads']} luồng | {report['benchmark_repeats_per_variant']} lượt đo mỗi cấu hình",
        "P50 và P95 dùng mốc đo bản gốc của nhóm trên cùng CPU. Bảng 1 của PDF báo cáo độ chính xác và số tham số.",
    ]
    for run in report["results"]:
        classification = run["classification"]
        original, optimized = classification["original"], classification["optimized"]
        rows = classification_rows(original, optimized)
        frames = run["frames_per_state"]
        rows.append(comparison("Khung hình/trạng thái", frames["original"], frames["optimized"], "", "khung hình", 0))
        for batch, stages in run["latency_by_batch"].items():
            for stage, label in (("ordered_path", "Đường đi có thứ tự"), ("log_mel_to_logits", "Log-Mel → logits")):
                timing = stages[stage]
                for metric, percentile in (("p50_ms", "P50"), ("p95_ms", "P95")):
                    rows.append(comparison(f"Lô {batch} / {label} / {percentile}",
                                           timing["original"][metric], timing["optimized"][metric],
                                           "ms", "ms", relative=True))
        name = PureWindowsPath(run["checkpoint"]).name
        sections.extend([
            f"{name} | {run['parameters']:,} tham số | số dự đoán thay đổi {classification['changed_predictions']:,}/{original['samples']:,}"
            f" | sai khác logit lớn nhất {classification['max_logit_error']:.3g}",
            table(BEFORE_AFTER, rows),
        ])
    return sections


def cascade_sections(code, report):
    result = report["test"]
    original, cascade = result["baseline"], result["cascade"]
    # I stores routing statistics at the test level. J–L store them in cascade.
    routing = result if "average_model_calls" in result else cascade
    rows = classification_rows(original, cascade)
    rows.extend([
        comparison("Số lượt mô hình/mẫu", 1, routing["average_model_calls"], "", "lượt"),
        comparison("Mẫu gọi checkpoint phụ", 0, routing["routed_percent"]),
    ])
    checkpoints = report.get("checkpoints", report.get("checkpoint_paths", []))
    if checkpoints:
        rows.append(comparison("Checkpoint nạp vào bộ nhớ", 1, len(checkpoints), "", "", 0))
    if "checkpoints" in report:
        counts = [checkpoint["parameters"] for checkpoint in report["checkpoints"]]
        rows.append(comparison("Tham số các checkpoint đã nạp", counts[0], sum(counts), "", "", 0))
    fixed, broken = result["corrected"], result["regressed"]
    sections = [
        f"{original['samples']:,} mẫu kiểm tra | sửa đúng {fixed:,} | từ đúng thành sai {broken:,} | tăng ròng {fixed - broken:+,} mẫu",
        "Mốc PDF dùng một mô hình. Số tham số của cascade là tổng tham số trong các checkpoint được nạp.",
        table(BEFORE_AFTER, rows),
    ]
    validation = report["validation"]
    if code == "K":
        labels = validation["provenance"]["labels"]
        sections.append("Ngưỡng được chọn trên tập xác thực theo lớp mà checkpoint chính dự đoán")
        sections.append(table(("Lớp", "Ngưỡng", "Checkpoint phụ", "Tỷ lệ định tuyến"), [
            (labels[row["predicted_class"]], f"{row['threshold']:.6f}",
             ", ".join(PureWindowsPath(report["checkpoint_paths"][index]).stem
                       for index in row["auxiliary_indices"]) if row["routed"] else "—",
             f"{row['validation_routed_percent']:.2f}%")
            for row in validation["policy_by_class"]
        ]))
    else:
        selected = validation["selected"]
        details = [f"Ngưỡng được chọn trên tập xác thực = {selected['threshold']:.6f}"]
        if "max_average_model_calls" in report:
            details.append(f"giới hạn trên tập xác thực = {report['max_average_model_calls']:g} lượt/mẫu")
        if "auxiliary_weight" in selected:
            details.append(f"trọng số nhóm checkpoint phụ = {selected['auxiliary_weight']:g}")
        if "auxiliary_indices" in selected:
            auxiliaries = [PureWindowsPath(report["checkpoint_paths"][index]).stem
                           for index in selected["auxiliary_indices"]]
            details.append(f"checkpoint phụ = {', '.join(auxiliaries) or '—'}")
        sections.append(" | ".join(details))
    return sections


def path_sections(code, report):
    result = report["test"]
    validation = report["validation"]
    original, selected = result["baseline"], result["selected_variant"]
    samples = original["samples"]
    correct_before = round(original["accuracy"] * samples / 100)
    correct_after = round(selected["accuracy"] * samples / 100)
    rows = classification_rows(original, selected)
    rows.append(comparison("Số mẫu dự đoán đúng", correct_before, correct_after, "", "mẫu", 0))
    if code == "M":
        headers = ("Khoảng cách (frame)", "Mức phạt", "Độ chính xác trên validation", "So với gốc", "Cấu hình")
        keys, metric = ("preferred_gap", "penalty"), "accuracy"
    else:
        headers = ("Nhiệt độ", "Độ chính xác trên validation", "So với gốc", "Cấu hình")
        keys, metric = ("path_temperature",), "validation_accuracy"
    candidates = []
    for row in validation["candidates"]:
        delta = row[metric] - validation["baseline_accuracy"]
        status = []
        if row["kind"].startswith("original"):
            status.append("Gốc")
        if row == validation["selected"]:
            status.append("Được chọn")
        candidates.append((*(f"{row[key]:g}" for key in keys), f"{row[metric]:.3f}%",
                           f"{delta:+.3f} điểm %", ", ".join(status)))
    return [f"{samples:,} mẫu kiểm tra | {report['parameters']:,} tham số | {PureWindowsPath(report['checkpoint']).name}",
            table(BEFORE_AFTER, rows), "Các cấu hình đã thử trên validation", table(headers, candidates)]


def distillation_sections(report):
    mean, _, _ = PAPER_GSC_V2["D32"]
    results = report["test"]
    base = results["original"]["accuracy"]
    rows = []
    for key, label in (("original", "D32_01 gốc"), ("control", "Tinh chỉnh bằng nhãn thật"),
                       ("distilled", "D32 chưng cất"), ("ensemble", "Giáo viên 3 checkpoint")):
        accuracy = results[key]["accuracy"]
        rows.append((label, f"{accuracy:.3f}%", f"{accuracy - mean:+.3f}",
                     f"{accuracy - base:+.3f}", f"{report['parameters'][key]:,}"))
    sections = [
        f"{results['original']['samples']:,} mẫu kiểm tra sạch | chênh lệch tính bằng điểm phần trăm",
        table(("Mô hình", "Độ chính xác", "Δ PDF", "Δ D32_01", "Tham số"), rows),
    ]
    for key, label in (("distilled_vs_original", "D32 chưng cất so với D32_01"),
                       ("distilled_vs_control", "D32 chưng cất so với tinh chỉnh thường")):
        result = report["paired"][key]
        sections.append(f"{label}: sửa đúng {result['fixed']}, sai thêm {result['broken']}, "
                        f"ròng {result['net']:+} mẫu, p = {result['mcnemar_exact_p']:.4g}")
    return sections


def reliability_sections(report):
    names = {"clean": "Sạch", "white_20db": "Nhiễu trắng 20 dB",
             "white_10db": "Nhiễu trắng 10 dB", "white_0db": "Nhiễu trắng 0 dB"}
    cues = {"spectral_excess": "năng lượng vượt nền theo từng dải Mel",
            "low_band_energy": "năng lượng dải Mel thấp vượt nền"}
    validation = report["validation"]
    selected = validation["selected"]
    path = "có" if selected["weight_ordered_path"] else "không"
    accuracy_rows, alarm_rows = [], []
    for condition, pair in report["test"].items():
        baseline, weighted = pair["baseline"], pair["weighted"]
        fixed, broken = weighted["fixed"], weighted["broken"]
        accuracy_rows.append((*comparison(names[condition], baseline["accuracy"], weighted["accuracy"]),
                              f"{fixed} / {broken} / {fixed - broken:+}"))
        alarm_rows.append(comparison(names[condition], baseline["false_alarm_rate"], weighted["false_alarm_rate"]))
    settings = f"Chọn trên validation — {cues[selected['cue']]} | hệ số {selected['strength']:g} | trọng số đường đi có thứ tự: {path}"
    if not validation["constraints_met"]:
        settings += " | cấu hình này chưa đạt ràng buộc độ chính xác trên dữ liệu sạch hoặc tỷ lệ báo nhầm trên validation"
    return [
        settings,
        f"{report['test_data']['samples']:,} mẫu kiểm tra mỗi điều kiện | một checkpoint, {report['parameters']:,} tham số",
        "Độ chính xác trên cùng các dạng sóng test",
        table(("Điều kiện", "Gốc", "Có trọng số", "Chênh lệch", "Đúng thêm / Sai thêm / Ròng"), accuracy_rows),
        "Tỷ lệ báo nhầm từ âm thanh không xác định/im lặng thành từ khóa",
        table(("Điều kiện", "Gốc", "Có trọng số", "Chênh lệch"), alarm_rows),
        "Mốc cho các hàng có nhiễu là bản gốc chạy cùng waveform. Bảng 1 của PDF dùng tập sạch.",
    ]


def margin_sections(report):
    names = {"clean": "Sạch", "white_20db": "Nhiễu trắng 20 dB",
             "white_10db": "Nhiễu trắng 10 dB", "white_0db": "Nhiễu trắng 0 dB"}
    keys = ("baseline", "weighted", "control", "margin")
    tables = []
    for key, title in (("accuracy", "Độ chính xác"), ("false_alarm_rate", "Tỷ lệ báo nhầm")):
        rows = []
        for condition, results in report["test"].items():
            original, p, control, margin = (results[variant][key] for variant in keys)
            rows.append((names[condition], f"{original:.3f}%", f"{p:.3f}%", f"{control:.3f}%", f"{margin:.3f}%",
                         f"{margin - p:+.3f}", f"{margin - control:+.3f}"))
        tables.extend([
            f"{title} trên cùng waveform test | Δ tính theo điểm phần trăm",
            table(("Điều kiện", "D16 gốc", "P", "P + CE", "P + CE + margin", "Δ so với P", "Δ so với CE"), rows),
        ])
    validation = report["validation"]
    selected = validation["selected_margin"]
    paired = report["test"]["white_10db"]
    return [
        f"{report['test_data']['samples']:,} mẫu kiểm tra mỗi điều kiện | {report['parameters']:,} tham số, "
        f"tinh chỉnh {report['trainable_parameters']} tham số ở các lớp chấm điểm",
        f"Chọn trên validation — margin={report['margin']:g}, α={selected['margin_weight']:g} | "
        f"epoch margin {selected['best']['epoch']}, epoch CE {validation['control']['best']['epoch']}",
        *tables,
        f"Ở 10 dB, margin thay đổi ròng {paired['margin_vs_p']['net']:+} mẫu đúng so với P "
        f"và {paired['margin_vs_control']['net']:+} mẫu đúng so với P + CE.",
    ]


def show_report(code, report, *, include_paper=True):
    _, title = SCENARIOS[code]
    if code == "G":
        sections = tempo_sections(report)
    elif code == "H":
        sections = latency_sections(report)
    elif code in "IJKL":
        sections = cascade_sections(code, report)
    elif code == "O":
        sections = distillation_sections(report)
    elif code == "P":
        sections = reliability_sections(report)
    elif code == "Q":
        sections = margin_sections(report)
    else:
        sections = path_sections(code, report)
    if code in "HMN" and report["dataset"] == "gsc_v2":
        sections.append(
            "Bảng 2 của PDF dùng D16. Bản đầy đủ đạt 94.99 ± 0.28%, bản bỏ đường đi có thứ tự đạt "
            "94.38 ± 0.35% (PDF báo cáo −0.62 điểm %). Đây là phép đo đóng góp của đường đi có thứ tự trên D16."
        )
    if include_paper:
        sections = [*paper_sections(paper_rows(code, report)), *sections]
    print("\n\n".join([f"Kịch bản {code} — {title}", *sections]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="*", type=str.upper, metavar="G–Q",
                        help="các chữ cái kịch bản cần hiển thị (mặc định: G đến Q)")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    reports = {}
    for code in dict.fromkeys(args.scenario or SCENARIOS):
        if code not in SCENARIOS:
            parser.error(f"không có kịch bản {code!r}. Chọn từ G đến Q.")
        filename, _ = SCENARIOS[code]
        path = args.results_dir / f"scenario_{code.lower()}_{filename}.json"
        if not path.is_file():
            print(f"Kịch bản {code}: chưa có kết quả tại {path}")
            continue
        reports[code] = json.loads(path.read_text(encoding="utf-8"))

    rows = [row for code, report in reports.items() for row in paper_rows(code, report)]
    if rows:
        print("\n\n".join(paper_sections(rows)))
        print()
    for code, report in reports.items():
        show_report(code, report, include_paper=False)
        print()


if __name__ == "__main__":
    main()
