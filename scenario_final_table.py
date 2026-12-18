"""In kết quả thí nghiệm độ tin cậy theo frame thành bảng Markdown sẵn sàng đưa vào slide."""

import argparse
import json
import sys
from pathlib import Path


DEFAULT_REPORT = Path(__file__).resolve().parent / "results" / "scenario_q_margin_reliability.json"


def format_percent(value):
    return f"{value:.3f}%".replace(".", ",")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="tệp JSON kết quả thí nghiệm Q (mặc định: results/scenario_q_margin_reliability.json)")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    test = report["test"]
    conditions = ("clean", "white_10db", "white_0db")
    configurations = (
        ("D16 gốc", "baseline"),
        ("Thêm trọng số khung hình", "weighted"),
        ("Thêm tinh chỉnh bằng entropy chéo", "control"),
        ("Thêm hàm mất mát margin", "margin"),
    )
    values = [
        [test[condition][key]["accuracy"] for condition in conditions]
        for _, key in configurations
    ]
    headers = ("Cấu hình", "Âm thanh sạch", "Nhiễu 10 dB", "Nhiễu 0 dB")
    rows = []
    for index, (label, _) in enumerate(configurations):
        cells = [label]
        cells.extend(format_percent(value) for value in values[index])
        rows.append(cells)

    widths = [max(len(headers[column]), *(len(row[column]) for row in rows))
              for column in range(len(headers))]
    print("## Số liệu để vẽ biểu đồ tăng tiến\n")
    print("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    print("| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |")
    for row in rows:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")


if __name__ == "__main__":
    main()
