# CSHTTT (INT3201) — Nhóm 22: Kịch bản thực nghiệm & Kết quả CircleMatch

Kho lưu trữ này tổng hợp toàn bộ **kịch bản thực nghiệm tự xây dựng**, **mã suy luận/kiểm chứng C99 (`c_edge/`)** và **kết quả trả về (`results/`)** của Nhóm 22 (UET — INT3201) trên nền tảng bài báo *CircleMatch: Prototype Matching with Circular Temporal Statistics for Tiny Keyword Spotting* (`ora942878/CircleMatch`).

> **Lưu ý:** Kho lưu trữ này **không bao gồm** mã nguồn gốc của tác giả (`circlematch/`, `train.py`, `infer.py`, v.v.) và **không bao gồm** bất kỳ tệp trọng số/checkpoint nào (`*.pt`, `*.pth`, `weights/`, `checkpoints/`, `weights_int8.h`).

## Cấu trúc thư mục

- `scenario_*.py` — Các kịch bản kiểm chứng, đánh giá bổ sung và thử nghiệm cải tiến (kịch bản A1–V, `scenario_baseline_diagnostics.py`, `scenario_pipeline_walkthrough.py`, v.v.).
- `check_data.py`, `download_gsc.py`, `evaluate_mean_pooling.py`, `external_baselines.py`, `make_smoke.py`, `train_missing.py` — Các script hỗ trợ chuẩn bị dữ liệu, đánh giá baseline và huấn luyện/đánh giá đối chứng.
- `run_colab_causal_u.sh`, `run_colab_missing.sh`, `run_mean_pooling_scenarios.ps1`, `train_causal_pink_colab.ipynb` — Kịch bản chạy trên Colab/Kaggle/PowerShell.
- `c_edge/` — Mã C99 thực thi mô hình lượng tử hóa INT8 trên thiết bị biên và script đối chiếu kết quả với PyTorch (`circlematch_edge.c`, `circlematch_edge.h`, `test_runner.c`, `export_c_weights.py`, `verify_c_vs_pytorch.py`, `c99_verification_report.json`).
- `results/` — Toàn bộ dữ liệu đầu ra thực nghiệm (`.json`, `.csv`, `.log`, `.md`, biểu đồ `.png`/`.html`/`.svg`), gồm kết quả chẩn đoán mô hình gốc, thực nghiệm Kaggle Causal D16 (`results/kaggle_causal_u/`), log mean pooling (`results/mean_pooling_logs/`) và các lần chạy smoke (`results/smoke_*`).
- `bao_cao_phan_tich_result_zip.md`, `phan_tich_kich_ban_P_Q.md`, `tom_tat_top3_cai_tien.md` — Ghi chú phân tích kết quả các kịch bản.

## Hướng dẫn tái lập

1. Clone kho mã nguồn gốc của tác giả:
   ```bash
   git clone https://github.com/ora942878/CircleMatch.git
   ```
2. Cài đặt phụ thuộc và tải bộ dữ liệu / trọng số theo hướng dẫn của kho gốc `ora942878/CircleMatch`.
3. Sao chép các tệp `scenario_*.py`, các script hỗ trợ và thư mục `c_edge/` từ kho này đặt cùng thư mục gốc của `CircleMatch`, sau đó chạy từng kịch bản tương ứng (ví dụ `python scenario_baseline_diagnostics.py`).
