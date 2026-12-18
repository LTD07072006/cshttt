# CSHTTT (INT3201) — Nhóm 22: Kịch bản thực nghiệm & Kết quả CircleMatch

Kho lưu trữ này tổng hợp toàn bộ **kịch bản thực nghiệm tự xây dựng**, **mã suy luận/kiểm chứng C99 (`c_edge/`)** và **kết quả trả về (`results/`)** của Nhóm 22 (UET — INT3201) trên nền tảng bài báo *CircleMatch: Prototype Matching with Circular Temporal Statistics for Tiny Keyword Spotting* (`ora942878/CircleMatch`).

> **Lưu ý:** Kho lưu trữ này **không bao gồm** mã nguồn gốc của tác giả (`circlematch/`, `train.py`, `infer.py`, v.v.) và **không bao gồm** bất kỳ tệp trọng số/checkpoint nào (`*.pt`, `*.pth`, `weights/`, `checkpoints/`, `weights_int8.h`).

## Tóm tắt kết quả đạt được

- **Tái lập & chẩn đoán mô hình gốc (`Circle-D16`, 3.238 tham số, GSC v2 — 4.890 mẫu kiểm thử):** Tái lập khớp bảng công bố gốc (`94,99 ± 0,28%`; hạt đại diện `D16_09` đạt `95,24%`, FAR `6,62%`), đồng thời chỉ ra hạn chế suy giảm mạnh dưới nhiễu (nhiễu trắng 10 dB: `75,24%`, 0 dB: `48,02%`; nhiễu nền thực tế OOD 10 dB: `77,24%`, 0 dB: `51,04%`) và tính phi nhân quả ở bộ mã hóa (`future_leakage = 0,0827`).
- **Tối ưu suy luận streaming (`scenario_r_streaming_optimized.py`):** Cắt giảm **81,75%** MACs lý thuyết (`22,05 → 4,02 MMACs/s`, tiết kiệm `5,48×`), nhanh hơn **1,20×** trên CPU 1 luồng (`8,03 → 6,71 ms` P50), **0** cửa sổ lệch dự đoán Top-1 trên 2.241 cửa sổ liên tục.
- **Lượng tử hóa W8A8 INT8 + Real Sin/Cos LUT-8bit (`scenario_t_quantization.py`):** Kiểm chứng trên đủ 4 bộ dữ liệu (`GSC v1`, `GSC v2`, `MSWC EN31`, `MSWC ES20`, tổng 24.486 mẫu kiểm thử); loại bỏ hoàn toàn số phức bằng bảng tra **404 B**, nén dung lượng Flash **2,53× – 3,56×** (`Circle-D16` còn `3,98–5,50 KB`), độ lệch độ chính xác đa số chỉ từ `−0,06` đến `−0,41` đpt.
- **Bản hợp nhất chốt cuối (`CausalCircleMatch-D16` Nhánh C + INT8+LUT8 — `scenario_u_causal_recursive.py`, `scenario_v_causal_int8_unified.py`):** Giữ nguyên **3.238 tham số**, **100% nhân quả** (`future_leakage = 0,0`), giảm **90,10%** MACs tầng Encoder/Matching (10 khung/hop), Flash ước tính **3,98 KB** (`4.074 B`), SRAM trạng thái streaming INT8 **448 B**. Đối chiếu trực tiếp với `D16_09` FP32 gốc trên GSC v2:

| Điều kiện kiểm tra (GSC v2, 4.890 mẫu) | `D16_09` gốc (FP32) | Nhánh C chốt (INT8+LUT8) | Chênh lệch |
|---|---:|---:|---:|
| Sạch (Clean) *(FAR)* | 95,24% *(6,62%)* | **94,40%** *(5,64%)* | −0,84 đpt *(FAR −0,98 đpt)* |
| Nhiễu trắng 10 dB *(hạt 59186)* | 75,24% | **87,53%** | **+12,29 đpt** |
| Nhiễu trắng 0 dB *(hạt 59187)* | 48,02% | **74,23%** | **+26,21 đpt** |
| Nhiễu nền thực tế 10 dB *(OOD, 4 tệp GSC)* | 77,24% | **84,95%** | **+7,71 đpt** |
| Nhiễu nền thực tế 0 dB *(OOD, 4 tệp GSC)* | 51,04% | **66,56%** | **+15,52 đpt** |
| Nhiễu hồng 0 dB *(`pink_noise.wav`)* | 67,24% | **78,57%** | **+11,33 đpt** |

- **Kiểm chứng mã C99 (`c_edge/c99_verification_report.json`):** Kết quả dự đoán C99 khớp **100%** (**4.890/4.890** mẫu) với PyTorch trên cả nền sạch (`94,40%`) và nhiễu trắng 10 dB (`87,53%`), với `max_stream_diff = 0,0`, `max_future_leak = 0,0` và độ trễ streaming 10 khung P50 đạt `0,58–0,93 ms`.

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
