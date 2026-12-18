# Tóm tắt Toàn bộ Top 3 Cải tiến CircleMatch (Bản cập nhật đầy đủ 4 bộ dữ liệu & Kaggle GPU)

Tài liệu này tổng hợp **3 cải tiến trọng tâm** bám sát trực tiếp các khoảng trống và định hướng tương lai mà nhóm tác giả bài báo gốc **CircleMatch** (`arXiv:2609.20070v1`) đã nêu:
- **Mục 4 (Conclusion — Future Work duy nhất):** *"Future work will assess on-device streaming efficiency."*
- **Mục 3.2.2 (Comparison on MSWC):** *"highlighting CircleMatch’s potential for parameter-efficient KWS using tiny complete models without pretraining or quantization."*

Ba cải tiến kết nối thành một chuỗi logic thống nhất: **Tối ưu suy luận Streaming (không đổi trọng số)** $\rightarrow$ **Lượng tử hóa phần cứng nhúng INT8 + Real LUT (trên đủ 4 bộ dữ liệu)** $\rightarrow$ **Xây dựng kiến trúc mới `Causal-CircleMatch` + Tự cải tiến đệ quy (huấn luyện full 36.923 mẫu trên Kaggle GPU)**.

---

## Cải tiến 1: Streaming cửa sổ trượt + Rolling Circular + Banded Ordered-Path DP

- **Mã nguồn:** `scenario_r_streaming_optimized.py` (kế thừa `scenario_r_streaming.py` và `scenario_h_ordered_path.py`).
- **Mục tiêu:** Chuyển CircleMatch từ chế độ đánh giá tĩnh từng clip 1 giây sang **suy luận streaming liên tục theo thời gian thực** (cửa sổ 1 giây, bước trượt 100 ms = 10 frame mới, chồng lấn 90%) mà **không làm mất độ chính xác**.

### Cơ chế kỹ thuật
1. **Bộ đệm vòng âm thanh không cấp phát lại (`AudioWindows`):** Duy trì 1 giây PCM liên tục bằng double-buffer.
2. **Tái sử dụng đặc trưng 3 tầng:** Giữ nguyên phần bên trong cửa sổ trước cho Log-Mel (87/101 frame), Compressed features (83/101 frame) và Prototype responses (67/101 frame); chỉ tính lại các frame mới và frame sát biên chịu ảnh hưởng padding.
3. **Cập nhật thống kê vòng trượt (`RollingCircular`):** Khai thác tính bất biến pha của CircleMatch để trừ đóng góp frame rời cửa sổ và cộng frame mới trong hệ quy chiếu pha tuyệt đối, kèm rebase định kỳ (mỗi 128 bước) chống trôi sai số số thực.
4. **Banded Ordered-Path DP (`ordered_path_banded`):** Loại bỏ các ô không khả thi trong ma trận quy hoạch động đường đi và bỏ padding `-1e4`, tháo gỡ nút thắt cổ chai ở Circular Head.

### Kết quả thực nghiệm (Circle-D16, 225 giây âm thanh ghép từ test GSC v2, 2.241 cửa sổ, CPU 1 luồng)

| Chỉ số đo đạc | Baseline (Tính lại toàn bộ 101 khung) | Cached (Bản gốc R) | **Cached-Opt (Bản tối ưu R-opt)** | Cải thiện vs Baseline |
|---|---:|---:|---:|---:|
| Độ trễ suy luận CPU P50 | 8,03 ms | 7,28 ms | **6,71 ms** | **Nhanh hơn 1,20x** (−16,4%) |
| Độ trễ suy luận CPU P95 | 13,34 ms | 12,99 ms | **12,29 ms** | −1,05 ms |
| Độ trễ riêng Ordered-Path DP (P50 / P95) | 0,80 / 4,57 ms | 0,80 / 4,57 ms | **0,48 / 1,11 ms** | **Nhanh hơn 1,67x** |
| Thời gian CPU / giây âm thanh | 65,50 ms/s | 60,85 ms/s | **59,52 ms/s** | **Giảm 9,13%** |
| Từ khóa phát hiện đúng / Báo nhầm | 22/30 (FA: 3) | 22/30 (FA: 3) | **22/30 (FA: 3)** | **Trùng khớp số lượng** |
| Sai lệch logit tối đa / Cửa sổ lệch Top-1 | 0,0 / 0 | $2,38 \times 10^{-6}$ / 0 | **$2,38 \times 10^{-6}$ / 0** | **Không lệch Top-1** |

### Khối lượng tính toán thuật toán lý thuyết (On-Device MACs, hop 100 ms)

| Tầng xử lý | Baseline (MACs/cửa sổ) | Cached-Opt (MACs/cửa sổ) | Tiết kiệm |
|---|---:|---:|---:|
| Log-Mel Frontend (STFT + 32-Mel) | 1.429.049 | 198.086 | **−86,14%** |
| Acoustic Encoder | 688.416 | 177.152 | **−74,26%** |
| Prototype Matching | 124.432 | 32.032 | **−74,26%** |
| Circular Moments Aggregation | 36.360 | 9.360 | **−74,26%** |
| Ordered-Path DP & Readout | 6.348 | 6.108 | −3,78% |
| **Tổng cộng / cửa sổ 1 giây** | **2.205.421 MACs** | **402.418 MACs** | **−81,75%** |
| **Thông lượng tính toán (10 hop/s)** | **22,05 MMACs/s** | **4,02 MMACs/s** | **Tiết kiệm 5,48x** |

---

## Cải tiến 2: Lượng tử hóa INT8 (W8A8) + Gộp Conv-BN + Bảng tra Sin/Cos thực (LUT-8bit) trên đủ 4 bộ dữ liệu

- **Mã nguồn:** `scenario_t_quantization.py`
- **Kết quả & trọng số xuất thực tế:** `results/scenario_t_quantization.json`, `results/scenario_t_quantization_mswc.json`, `checkpoints/int8_export/`
- **Mục tiêu:** Đưa CircleMatch lên vi điều khiển giá rẻ không có FPU/số phức (ARM Cortex-M0/M4, ESP32) bằng lượng tử hóa **W8A8** và **xóa bỏ hoàn toàn số phức**, kiểm chứng trên **cả 4 bộ dữ liệu của Bảng 1 bài báo (24.486 mẫu test chính thức)**.

### Cơ chế kỹ thuật
1. **Gộp Conv + BatchNorm (BN Folding):** Hợp nhất toán học toàn bộ lớp BatchNorm vào trọng số/bias của Conv2d/Conv1d chuẩn CMSIS-NN (0 chi phí BatchNorm lúc suy luận).
2. **Thay số phức bằng Bảng tra thực (Real Sin/Cos LUT-8bit):** Tính sẵn $\cos(2\pi q t / T)$ và $\sin(2\pi q t / T)$ cho 101 frame $\times$ 2 harmonics dạng `int8` (`[-127, 127]`), cố định **404 bytes** — loại bỏ hoàn toàn số phức $\mathbb{C}$ và hàm lượng giác.
3. **Lượng tử hóa toàn phần W8A8 (PTQ INT8):** Đối xứng theo kênh (*per-channel symmetric `int8`*) cho toàn bộ Conv2d, Conv1d, Linear và Prototype; hiệu chuẩn kích hoạt (*per-tensor calibrated `int8`*) trên 1.024 mẫu validation xáo trộn.

### Kết quả đối chiếu toàn diện 16 cấu hình trên cả 4 bộ dữ liệu (Full Official Test)

| Dataset *(Số lớp / Mẫu test)* | Mô hình | Params | Paper FP32 *(Bảng 1)* | Ref FP32 | LUT Only *(0 số phức)* | **PTQ INT8 (W8A8 + LUT)** | $\Delta$ vs FP32 | Flash FP32 | **Flash INT8 *(gồm 404B LUT)*** | Tỷ lệ nén |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gsc_v1`** *(12 / 3.081)* | Circle-D4 | 982 | 85,74% | 85,00% | 85,04% | **84,61%** | −0,39% | 3,84 KB | **1,52 KB** | **2,53x** |
| **`gsc_v1`** | Circle-D8 | 1.702 | 91,11% | 91,63% | 91,63% | **91,40%** | −0,23% | 6,65 KB | **2,31 KB** | **2,88x** |
| **`gsc_v1`** | Circle-D16 | 3.238 | 94,09% | 94,03% | 94,03% | **93,87%** | **−0,16%** | 12,65 KB | **3,98 KB** | **3,18x** |
| **`gsc_v1`** | Circle-D32 | 6.694 | 95,44% | 95,39% | 95,39% | **95,13%** | −0,26% | 26,15 KB | **7,70 KB** | **3,40x** |
| **`gsc_v2`** *(12 / 4.890)* | Circle-D4 | 982 | 86,94% | 87,87% | 87,83% | **87,55%** | −0,33% | 3,84 KB | **1,52 KB** | **2,53x** |
| **`gsc_v2`** | Circle-D8 | 1.702 | 92,11% | 91,72% | 91,74% | **91,66%** | **−0,06%** | 6,65 KB | **2,31 KB** | **2,88x** |
| **`gsc_v2`** | Circle-D16 | 3.238 | 94,99% | 95,235% | **95,235%** | **94,826%** | −0,409% | 12,65 KB | **3,98 KB** | **3,18x** |
| **`gsc_v2`** | Circle-D32 | 6.694 | 96,23% | 96,32% | 96,30% | **96,11%** | **−0,20%** | 26,15 KB | **7,70 KB** | **3,40x** |
| **`mswc_en`** *(31 / 13.117)* | Circle-D4 | 1.381 | 80,01% | 80,87% | 80,84% | **80,06%** | −0,81% | 5,39 KB | **1,93 KB** | **2,80x** |
| **`mswc_en`** | Circle-D8 | 2.481 | 87,55% | 86,83% | 86,83% | **86,57%** | −0,27% | 9,69 KB | **3,09 KB** | **3,14x** |
| **`mswc_en`** | Circle-D16 | 4.777 | 90,29% | 90,15% | 90,16% | **89,91%** | −0,24% | 18,66 KB | **5,50 KB** | **3,39x** |
| **`mswc_en`** | Circle-D32 | 9.753 | 92,87% | 93,16% | 93,16% | **93,02%** | **−0,14%** | 38,10 KB | **10,70 KB** | **3,56x** |
| **`mswc_es`** *(20 / 3.398)* | Circle-D4 | 1.150 | 75,67% | 76,90% | 76,81% | **76,72%** | −0,18% | 4,49 KB | **1,69 KB** | **2,66x** |
| **`mswc_es`** | Circle-D8 | 2.030 | 86,90% | 87,11% | 87,11% | **86,82%** | −0,29% | 7,93 KB | **2,63 KB** | **3,01x** |
| **`mswc_es`** | Circle-D16 | 3.886 | 91,70% | 91,55% | 91,52% | **91,70%** | **+0,15%** | 15,18 KB | **4,62 KB** | **3,29x** |
| **`mswc_es`** | Circle-D32 | 7.982 | 93,66% | 94,11% | 94,11% | **93,56%** | −0,56% | 31,18 KB | **8,96 KB** | **3,48x** |

### Kết luận nổi bật
- **Xóa số phức gần như không giảm độ chính xác:** Ở 9/16 cấu hình, bản chỉ dùng LUT-8bit (404 bytes) đạt độ chính xác trùng khớp tới chữ số làm tròn (hoặc nhỉnh hơn nhẹ) so với bản dùng số phức FP32 gốc.
- **Nén sâu trên đa ngôn ngữ & đa từ vựng:** Giảm **2,53x – 3,56x** dung lượng Flash ước tính (D16 chỉ **3,98–5,50 KB**, D32 chỉ **7,70–10,70 KB**) với độ lệch chủ yếu từ **−0,04% đến −0,41%** (riêng `mswc_es` D16 tăng **+0,15%**; `mswc_en` D4 giảm −0,81%). Lưu ý: dung lượng Flash và RAM là số tính toán trên tệp xuất, chưa đo trực tiếp trên vi điều khiển thật.

---

## Cải tiến 3: Xây dựng kiến trúc mới `Causal-CircleMatch` + Tự cải tiến đệ quy (Full 36.923 mẫu trên Kaggle GPU)

- **Mã nguồn & Notebook:** `scenario_u_causal_recursive.py`, `run_colab_causal_u.sh`, Kaggle Kernel `tdl070706/circlematch-causal-d16-gpu-run2`.
- **Kết quả & Checkpoints GPU:**
  - `results/kaggle_causal_u/outputs/scenario_u_causal_gpu_clean_speed.json`
  - `results/kaggle_causal_u/outputs/scenario_u_causal_gpu_speed_noise.json`
  - `results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_clean_speed.pt`
  - `results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_speed_noise.pt`
- **Vấn đề giải quyết:** Dù Cải tiến 1 đã cache phần lớn cửa sổ, Encoder gốc của tác giả là **tích chập hai chiều (nhìn tương lai)** nên mỗi bước trượt 100 ms vẫn phải tính lại **26 frame** (10 mới + 16 biên). Ta **xây dựng lại kiến trúc Encoder nhân quả (`CausalCircleMatch`)** để triển khai luồng trực tiếp (không rò rỉ tương lai), đồng thời kết hợp tăng cường nhiễu trắng đa mức SNR ở Nhánh B để nâng độ bền dưới nhiễu trắng.

### Cơ chế kiến trúc & vòng lặp đệ quy
1. **Kiến trúc mới `CausalCircleMatch-D16` (3.238 tham số, +0 tham số dư):** Chuyển toàn bộ tích chập thời gian sang `CausalConv2d` / `CausalConv1d` (pad hoàn toàn bên trái, 0 frame nhìn tương lai), kèm suy luận theo trạng thái `encode_step` với bộ đệm SRAM chỉ **1.792 B (FP32) / 448 B (INT8)**, xử lý đúng **10 frame/hop**.
2. **Vòng lặp Tự cải tiến đệ quy (50 epoch trên full 36.923 mẫu train / 4.445 mẫu val):**
   - **Zero-shot Causal:** Chuyển thô sang nhân quả làm sụt **−4,38 đpt** (`95,23%` $\rightarrow$ `90,86%`).
   - **$M^{(0)}$ (CE thuần):** Huấn luyện nhân quả cơ bản kết hợp Speed Perturbation (0,85x–1,15x) và Multi-SNR Noise (20/15/10/5 dB ở Nhánh B).
   - **$M^{(1)}$ (Shift-Invariant Circular Distillation):** Chưng cất **24 đặc trưng vòng tròn bất biến dịch chuyển** (khớp pha bất chấp độ trễ nhân quả) + soft logits từ Teacher không nhân quả $T_{\text{nc}}$.
   - **$M^{(2)}, M^{(3)}$ (Self-Diagnosis + Hard-Sample Mining + Margin):** Tự chẩn đoán mẫu sai của thế hệ trước (~5,9–6,1% mẫu train), gán trọng số mẫu khó $w_i^{(t)} = 1 + \lambda \sigma(-m_i^{(t)})$ + Margin Loss + kiểm định tự động bằng **Validation Gate**.

### Kết quả Kaggle GPU trên TOÀN BỘ 4.890 mẫu test chuẩn GSC v2

| Cấu hình | Params | **Clean Acc (4.890)** | **Clean FAR** | **Noise 10 dB** | Stretch 0,8x | Stretch 1,2x | Frames/hop | Tiết kiệm MACs Enc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper PDF Bảng 1 (D16 5-seed NC) | 3.238 | **94,99 ± 0,28%** | — | — | — | — | 101 *(26\*)* | 0% *(74,3%\*)* |
| Ref `D16_09.pt` (Non-Causal gốc) | 3.238 | **95,23%** *(4657)* | 6,62% | 75,52% | 85,67% | 82,95% | 101 *(26\*)* | 0% *(74,3%\*)* |
| Zero-shot Causal *(chuyển thô)* | 3.238 | 90,86% *(4443)* | 7,84% | — | — | — | **10 (Causal)** | **90,10%** |
| Causal-D16 CPU *(M^(1) được nhận, không có nhật ký)* | 3.238 | 93,517% *(4573)* | 6,99% | — | — | — | **10 (Causal)** | **90,10%** |
| **Causal-D16 GPU Nhánh A (Speed)** | **3.238** | **94,64%** *(4628)* | 6,25% | 77,30% *(+1,78)* | 83,40% | 81,58% | **10 (Causal)** | **90,10%** |
| **Causal-D16 GPU Nhánh B (Speed+Noise)** | **3.238** | **94,54%** *(4623)* | 6,13% | **88,12%** *(FP32, hạt nhiễu 60185; +12,60)* | 83,11% | 81,78% | **10 (Causal)** | **90,10%** |
| **Causal-D16 GPU Nhánh C — CHỐT *(Speed+White+Pink FFT, 1 giai đoạn 10 ep, bỏ đệ quy, FP32)*** | **3.238** | **94,64%** *(4628)* | **6,13%** | **88,26%** *(FP32, hạt nhiễu 60185; +12,74)* | 83,11% | **81,86%** | **10 (Causal)** | **90,10%** |

*Ghi chú đánh đổi & giới hạn:* Mỗi nhánh GPU mới huấn luyện **1 lần**; ở dữ liệu sạch Nhánh B thấp hơn `D16_09` (`95,235%`) **−0,69 đpt (FP32)** / **−0,80 đpt (INT8)** và ở co giãn `0,8×` giảm **−2,6 đpt**. Tăng độ bền ở nhiễu trắng `10 dB` đến từ **tăng cường nhiễu trắng đa mức SNR**, không quy cho tính nhân quả hay vòng đệ quy (`M^(0)` kiểm thử đạt `94,765%` > `M^(3)` `94,540%`).

### Kiểm chứng Toán học Tính Nhân quả & Streaming (100 ms hop = 10 frames)
- **Rò rỉ tương lai (Future Leakage):** Non-Causal gốc = `0,082682` $\rightarrow$ **`Causal-CircleMatch` = `0,00000000`** (`STRICTLY CAUSAL = True`).
- **Sai số streaming 10 frame vs full 101 frame:** **`0,00000000`** *(khớp tới chữ số làm tròn của tệp JSON)*.
- **Tiết kiệm MACs tầng Encoder + Matching (tính toán lý thuyết):** **90,10%** (giảm thêm **2,6x** so với bản Cached không nhân quả `74,26%`).
- **RAM bộ đệm trạng thái streaming (số tính toán, chưa đo trên MCU thật):** **1.792 bytes (FP32) / 448 bytes (INT8)**.
- **Độ trễ Encoder + Matching trên CPU 1 luồng (P50):** `Causal 10f` (**2,06 ms**) nhanh hơn **1,10x** so với `Non-Causal 101f` (2,26 ms).

---

## Bảng tổng kết so sánh Top 3 Cải tiến

| Tiêu chí | Cải tiến 1: Streaming `R-opt` | Cải tiến 2: INT8 + LUT `T` | Cải tiến 3: `Causal-CircleMatch` `U` (GPU) |
|---|---|---|---|
| **Liên hệ với bài báo gốc** | Bám sát Mục 4 (*streaming*) | Kiểm chứng khoảng trống Mục 3.2.2 (*quantization / on-device*) | Bám sát Mục 4 (*on-device streaming*) + kiến trúc nhân quả |
| **Phạm vi kiểm chứng** | 2.241 cửa sổ liên tục GSC v2 | **Full 4 bộ dữ liệu (24.486 mẫu test)** | **Full 36.923 train / 4.445 val / 4.890 test (1 lần huấn luyện/nhánh)** |
| **Lợi ích nổi bật nhất** | **−81,75% MACs** (lý thuyết), nhanh **1,20x** CPU | Nén **2,53x – 3,56x Flash** ước tính (D16 **3,98 KB**), bỏ số phức | **Rò rỉ tương lai = 0**, **−90,10% MACs** Enc, **448 B** SRAM ước tính; Nhánh B **88,12%** ở 10 dB *(FP32, hạt nhiễu 60185)* |
| **Clean Accuracy & đánh đổi** | Không lệch dự đoán Top-1 | Chênh nhỏ (**−0,04% đến −0,41%** trên `gsc_v2`) | **94,64%** *(Nhánh C chốt FP32)* / **94,40%** *(Nhánh C INT8, FAR 5,64%)*; đánh đổi `0,8×` −2,6 đến −2,8 đpt |

---

## Bản Hợp nhất Chốt Cuối (Kịch bản V — Nhánh C, bỏ đệ quy + INT8 W8A8 + LUT-8bit)

- **Cấu hình chốt:** **Nhánh C** — kiến trúc `CausalCircleMatch-D16` (`3.238` tham số, 100% nhân quả), huấn luyện **1 giai đoạn duy nhất (10 epoch, bỏ vòng đệ quy `M(1)–M(3)`)** trên toàn bộ `36.923` mẫu train GSC v2 với `Speed Perturbation (0,85x–1,15x)` + hỗn hợp cân bằng **50% Nhiễu trắng + 50% Nhiễu hồng $1/f$ tổng hợp bằng FFT** (`20/15/10/5 dB`, `noise_prob = 0,35`, không sử dụng tệp `pink_noise.wav` lúc huấn luyện để tránh rò rỉ dữ liệu test), sau đó lượng tử hóa **Conv-BN Folding + W8A8 INT8 + Real Sin/Cos LUT-8bit (`404 B`)**.
- **Căn cứ khoa học để bỏ vòng đệ quy:** Thực nghiệm trên cả Nhánh C (cổng sạch) lẫn Nhánh D (cổng tổng hợp `0,5·val_clean + 0,5·val_noisy` + tự chẩn đoán lỗi sạch & nhiễu) đều cho thấy ngay ở giai đoạn đầu `M(0)` (10 epoch), mô hình đã đạt điểm cao nhất (`val_clean = 94,151%`, `val_noisy = 88,954%`, `gate = 91,5525%`); các thế hệ chưng cất tiếp theo kéo về Teacher `D16_09` sạch đều bị cổng từ chối. Bỏ đệ quy giúp quy trình **gọn, minh bạch, giảm 5× thời gian train** (10 epoch thay vì 50 epoch) mà đạt hiệu năng tốt nhất trên nhiễu nền thật.
- **Lệnh tái lập 1 giai đoạn (không đệ quy):**
  `python scenario_u_causal_recursive.py --width 16 --device cuda --amp --train-samples 0 --val-samples 0 --epochs-gen0 10 --epochs-gen1 0 --epochs-gen2 0 --epochs-gen3 0 --batch-size 256 --speed-aug --noise-aug --pink-noise-aug --noise-prob 0.35 --eval-robustness`
- **Tệp chốt:**
  - Trọng số FP32: `results/kaggle_causal_u/outputs/CausalCircleMatch_D16_gpu_speed_white_pink.pt`
  - Trọng số INT8+LUT8 xuất biên: `checkpoints/int8_export/gsc_v2/CausalCircleMatch_D16_branchC_INT8_LUT8.pt`
  - Báo cáo hợp nhất 13 điều kiện: `results/scenario_v_causal_int8_unified.json`
- **Thông số nhúng (tính theo phần tử, chưa đo trên MCU thật):** `3.238` tham số | Flash **`3,98 KB`** (`4.074 B`, nén `3,18×`, gồm `404 B` LUT-8bit) | SRAM trạng thái streaming INT8 **`448 B`** | `10` khung/hop (tính theo số khung: giảm `90,1%` Encoder) | `future_leakage = 0,0` | `chunk_max_err = 0,0` *(đầu vào ngẫu nhiên hạt 42)*.

### Đối chiếu đầy đủ 13 điều kiện (4.890 mẫu test chính thức GSC v2, bản hợp nhất **INT8+LUT8**)

| Điều kiện kiểm tra | `D16_09` gốc (FP32) | Nhánh A (INT8) | Nhánh B (INT8) | **Nhánh C — CHỐT (INT8)** | Chênh C vs `D16_09` |
|---|---:|---:|---:|---:|---:|
| **Sạch (Clean)** *(FAR)* | 95,24% *(6,62%)* | 94,54% *(6,62%)* | 94,44% *(5,76%)* | **94,40% *(5,64%)*** | −0,84 đpt |
| Nhiễu trắng 20 dB *(hạt 59185)* | 91,82% | 90,76% | 92,23% | **92,21%** | +0,39 đpt |
| Nhiễu trắng 10 dB *(hạt 59186)* | 75,24% | 76,67% | 87,87% | **87,53%** | +12,29 đpt |
| Nhiễu trắng 5 dB *(hạt 59188)* | 60,74% | 64,89% | 82,82% | **82,84%** | +22,10 đpt |
| Nhiễu trắng 0 dB *(hạt 59187)* | 48,02% | 51,88% | 74,15% | **74,23%** | **+26,21 đpt** |
| **Nhiễu nền thật 10 dB** *(OOD, 4 tệp GSC)* | 77,24% | 76,93% | 84,56% | **84,95%** | **+7,71 đpt** |
| **Nhiễu nền thật 5 dB** *(OOD, 4 tệp GSC)* | 65,13% | 66,40% | 77,38% | **77,93%** | **+12,80 đpt** |
| **Nhiễu nền thật 0 dB** *(OOD, 4 tệp GSC)* | 51,04% | 53,13% | 65,93% | **66,56%** | **+15,52 đpt** |
| Nhiễu hồng 10 dB *(`pink_noise.wav`)* | 89,73% | 89,39% | 90,78% | **90,59%** | +0,86 đpt |
| Nhiễu hồng 5 dB *(`pink_noise.wav`)* | 82,31% | 81,60% | 86,30% | **86,46%** | +4,15 đpt |
| Nhiễu hồng 0 dB *(`pink_noise.wav`)* | 67,24% | 68,22% | 77,87% | **78,57%** | **+11,33 đpt** |
| Kéo giãn tốc độ `0,8×` | 85,66% | 83,48% | 83,05% | 82,84% | −2,82 đpt |
| Kéo giãn tốc độ `1,2×` | 82,94% | 81,51% | 81,49% | **81,60%** | −1,34 đpt |
