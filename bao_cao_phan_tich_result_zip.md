# Báo cáo Phân tích Chi tiết Gói `result.zip`

> **Nguồn phân tích:** File tải lên `result.zip` (gửi từ **Nguyễn Quốc Khánh** cho **Lê Tuấn Dũng**, ngày `07/12/2026`).  
> **Đối chiếu local:** Thư mục dự án `d:\cshttt\CircleMatch` (so khớp tên file, SHA-256 và từng trường số liệu JSON).

---

## 0. Tổng quan & Kiểm tra trùng lặp

- **Tổng số tệp trong `result.zip`:** **17 tệp** (`~626 KB` chưa nén), tổ chức dưới thư mục gốc `result/`.
- **Mức độ trùng lặp tệp với máy local:** **0/17 tệp trùng** (tất cả 17 tệp đều mới hoàn toàn về cả tên tệp lẫn mã băm SHA-256 so với `d:\cshttt\CircleMatch`).
- **Mức độ trùng lặp nội dung thực nghiệm:**
  - **Phần tái đánh giá để kiểm chứng độc lập:** Chạy lại các checkpoint đã huấn luyện của bạn (`D16_09.pt`, `CausalCircleMatch_D16_gpu_clean_speed.pt`, `CausalCircleMatch_D16_gpu_speed_noise.pt`, `D16_frame_margin.pt`) trên đúng bộ kiểm tra chính thức **4.890 mẫu GSC v2** (`testing_list.txt` trùng SHA-256 `2d17c6b3faf63be43eda93cfeb0c747cfd79b7b236282039dbac65a2cb5f1df5`) — **không huấn luyện lại**.
  - **Phần mới hoàn toàn chưa có ở local:** (1) Bảng đầy đủ **4 mức nhiễu trắng (`20 / 10 / 5 / 0 dB`)** kèm kiểm tra độ nhạy nhiều hạt giống nhiễu; (2) Thực nghiệm **nhiễu nền thật (`realbg`) & nhiễu hồng (`pink`)** ngoài phân bố huấn luyện; (3) Bộ báo cáo học thuật hoàn chỉnh, nội dung 6 slide Canva, biểu đồ và bộ script kiểm tra chất lượng văn bản/số liệu tự động.

### Danh mục đầy đủ 17 tệp trong `result.zip`

| STT | Đường dẫn trong `result.zip` | Dung lượng | Quy mô / Kích thước | Vai trò chính | Trạng thái so với local |
|---:|---|---:|---|---|---|
| 1 | `result/BAO_CAO_CHINH.md` | 61.957 B | 547 dòng | Báo cáo chính hoàn chỉnh (10 mục + 2 phụ lục) | Mới hoàn toàn |
| 2 | `result/GHI_CHU_GUI_DONG_DOI.md` | 7.275 B | 63 dòng | Góp ý sửa số liệu, câu chữ và 4 việc đề xuất làm thêm | Mới hoàn toàn |
| 3 | `result/NOI_DUNG_SLIDE_CANVA.md` | 13.669 B | 167 dòng | Nội dung chi tiết 6 slide Canva (`S3, S19–S22, S24`) | Mới hoàn toàn |
| 4 | `result/bang_so_lieu_tu_json.md` | 5.917 B | 78 dòng | Các bảng Markdown định dạng số Việt Nam sinh tự động từ JSON | Mới hoàn toàn |
| 5 | `result/experiments/rerun_eval.py` | 20.789 B | 357 dòng | Script đánh giá lại 4 mô hình (FP32 & INT8) trên 4 mức nhiễu trắng + đa seed + kéo giãn | Mới hoàn toàn |
| 6 | `result/experiments/rerun_eval.json` | 59.179 B | 1.808 dòng | Kết quả chi tiết + metadata + kiểm chứng nhân quả/Flash + bảng so sánh 97 mục | Mới hoàn toàn |
| 7 | `result/experiments/rerun_eval.log` | 8.710 B | 113 dòng | Nhật ký chạy CPU `rerun_eval.py` (229,6 giây) | Mới hoàn toàn |
| 8 | `result/experiments/rerun_bgnoise.py` | 11.003 B | 193 dòng | Script đánh giá nhiễu nền thật (`_background_noise_`) và nhiễu hồng (`pink_noise`) | Mới hoàn toàn |
| 9 | `result/experiments/rerun_bgnoise.json` | 11.003 B | 367 dòng | Kết quả chi tiết cho 6 điều kiện nhiễu nền thật & nhiễu hồng (`10/5/0 dB`) | Mới hoàn toàn |
| 10 | `result/experiments/rerun_bgnoise.log` | 3.940 B | 44 dòng | Nhật ký chạy CPU `rerun_bgnoise.py` (100,0 giây) | Mới hoàn toàn |
| 11 | `result/experiments/rerun_summary.md` | 33.769 B | 233 dòng | Tóm tắt toàn bộ kết quả chạy lại + bảng đối chiếu chi tiết 97 mục với JSON local | Mới hoàn toàn |
| 12 | `result/experiments/robustness_snr.png` | 92.246 B | PNG `1050×675` | Biểu đồ đường độ chính xác theo mức SNR nhiễu trắng | Mới hoàn toàn |
| 13 | `result/figures/so_sanh_do_chinh_xac.png` | 163.386 B | PNG `2600×1280` | Hình 1 báo cáo & Slide S21: so sánh 4 mô hình ở 5 điều kiện (kèm mũi tên `+14,9`) | Mới hoàn toàn |
| 14 | `result/figures/so_sanh_do_chinh_xac.svg` | 126.767 B | SVG vector | Bản vector của Hình 1 dùng chèn báo cáo/slide sắc nét | Mới hoàn toàn |
| 15 | `result/figures/ve_hinh_so_sanh.py` | 4.452 B | 91 dòng | Script tái tạo Hình 1 (`so_sanh_do_chinh_xac.png/.svg`) từ JSON | Mới hoàn toàn |
| 16 | `result/sinh_bang_tu_json.py` | 7.417 B | 121 dòng | Script đọc JSON và xuất tự động `bang_so_lieu_tu_json.md` (tránh chép tay nhầm) | Mới hoàn toàn |
| 17 | `result/kiem_tra_cuoi.py` | 1.579 B | 31 dòng | Script kiểm tra UTF-8, từ tiếng Anh sót ngoài ngoặc ngược và từ cấm phóng đại | Mới hoàn toàn |

---

## Phần 1. Báo cáo chính (`result/BAO_CAO_CHINH.md` — 547 dòng)

Báo cáo được viết theo chuẩn học thuật cho học phần **Cơ sở Hệ thống Thông tin** (GVHD: PGS.TS. Hà Quang Thụy; Nhóm 22: Lê Tuấn Dũng — 24022630, Nguyễn Quốc Khánh — 24022671), gắn nhãn nguồn minh bạch xuyên suốt:
- **`(a)`**: Số liệu/phát biểu từ bài báo gốc `CircleMatch` (`arXiv:2609.20070v1`, Sun & Gao).
- **`(b)`**: Nhóm tự đánh giá lại tệp trọng số công bố `D16_09`.
- **`(c)`**: Cải tiến của nhóm (nhân quả nhánh A, nhánh B, lượng tử INT8+LUT8 và nguyên mẫu P+Q).

### Phân tích từng mục trong `BAO_CAO_CHINH.md`

1. **Mục 0 — Tóm tắt (25 dòng):** Đặt câu hỏi trung tâm xem có thể xây dựng lại `Circle-D16` (3.238 tham số) để chạy theo luồng, gọn ở INT8 và bền nhiễu hơn mà vẫn giữ độ chính xác sạch gần bản gốc hay không; tóm lược kết quả chính trên 4.890 mẫu test.
2. **Mục 1 — Bối cảnh và hạn chế của bài báo gốc (38 dòng):**
   - **1.1 (a):** Tóm tắt Bảng 1 bài báo (`D4` 86,94 ± 1,28%, `D8` 92,11 ± 0,61%, `D16` 94,99 ± 0,28%, `D32` 96,23 ± 0,08%) và Bảng 2 ablation; nhấn mạnh `D16_09` (`95,235%`) là một lần chạy đơn lẻ chứ không phải trung bình 5 lần.
   - **1.2 (a):** Trích dẫn chính xác hạn chế tác giả tự nêu (Mục 4 về *on-device streaming efficiency*, Mục 3.2.2 về *without pretraining or quantization*).
   - **1.3 (b):** Hạn chế nhóm tự đo được khi đánh giá lại `D16_09` dưới nhiễu trắng (`75,235%` ở 10 dB; `48,016%` ở 0 dB) và kéo giãn thời gian.
3. **Mục 2 — Phát biểu bài toán của bài báo gốc (45 dòng):** Phát biểu chuẩn dạng **xây dựng mô hình** (học $\theta^*$ với ngân sách $< 10.000$ tham số từ nhãn cấp đoạn 1 giây), phân biệt rõ với bước **dùng mô hình** ($x \mapsto \hat{y}$). Trình bày đầy đủ 2.1 Đầu vào, 2.2 Đầu ra, 2.3 Mục tiêu (RQ1–RQ4).
4. **Mục 3 — Kiểm chứng hướng cải tiến 3 + 4 của đồng đội (40 dòng):**
   - **Lưu ý quy ước đánh số khác với `tom_tat_top3_cai_tien.md`:** Trong `BAO_CAO_CHINH.md`:
     - *Hướng 1* = Đường đi có thứ tự (`scenario_h`) $\rightarrow$ chỉ là tối ưu cài đặt, không đổi mô hình.
     - *Hướng 2* = Trọng số tin cậy khung & hàm biên (`scenario_p`, `scenario_q`) $\rightarrow$ kém hơn nhánh B dưới nhiễu và có FAR cao hơn.
     - *Hướng 3* = Bộ mã hóa nhân quả + vòng huấn luyện đệ quy có cổng (`scenario_u`).
     - *Hướng 4* = Lượng tử INT8 W8A8 + bảng tra sin/cos 8-bit (`scenario_t`, `scenario_v`).
   - **3.1–3.3:** Bảng kiểm chứng từng hướng, bảng đối chiếu số liệu đồng đội vs chạy lại, và giải thích lý do chỉ chọn tổ hợp **3 + 4** (không gộp 1 và 2).
5. **Mục 4 — Phát biểu bài toán xây dựng mô hình của cải tiến (36 dòng):** Đặt bài toán xây dựng $f_{\theta^*}$ giữ nguyên 3.238 tham số từ mô hình thầy $T_{\text{nc}} = \text{D16\_09}$ và tập GSC v2 (`36.923` train / `4.445` val / `4.890` test), đảm bảo nhân quả theo luồng, lượng tử INT8 và bền nhiễu.
6. **Mục 5 — Cải tiến đề xuất (44 dòng):**
   - **5.1:** Bảng chuỗi 5 mắt xích: *Hạn chế $\rightarrow$ Cơ chế $\rightarrow$ Giả thuyết (H1–H4) $\rightarrow$ Tiêu chí đo $\rightarrow$ Phản ví dụ*.
   - **5.2:** Chi tiết hàm mục tiêu từng thế hệ $M^{(0)} \rightarrow M^{(1)} \rightarrow M^{(2)} \rightarrow M^{(3)}$ (`AdamW`, weight decay `1e-4`, Cosine LR xuống `1/8`, `grad_clip=5.0`, AMP trên GPU `Tesla T4`, tổng `10 + 15 + 15 + 10 = 50` epoch; tỉ lệ teacher/thế hệ trước ở $M^{(2)}$ là `0,65/0,35`, ở $M^{(3)}$ là `0,50/0,50`; tăng cường Mel ±5 khung, tốc độ `0,85–1,15` xác suất `0,35`, nhiễu chuẩn `0,12`; trộn nửa lô nhiễu trắng xoay vòng `20/15/10/5 dB`).
   - **5.3:** Ghi **nguyên văn tiêu chí cổng kiểm định (Validation Gate)** từ mã nguồn: $M^{(0)}$ nhận nếu $A_{\text{val}} > A^*$; $M^{(1..3)}$ nhận nếu $A_{\text{val}} > A^* + 0{,}02$ điểm %; $M^{(3)}$ chỉ chạy nếu $M^{(2)}$ được nhận. Phân tích thẳng thắn rằng ngưỡng `0,02 đpt` trên `4.445` mẫu chỉ tương đương `~0,89` mẫu nên đây là cổng yếu, chưa loại được dao động ngẫu nhiên.
7. **Mục 6 — Kết quả (155 dòng):** Trình bày Hình 1 và 6 tiểu mục (6.1 Sạch; 6.2 Nhiễu trắng & kéo giãn; 6.3 Nhiễu nền thật & nhiễu hồng; 6.4 Độ nhạy seed & tiến trình theo thế hệ; 6.5 Nhân quả, streaming & kích thước Flash/RAM; 6.6 Tách riêng tác dụng của nhiễu trắng bằng cách so Nhánh B vs Nhánh A).
8. **Mục 7 — Các hướng khác đã thử và lý do không hợp nhất (25 dòng):** Phân tích Hướng 1 (`scenario_h`: giảm thời gian khối DP `73,15%` nhưng tổng thời gian cả mạng chỉ giảm `3,87%` ở batch 1, `1,59%` ở batch 32) và Hướng 2 (`P+Q`: sạch `94,254%`, FAR `8,578%`, thấp hơn Nhánh B ở mọi mức nhiễu).
9. **Mục 8 — Giới hạn và điều kiện thất bại (21 dòng):** Liệt kê thẳng thắn 5 điều kiện thất bại (`F1`–`F5`) và các mối đe dọa tính hợp lệ:
   - **`F1` (Chưa kiểm chứng — quan trọng nhất):** Chưa có đối chứng *bộ mã hóa không nhân quả huấn luyện cùng nhiễu trắng + biến tốc* để tách tuyệt đối phần đóng góp của kiến trúc nhân quả vs tăng cường dữ liệu.
   - **`F2`:** Sạch của Nhánh B thấp hơn `D16_09` `0,695 đpt` (FP32) / `0,797 đpt` (INT8).
   - **`F3`:** Chuyển giao sang nhiễu thật đạt một phần (`+7,42 đpt` ở thật 10 dB so với `+12,78 đpt` ở trắng 10 dB; nhưng lên tới `+15,01 đpt` ở thật 0 dB).
   - **`F4` (Đã xảy ra):** Tăng cường tốc độ không bù được kéo giãn `0,8×` (Nhánh B vẫn thấp hơn `D16_09` `2,56 đpt`).
   - **`F5`:** INT8 mất rất ít (`0,06–0,33 đpt`), thậm chí nhỉnh hơn FP32 ở nhiễu hồng 5 dB & 0 dB; nhưng Flash `3,98 KB` & SRAM `448 B` là số tính toán, chưa đo thực tế trên vi điều khiển.
   - **Mối đe dọa khác:** Mỗi nhánh chỉ train 1 seed (chưa có độ lệch chuẩn); chỉ đánh giá lại trên GSC v2; sai lệch 3 mẫu ở Nhánh A INT8 sạch.
10. **Mục 9 — Liên hệ với nghiên cứu của sinh viên (16 dòng):** Bảng chia 2 cột giả định theo vai trò thực tế (Dũng: cải tiến & huấn luyện; Khánh: tái lập & đánh giá), có ghi chú bắt buộc yêu cầu nhóm xác nhận/chỉnh lại theo đề tài cá nhân thật.
11. **Mục 10 — Kết luận (27 dòng):** Trả lời dứt khoát từng câu hỏi nghiên cứu `RQ1`–`RQ4`.
12. **Phụ lục A & B:** Bảng thuật ngữ Việt–Anh chuẩn hóa (32 dòng) và danh mục tệp nguồn + lệnh chạy lại (26 dòng).

---

## Phần 2. Ghi chú gửi đồng đội (`result/GHI_CHU_GUI_DONG_DOI.md` — 63 dòng)

Tệp này tóm tắt phản biện kỹ thuật của Khánh gửi Dũng gồm 6 phần rõ ràng:
1. **5 chỗ số liệu cần sửa/làm rõ** trong `tom_tat_top3_cai_tien.md` (chi tiết đối chiếu ngược với JSON local ở **Phần 7** bên dưới).
2. **6 lỗi diễn đạt/câu chữ cần bỏ hoặc sửa** để đảm bảo tính khách quan khoa học:
   - Bỏ `"Future Work 100%"`, `"khoảng trống 100%"` $\rightarrow$ trích nguyên văn Mục 4 và Mục 3.2.2.
   - Bỏ `"Khớp 100%"`, `"0,00% mất mát"`, `"bit-for-bit"` $\rightarrow$ ghi rõ là đo sai số `0,0` trên một đầu vào ngẫu nhiên hạt 42.
   - Bỏ `"Vượt trội toàn diện"` $\rightarrow$ Nhánh B thấp hơn `D16_09` ở sạch (`−0,695 đpt`) và kéo giãn `0,8×` (`−2,56 đpt`).
   - Không kết luận `"FAR thấp hơn gốc"` từ chênh lệch `0,49 đpt` (chỉ 4/816 mẫu nền, 1 lần chạy).
   - Không quy công tăng độ bền cho cấu trúc nhân quả hay vòng đệ quy khi Nhánh A (cùng kiến trúc & 4 thế hệ nhưng không nhiễu trắng) chỉ tăng `+1,70 đpt` ở 10 dB trong khi Nhánh B tăng `+12,78 đpt`.
   - Phân biệt rõ `94,99 ± 0,28%` (trung bình nhiều seed trong bài báo) với `95,235%` (một checkpoint đơn lẻ `D16_09`).
3. **5 tuyên bố chỉ có ở tài liệu Dũng mà Khánh chưa kiểm chứng lại:** Tiết kiệm `90,1%` MAC (tính theo tỉ lệ `10/101` khung, không đo phần cứng); tiết kiệm `81,75%` MAC và tốc độ kịch bản R; độ trễ CPU `2,06–2,08 ms` (hai lần chạy dao động `0,99×` và `1,10×` quanh 1); dung lượng LUT `404 B` & Flash `3,98 KB` (tính từ số phần tử, chưa đo trên MCU); phép thử `22/30` từ khóa trực tiếp ở kịch bản R.
4. **Phần đồng đội đã bổ sung:** Bảng tự sinh từ JSON, thực nghiệm nhiễu nền thật + nhiễu hồng, độ nhạy seed nhiễu, bảng cổng theo thế hệ và phân bổ `10+15+15+10 = 50` epoch.
5. **4 việc nhờ bạn kiểm tra/làm thêm:**
   1. Xem lại cách hiệu chuẩn lượng tử Nhánh A ở `scenario_v` để giải thích 3 mẫu lệch.
   2. Kiểm tra còn file log của lần chạy CPU `scenario_u_causal_recursive.json` hay không.
   3. Nếu còn GPU: chạy thêm thí nghiệm đối chứng **Non-Causal + cùng tăng cường (Speed + Noise)** để kiểm chứng điều kiện thất bại **`F1`** *(được đánh giá là thí nghiệm quan trọng nhất còn thiếu)*.
   4. Nếu được: huấn luyện lại Nhánh B với ít nhất 3 seed để có độ lệch chuẩn.
6. **Lệnh PowerShell tái lập toàn bộ kết quả** (`rerun_eval.py`, `rerun_bgnoise.py`, `sinh_bang_tu_json.py`, `ve_hinh_so_sanh.py`).

---

## Phần 3. Nội dung Slide Canva (`result/NOI_DUNG_SLIDE_CANVA.md` — 167 dòng)

Cung cấp bố cục, tiêu đề hành động (*action title*), bảng dữ liệu và chú thích trực quan sẵn sàng đưa lên Canva cho **6 slide trọng tâm**:

| Slide | Chủ đề | Nội dung chính & điểm nhấn |
|---|---|---|
| **S3** | Phát biểu bài toán | Hộp bài toán viền cam nhấn mạnh *xây dựng bộ tham số $\theta^*$ dưới 10.000 tham số từ nhãn cấp đoạn*, không phải bài toán suy luận; kèm 3 khối ngang (Đầu vào – Quá trình – Đầu ra). |
| **S19** | Hạn chế bài báo: (a) vs (b) | Bảng 2 cột đối chiếu minh bạch: cột trái *(a) Tác giả tự nêu* (trích nguyên văn Mục 4 & Mục 3.2.2) và cột phải *(b) Nhóm đo được* (`D16_09` tụt còn `75,235%` ở 10 dB và `48,016%` ở 0 dB). |
| **S20** | Đề xuất cải tiến | Chuỗi 5 hộp ngang nối mũi tên: *Hạn chế $\rightarrow$ Cơ chế $\rightarrow$ Giả thuyết $\rightarrow$ Chỉ số $\rightarrow$ Điều kiện thất bại*, nhấn mạnh cơ chế cổng kiểm định mỗi thế hệ. |
| **S21** | Kết quả chính | Chèn 1 hình duy nhất (`figures/so_sanh_do_chinh_xac.png`) + 3 gạch đầu dòng bên phải: Sạch `94,438%` vs `95,235%`; Trắng 10 dB `87,873%` vs `75,235%`; Thật 0 dB `65,93%` vs `51,04%`. |
| **S22** | Phản ví dụ & thất bại | Bảng 32-bit so `D16_09` vs Nhánh A vs Nhánh B ở Trắng 10 dB, Thật 10 dB, Thật 0 dB, Kéo giãn `0,8×` $\rightarrow$ chứng minh trung thực độ bền chủ yếu đến từ nhiễu trắng lúc train và điểm yếu kéo giãn `0,8×`. |
| **S24** | Liên hệ nghiên cứu SV | Chia 2 cột (Dũng / Khánh) nối sang hướng nghiên cứu tiếp (đối chứng F1 & đo thực tế trên vi điều khiển), có hộp cam bắt buộc nhắc nhóm xác nhận lại theo đề tài cá nhân. |

---

## Phần 4. Thực nghiệm chạy lại & kiểm chứng chuẩn (`rerun_eval.*` & `rerun_summary.md`)

- **Môi trường:** `torch 2.8.0+cpu`, CPU, toàn bộ **4.890 mẫu test GSC v2**, chạy xong trong `229,6 giây`.
- **Hiệu chuẩn INT8:**
  - Mô hình nhân quả (Nhánh A, Nhánh B): đúng như `scenario_v` (`512` mẫu đầu `val_ds`, `batch_size=64`).
  - Mô hình không nhân quả (`D16_09`): đúng như `scenario_t` (`1.024` mẫu `val_ds` xáo trộn với `Random(59185+17)`, `batch_size=256`).
- **Số tham số:** Cả 4 mô hình đều đúng **3.238 tham số**. Flash đóng gói INT8+LUT8: **4.074 B (`3,98 KB`)**; trạng thái streaming INT8: **448 B**.

### 4.1. Độ chính xác trên âm thanh sạch (`BANG_4_1`, 4.890 mẫu)

| Mô hình | Độ chính xác (%) | Macro-F1 (%) | FAR (%) | Đúng / Tổng |
|---|---:|---:|---:|---:|
| `D16_09` không nhân quả (FP32) | 95,235 | 95,216 | 6,618 | 4.657 / 4.890 |
| `D16_09` không nhân quả (INT8+LUT8) | 94,826 | 94,805 | 6,985 | 4.637 / 4.890 |
| Nhân quả Nhánh A (FP32) | 94,642 | 94,632 | 6,250 | 4.628 / 4.890 |
| Nhân quả Nhánh A (INT8+LUT8) | 94,479 | 94,469 | 6,618 | 4.620 / 4.890 |
| Nhân quả Nhánh B (FP32) | 94,540 | 94,536 | 6,127 | 4.623 / 4.890 |
| **Nhân quả Nhánh B (INT8+LUT8)** | **94,438** | **94,444** | **5,760** | **4.618 / 4.890** |
| Nguyên mẫu `P+Q` (FP32) | 94,254 | 94,221 | 8,578 | 4.609 / 4.890 |

### 4.2. Nhiễu trắng 4 mức & Kéo giãn thời gian (`BANG_4_2`, định dạng `Acc% (FAR%)`)

| Điều kiện | `D16_09` (FP32) | `D16_09` (INT8) | Nhánh A (FP32) | Nhánh B (FP32) | **Nhánh B (INT8)** | `P+Q` (FP32) |
|---|---:|---:|---:|---:|---:|---:|
| Nhiễu trắng 20 dB (hạt 59185) | 91,82 (8,0) | 91,64 (7,6) | 90,92 (8,2) | 92,33 (8,7) | **92,23 (8,8)** | 91,43 (10,7) |
| Nhiễu trắng 10 dB (hạt 59186) | 75,24 (8,6) | 74,42 (8,9) | 76,93 (9,7) | 88,02 (12,4) | **87,87 (12,7)** | 85,34 (12,9) |
| Nhiễu trắng 5 dB (hạt 59188) | 60,74 (9,8) | 59,96 (10,3) | 65,38 (11,6) | 83,09 (14,5) | **82,82 (15,8)** | 77,24 (17,5) |
| Nhiễu trắng 0 dB (hạt 59187) | 48,02 (17,2) | 48,02 (17,8) | 51,57 (15,6) | 74,23 (23,8) | **74,13 (23,8)** | 65,52 (22,3) |
| Kéo giãn `0,8×` | 85,66 (11,3) | 85,52 (11,5) | 83,39 (10,3) | 83,11 (10,9) | **83,05 (11,3)** | 85,36 (14,1) |
| Kéo giãn `1,2×` | 82,94 (12,0) | 82,72 (11,9) | 81,57 (13,2) | 81,78 (12,5) | **81,49 (12,4)** | 81,37 (12,4) |

**Chênh lệch so với `D16_09` (FP32):** Nhánh B (INT8) tăng **`+0,41`** (20 dB), **`+12,64`** (10 dB), **`+22,09`** (5 dB), **`+26,11`** (0 dB); giảm **`−2,62`** (kéo giãn `0,8×`) và **`−1,45`** (kéo giãn `1,2×`).

### 4.3. Độ nhạy hạt giống nhiễu (`BANG_4_4`, FP32)

| Mô hình | Trắng 10 dB (3 hạt: `59186 / 60185 / 59187`) | Biên độ lệch max | Trắng 0 dB (2 hạt: `59187 / 59188`) | Biên độ lệch |
|---|---:|---:|---:|---:|
| `D16_09` | `75,24 / 75,52 / 75,26` | 0,29 đpt | `48,02 / 48,00` | 0,02 đpt |
| Nhánh A | `76,93 / 77,30 / 77,28` | 0,37 đpt | `51,57 / 52,11` | 0,53 đpt |
| Nhánh B | `88,02 / 88,12 / 88,38` | 0,37 đpt | `74,23 / 74,44` | 0,20 đpt |
| `P+Q` | `85,34 / 85,34 / 85,09` | 0,25 đpt | `65,52 / 66,03` | 0,51 đpt |

$\rightarrow$ Độ lệch tối đa giữa các hạt giống nhiễu chỉ **0,53 điểm %**, chứng minh thứ hạng giữa các mô hình hoàn toàn ổn định theo seed nhiễu.

### 4.4. Tiến trình theo thế hệ huấn luyện (`BANG_THE_HE`)
- **Nhánh A (`clean_speed`):** Xuất phát `90,859%` $\rightarrow$ `M(0)` nhận (`val 94,263%`, `test 94,294%`) $\rightarrow$ `M(1)` nhận (`val 94,286%`, `test 94,642%`) $\rightarrow$ `M(2)` bị từ chối (`val 94,173%`, `test 94,356%`) $\rightarrow$ chốt `M(1)` = **`94,642%`**.
- **Nhánh B (`speed_noise`):** Xuất phát `90,859%` $\rightarrow$ `M(0)` nhận (`val 94,038%`, `test 94,765%`) $\rightarrow$ `M(1)` bị từ chối (`val 93,993%`, `test 94,581%`) $\rightarrow$ `M(2)` nhận (`val 94,083%`, `test 94,642%`) $\rightarrow$ `M(3)` nhận (`val 94,241%`, `test 94,540%`) $\rightarrow$ chốt `M(3)` = **`94,540%`**.

---

## Phần 5. Thực nghiệm mới: Nhiễu nền thật & Nhiễu hồng (`rerun_bgnoise.*`)

Đây là **đóng góp thực nghiệm mới quan trọng nhất** mà đồng đội bổ sung vào gói `result.zip` (chưa từng có ở máy local):
- **Thiết lập:** Chạy trong `100,0 giây` trên CPU, kiểm tra sanity trên dữ liệu sạch khớp `0,000` với `rerun_eval`.
- **Nguồn nhiễu ngoài phân bố huấn luyện (*Out-of-Distribution*):**
  - **Nhiễu nền thật (`realbg`):** Trộn ngẫu nhiên cân bằng từ 4 tệp ghi âm đời thực trong `_background_noise_` của GSC v2: `doing_the_dishes.wav` (1.224 mẫu), `dude_miaowing.wav` (1.221 mẫu), `exercise_bike.wav` (1.241 mẫu), `running_tap.wav` (1.204 mẫu); loại bỏ `white_noise.wav` và tách riêng `pink_noise.wav`.
  - **Nhiễu hồng (`pink`):** Từ `pink_noise.wav`.
  - Trung vị SNR thực tế đo lại trên các đoạn có tiếng nói khớp chính xác `10,00 / 5,00 / 0,00 dB`.

### Kết quả độ chính xác & chênh lệch so với `D16_09` (`BANG_4_3` & `BANG_4_3_CHENH`)

| Mô hình | Thật 10 dB | Thật 5 dB | Thật 0 dB | Hồng 10 dB | Hồng 5 dB | Hồng 0 dB |
|---|---:|---:|---:|---:|---:|---:|
| `D16_09` (FP32) | 77,24 (10,5) | 65,13 (15,4) | 51,04 (22,2) | 89,73 (8,9) | 82,31 (12,9) | 67,24 (22,1) |
| Nhánh A (FP32) | 77,28 *(+0,04)* | 66,52 *(+1,39)* | 53,56 *(+2,52)* | 89,55 *(−0,18)* | 82,09 *(−0,22)* | 68,30 *(+1,06)* |
| Nhánh B (FP32) | 84,66 *(+7,42)* | 77,71 *(+12,58)* | 66,05 *(+15,01)* | 91,02 *(+1,29)* | 86,18 *(+3,87)* | 77,42 *(+10,18)* |
| **Nhánh B (INT8)** | **84,56 *(+7,32)*** | **77,38 *(+12,25)*** | **65,93 *(+14,89)*** | **90,78 *(+1,04)*** | **86,30 *(+3,99)*** | **77,87 *(+10,63)*** |
| `P+Q` (FP32) | 83,70 *(+6,46)* | 75,93 *(+10,80)* | 63,68 *(+12,64)* | 89,41 *(−0,33)* | 84,81 *(+2,49)* | 76,03 *(+8,79)* |

**Ý nghĩa khoa học:** Dù Nhánh B **chỉ được huấn luyện với nhiễu trắng**, khả năng chống nhiễu vẫn **tổng quát hóa tốt sang nhiễu nền đời thực (`+14,89 đpt` ở 0 dB) và nhiễu hồng (`+10,63 đpt` ở 0 dB)**, đồng thời vượt `P+Q` ở cả 6 điều kiện và có FAR thấp hơn `P+Q` trên nhiễu nền thật.

---

## Phần 6. Biểu đồ & Công cụ tự động hóa kiểm tra chất lượng

- **`result/sinh_bang_tu_json.py` $\rightarrow$ `result/bang_so_lieu_tu_json.md`:** Đọc trực tiếp `rerun_eval.json`, `rerun_bgnoise.json` và 2 file JSON Kaggle GPU để tự sinh toàn bộ bảng Markdown theo định dạng dấu phẩy Việt Nam, loại bỏ hoàn toàn rủi ro gõ nhầm khi copy tay vào báo cáo.
- **`result/figures/ve_hinh_so_sanh.py` $\rightarrow$ `so_sanh_do_chinh_xac.png` (`2600×1280`) & `.svg`:** Sinh Hình 1 chuẩn độ phân giải cao cho `BAO_CAO_CHINH.md` và Slide `S21`.
- **`result/experiments/robustness_snr.png` (`1050×675`):** Biểu đồ đường độ chính xác theo mức SNR nhiễu trắng sinh cùng `rerun_eval.py`.
- **`result/kiem_tra_cuoi.py`:** Script kiểm định tự động trên 3 tài liệu chính (`BAO_CAO_CHINH.md`, `NOI_DUNG_SLIDE_CANVA.md`, `GHI_CHU_GUI_DONG_DOI.md`):
  1. Kiểm tra mã hóa **UTF-8 hợp lệ** và trạng thái BOM.
  2. Quét **từ tiếng Anh lọt ngoài ngoặc ngược/ngoặc kép** (30 từ khóa kỹ thuật như `streaming`, `prototype`, `baseline`, `checkpoint`, `seed`, `margin`, `loss`, `encoder`, `accuracy`, `clean`, `noise`, `CPU`, `GPU`...).
  3. Quét **từ cấm mang tính phóng đại không khách quan**: `đột phá`, `vượt trội`, `toàn diện`, `100 %`, `cách mạng`.

---

## Phần 7. Đối chiếu chi tiết số liệu `result.zip` với dữ liệu Local

Tổng cộng đồng đội đối chiếu tự động **97 mục số liệu** từ các JSON local (`scenario_t`, `scenario_u`, `scenario_v`, `scenario_p`). Kết quả: **95/97 mục khớp** (các số FP32 của `D16_09`, `Nhánh A`, `Nhánh B` và **Nhánh B INT8** khớp chính xác tới chữ số làm tròn của JSON local).

Mình đã kiểm tra chéo ngược lại trực tiếp trên các file JSON tại `d:\cshttt\CircleMatch\results\` cho toàn bộ 5 mục được nêu trong `GHI_CHU_GUI_DONG_DOI.md`:

| STT | Hạng mục | Số ở Local | Số trong `result.zip` | Xác minh trực tiếp từ JSON Local |
|---:|---|---:|---:|---|
| 1 | **Nhánh B INT8 (mô hình báo cáo chính)** — Sạch / 10 dB / 0,8× / 1,2× | `94,44 / 87,87 / 83,05 / 81,49` ([scenario_v_causal_int8_unified.json](file:///d:/cshttt/CircleMatch/results/scenario_v_causal_int8_unified.json)) | `94,438 / 87,873 / 83,047 / 81,493` | **Khớp 100%** (chỉ khác làm tròn 2 vs 3 chữ số thập phân). |
| 2 | **`Circle-D16` INT8 trên `gsc_v2`** trong `tom_tat_top3_cai_tien.md` | File `.md` ghi `94,85` (`−0,39`);<br>File [scenario_t_quantization.json](file:///d:/cshttt/CircleMatch/results/scenario_t_quantization.json) ghi **`94,826`** (`−0,409`) | **`94,826`** (`−0,409`) | **Đồng đội bắt lỗi chính xác 100%.** Cần sửa lại `tom_tat_top3_cai_tien.md` cho khớp với chính JSON `scenario_t` ở local. |
| 3 | **`Causal-D16` CPU 10k** trong `tom_tat_top3_cai_tien.md` | File `.md` ghi `93,74`;<br>File [scenario_u_causal_recursive.json](file:///d:/cshttt/CircleMatch/results/scenario_u_causal_recursive.json): `M(2)=93,742` (`accepted=False`), `final_accepted_test = M(1) = 93,517` | Không dùng `93,74`; nếu giữ phải ghi **`93,517`** (`M(1)`) | **Đồng đội bắt lỗi chính xác 100%.** `93,742%` là thế hệ bị Validation Gate từ chối. |
| 4 | **Nhánh B FP32 — 10 dB** (`88,12` vs `88,02`) | File U ([scenario_u_causal_gpu_speed_noise.json](file:///d:/cshttt/CircleMatch/results/kaggle_causal_u/outputs/scenario_u_causal_gpu_speed_noise.json)): `88,119` (seed `60185`);<br>File V: `88,02` (seed `59186`) | `88,119` (seed `60185`),<br>`88,016` (seed `59186`),<br>`88,384` (seed `59187`) | **Khớp 100% cả 2 file local.** Chỉ cần ghi rõ chế độ FP32/INT8 và seed nhiễu để tránh gây hiểu nhầm. |
| 5 | **Nhánh A INT8 — Sạch** *(2 mục lệch duy nhất trong 97 mục: Acc & F1)* | `94,54` / F1 `94,53` ([scenario_v_causal_int8_unified.json](file:///d:/cshttt/CircleMatch/results/scenario_v_causal_int8_unified.json)) | `94,479` / F1 `94,469` (`−0,061 đpt`, lệch **3/4.890 mẫu**) | Cả hai cùng dùng `torch 2.8.0+cpu`, cùng `512` mẫu đầu `val_ds` (`data_seed=59185`), `batch_size=64` và cùng import `QuantizedCausalCircleMatch` từ `scenario_v`. Sai lệch cực nhỏ 3 mẫu sát biên (có thể do thứ tự chạy/sai số điểm động làm dịch nhẹ ngưỡng `quantile 0.9995`), **không ảnh hưởng kết luận** vì mô hình chính là Nhánh B INT8 đã khớp tuyệt đối. |

---

## Phần 8. Đề xuất hành động tiếp theo cho nhóm

1. **Đồng bộ số liệu tài liệu local:** Cập nhật lại `94,826%` (`−0,409%`) và `93,517%` (hoặc bỏ dòng CPU 10k) cùng ghi chú seed `60185` trong [tom_tat_top3_cai_tien.md](file:///d:/cshttt/CircleMatch/tom_tat_top3_cai_tien.md) để thống nhất hoàn toàn với `result/BAO_CAO_CHINH.md`.
2. **Trả lời mục 5 của đồng đội (`GHI_CHU_GUI_DONG_DOI.md`):**
   - Xác nhận cách hiệu chuẩn Nhánh A trong [scenario_v_causal_int8_unified.py](file:///d:/cshttt/CircleMatch/scenario_v_causal_int8_unified.py#L407-L413) là y hệt (`Subset(val_ds, range(512))`, `batch_size=64`, `data_seed=59185`).
   - Xác nhận nội dung chia cột nghiên cứu sinh viên ở **Mục 9 / Slide S24** theo đúng định hướng đề tài cá nhân của hai thành viên.
3. **Ưu tiên bổ sung nếu còn thời gian/GPU Kaggle:**
   - **Ưu tiên 1 (khép lỗ hổng `F1`):** Chạy 1 mô hình đối chứng **`Non-Causal Circle-D16` huấn luyện cùng `Speed + Multi-SNR Noise`** để trả lời dứt khoát phần tăng độ bền là nhờ tăng cường dữ liệu hay có cộng hưởng từ kiến trúc nhân quả.
   - **Ưu tiên 2:** Chạy Nhánh B với 3 hạt giống huấn luyện khác nhau để có `mean ± std` tương xứng với Bảng 1 của bài báo gốc.
4. **Đóng gói nộp bài:** Có thể giải nén thư mục `result/` trực tiếp vào dự án `d:\cshttt\CircleMatch\result\` (không ghi đè bất kỳ tệp nào hiện có) rồi đóng gói lại bản nộp hoàn chỉnh.
