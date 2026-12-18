# Kịch bản P và Q: cải tiến CircleMatch trong nhiễu trắng

Hai kịch bản dùng Circle-D16 với checkpoint `D16_09.pt`, 3.238 tham số và 4.890 mẫu test GSC v2 mỗi điều kiện. Bảng 1 của bài báo công bố **94,99 ± 0,28%** trên tập sạch. Các mức nhiễu bên dưới được so với D16 gốc chạy trên **cùng waveform nhiễu**. Chênh lệch accuracy và tỷ lệ báo nhầm đều tính bằng **điểm phần trăm**.

## P — Ưu tiên frame có dấu hiệu tiếng nói

### 1. Phát hiện hạn chế

D16 gốc đạt 95,235% trên audio sạch, nhưng còn 75,235% ở nhiễu trắng 10 dB và 48,016% ở 0 dB. CircleMatch tính điểm khớp prototype trên toàn cửa sổ rồi tổng hợp theo thời gian. Trong khoảng ngừng hoặc các frame tiếng nói yếu, tiếng nền có thể chiếm phần lớn năng lượng. Nếu các frame đó vẫn cho điểm khớp đáng kể, chúng có thể làm lệch thống kê dùng để phân loại.

### 2. Đặt giả thuyết

Nếu ưu tiên các frame có năng lượng nổi lên trên nền ước lượng, thì bằng chứng khớp prototype ở vùng có tiếng nói sẽ đóng góp nhiều hơn. **Dự đoán chính:** accuracy ở 10 dB tăng so với D16 gốc. **Tiêu chí để dùng làm mặc định:** trên validation, accuracy sạch giảm tối đa 0,5 điểm phần trăm và tỷ lệ báo nhầm ở 10 dB không tăng.

### 3. Đề xuất cải tiến và cơ sở thực tế

Tiếng nói có âm tiết, khoảng ngừng và năng lượng phân bố theo thời gian. Với nhiễu trắng cộng vào cả clip, các frame ít tiếng nói thường ít nổi bật hơn khi xét phần năng lượng vượt nền. P dùng phân vị 20% theo thời gian của từng dải log-Mel để ước lượng nền, rồi lấy phần năng lượng vượt nền làm tín hiệu gán trọng số. Trọng số có sàn dương để các frame yếu vẫn đóng góp.

Ở bước tổng hợp vòng tròn, P nhân bằng chứng của frame với trọng số trước khi chuẩn hóa. Nếu hai frame có cùng điểm khớp và trọng số lần lượt là 0,8 và 0,2, frame đầu đóng góp gấp bốn lần frame sau vào phân bố vị trí. Cấu hình được chọn áp dụng trọng số vào điểm cường độ phản hồi và thống kê vòng tròn, giữ công thức ordered path của D16. Cách này ưu tiên vùng nổi bật, nhưng vùng nổi bật vẫn có thể là một đoạn tiếng nền hoặc âm ngoài tập lệnh.

### 4. Thiết kế thí nghiệm

- Đối chứng dùng nguyên D16_09. Biến thể P dùng cùng checkpoint, encoder, prototype và waveform, chỉ thay cách tổng hợp phản hồi. Tổng tham số vẫn là 3.238.
- Trên 4.445 mẫu validation, thử 16 tổ hợp từ hai cách ước lượng frame, bốn hệ số trọng số và hai lựa chọn có hoặc không áp trọng số vào ordered path. Ưu tiên accuracy ở 10 dB với các ràng buộc ở bước 2. Nếu không có cấu hình đạt cả hai ràng buộc, đánh giá cấu hình có accuracy 10 dB tốt nhất trên validation để định lượng mức đánh đổi.
- Khóa cấu hình trước khi chạy 4.890 mẫu test sạch và nhiễu trắng 20, 10, 0 dB. Với từng điều kiện, cả hai bản nhận đúng cùng waveform. Đo accuracy, tỷ lệ báo nhầm và số mẫu sửa đúng/sai thêm.

### 5. Kiểm chứng giả thuyết

| Điều kiện test | D16 gốc | P | Chênh lệch | Đúng ròng |
|---|---:|---:|---:|---:|
| Sạch | 95,235% | 94,172% | −1,063 | −52 |
| 20 dB | 91,820% | 91,104% | −0,716 | −35 |
| 10 dB | 75,235% | **81,002%** | **+5,767** | **+282** |
| 0 dB | 48,016% | **58,793%** | **+10,777** | **+527** |

**Giải thích mức tăng.** Ở 10 dB, ma trận nhầm lẫn tái hiện hai bản trong Q cho thấy số mẫu được phân đúng trong 10 lớp lệnh tăng **2.933 → 3.231**, thêm 298 mẫu. Hai lớp nền `unknown` và `silence` mất 16 mẫu đúng, từ 746 còn 730. Hai phần cộng lại thành **+282 mẫu đúng ròng**. Kết quả phù hợp với cơ chế tăng ảnh hưởng của các frame mang bằng chứng về lệnh. Mặt khác, số lần dự đoán nhầm tiếng ngoài lệnh thành lệnh tăng **70 → 86**, tức tỷ lệ báo nhầm **8,578% → 10,539%**. Vì thử nghiệm chỉ thay cách tổng hợp, có thể quy chênh lệch cho thay đổi này trong thiết lập đã đo. Dữ liệu chưa có nhãn thời điểm tiếng nói theo frame để xác nhận trọng số chọn đúng vùng tiếng nói.

### 6. Kết luận

Kết quả ủng hộ giả thuyết chính trong nhiễu trắng 10 và 0 dB. P chưa đạt tiêu chí dùng làm mặc định. Không có cấu hình nào đạt đồng thời hai ràng buộc trên validation. Trên test sạch, P thấp hơn cả D16 chạy lại (**−1,063 điểm**) lẫn trung bình Bảng 1 (**−0,818 điểm**). Phạm vi kết luận là nhiễu trắng đã đo với checkpoint D16_09.

## Q — Thêm margin loss trên nền P

### 1. Phát hiện hạn chế

P cải thiện accuracy ở 10 dB lên 81,002%, nhưng vẫn còn 929 mẫu phân sai. Sau khi thay cách tổng hợp phản hồi, P vẫn dùng lớp chấm điểm đã học từ cách tổng hợp gốc. Hai câu hỏi cần tách riêng là **tinh chỉnh lớp chấm điểm có giúp thích nghi với đặc trưng mới không** và **margin có tạo thêm lợi ích so với chỉ tinh chỉnh bằng cross-entropy (CE) không**.

### 2. Đặt giả thuyết

Khi lớp đúng và lớp sai cạnh tranh có điểm gần nhau, một nhiễu động nhỏ có thể đổi lớp được dự đoán. Nếu thêm phạt khi khoảng cách điểm chưa đủ lớn, số lỗi giữa các lớp cạnh tranh có thể giảm. **Dự đoán chính:** `P + CE + margin` đạt accuracy cao hơn `P + CE` ở 10 dB trên cùng waveform. Theo dõi thêm accuracy sạch và tỷ lệ báo nhầm để phát hiện đánh đổi. So sánh Q với P cho biết lợi ích của cả quá trình tinh chỉnh, còn so sánh Q với `P + CE` cho biết phần tăng thêm từ margin trong thiết lập này.

### 3. Đề xuất cải tiến và cơ sở thực tế

Với điểm lớp đúng là `z_đúng` và điểm cao nhất trong các lớp sai là `z_sai`, Q dùng `CE + α × max(0, m + z_sai − z_đúng)`. Chẳng hạn, khi điểm đúng là 4,0 và điểm sai là 3,6, mô hình đã đoán đúng nhưng chỉ cách lớp sai 0,4. Với `m = 1`, mẫu vẫn nhận phần phạt margin là 0,6. CE cũng khuyến khích tăng điểm lớp đúng. Phần bổ sung của Q đặt một khoảng cách tối thiểu rõ ràng với đối thủ mạnh nhất. Khoảng cách điểm lớn hơn có thể giúp giữ quyết định trước nhiễu động nhỏ, nhưng điều đó cần được kiểm tra bằng kết quả thực nghiệm.

### 4. Thiết kế thí nghiệm

- Dùng bốn cấu hình: **D16 gốc**, **P chưa tinh chỉnh**, **P + CE**, và **P + CE + margin**. Hai nhánh tinh chỉnh khởi đầu từ cùng lớp chấm điểm của P, chỉ cập nhật 37 tham số của lớp này. Tổng vẫn là 3.238 tham số.
- Hai nhánh dùng cùng 10.000 mẫu train, mỗi mẫu có bản sạch và bản nhiễu trắng 10 dB. Giữ cùng thứ tự batch, bộ tối ưu và lịch học. Nhánh CE có `α = 0`. Nhánh margin thử `α ∈ {0,25; 0,5; 1}` với `m = 1`.
- Chọn epoch và hệ số trên validation theo trung bình accuracy sạch và 10 dB, ưu tiên tỷ lệ báo nhầm thấp hơn khi hòa. Cấu hình margin được chọn là `α = 1` ở epoch 7. Cấu hình CE chọn epoch 8. Sau đó chạy cả bốn cấu hình trên cùng 4.890 waveform ở từng điều kiện test. Kết quả D16 gốc và P tái hiện đúng accuracy lần trước.

### 5. Kiểm chứng giả thuyết

| Điều kiện test | D16 gốc | P | P + CE | Q: P + CE + margin | Q so với CE |
|---|---:|---:|---:|---:|---:|
| Sạch | 95,235% | 94,172% | 94,397% | 94,254% | −0,143 |
| 20 dB | 91,820% | 91,104% | 91,493% | 91,431% | −0,061 |
| 10 dB | 75,235% | 81,002% | 85,072% | **85,337%** | **+0,266** |
| 0 dB | 48,016% | 58,793% | 65,174% | **65,521%** | **+0,348** |

**Tách nguồn tăng ở 10 dB.** Tinh chỉnh CE đưa P từ 81,002% lên 85,072%, thêm **199 mẫu đúng ròng**. Thêm margin sửa đúng 20 mẫu và làm sai thêm 7 mẫu, tức **+13 mẫu đúng ròng** so với CE. Tổng hai phần là **+212 mẫu** so với P. Vì hai nhánh dùng cùng dữ liệu và cùng phần mô hình được tinh chỉnh, phép đối chứng tách được phần tăng nhỏ khi bổ sung margin với quy trình chọn cấu hình đã dùng.

**Kiểm tra lỗi cụ thể.** So với CE, Q tăng số dự đoán đúng trên 10 lớp lệnh **3.449 → 3.462** ở 10 dB. Riêng `up` tăng **343 → 350** và `right` tăng **349 → 352**, còn `off` giảm **360 → 358**. Hai bản đều báo nhầm 105 mẫu nền, tương ứng **12,868%**. Như vậy, phần tăng của margin đến từ việc nhận đúng thêm các lệnh trong phép thử này. Dữ liệu hiện có chưa đo trực tiếp phân bố khoảng cách logit trên test, nên chưa thể xác nhận mức tăng do khoảng cách logit lớn hơn trên toàn tập.

### 6. Kết luận

Q nâng accuracy ở 10 dB từ **75,235% của D16 gốc lên 85,337%**, tăng **10,102 điểm phần trăm**. Phần lớn mức tăng bổ sung so với P đến từ tinh chỉnh CE. Margin đóng góp thêm **0,266 điểm** ở 10 dB và **0,348 điểm** ở 0 dB, đồng thời giảm nhẹ accuracy so với CE trên tập sạch và ở 20 dB. Ở 10 dB, tỷ lệ báo nhầm của Q vẫn cao hơn P (**12,868% so với 10,539%**). Trên audio sạch, Q đạt **94,254%**, thấp hơn trung bình Bảng 1 **0,736 điểm phần trăm**. Kết quả ủng hộ một lợi ích bổ sung nhỏ của margin trong nhiễu trắng mạnh ở lượt chạy này.

## Mã và số liệu

- [Kịch bản D](scenario_d.py) và [log D](results/scenario_d_full.log).
- [Kịch bản P](scenario_p_frame_reliability.py) và [kết quả P](results/scenario_p_frame_reliability.json).
- [Kịch bản Q](scenario_q_margin_reliability.py) và [kết quả Q, gồm ma trận nhầm lẫn](results/scenario_q_margin_reliability.json).
- Xem lại hai bảng kết quả đã lưu bằng `.\.venv\Scripts\python.exe scenario_report.py P Q` từ thư mục dự án.
