#!/usr/bin/env bash
# Script chạy huấn luyện các thành phần còn thiếu trên Google Colab
# Sử dụng GPU: Runtime -> Change runtime type -> T4 GPU (hoặc A100 / L4)

set -e

echo "=== [1/4] KIỂM TRA MÔI TRƯỜNG PHẦN CỨNG ==="
nvidia-smi

echo "=== [2/4] TẠO THƯ MỤC LƯU TRỮ TRÊN GOOGLE DRIVE ==="
CHECKPOINT_DIR="/content/drive/MyDrive/CircleMatch/checkpoints"
LOG_DIR="/content/drive/MyDrive/CircleMatch/logs"
DATA_DIR="/content/DATA/speech_commands_v0.02"

mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOG_DIR}"

echo "=== [3/4] CÀI ĐẶT THƯ VIỆN BỔ SUNG (NẾU CHƯA CÓ) ==="
pip install -q torchaudio soundfile pandas

echo "=== [4/4] BẮT ĐẦU HUẤN LUYỆN CÁC MÔ HÌNH CÒN THIẾU ==="

# -------------------------------------------------------------------------
# LỰA CHỌN 1: Huấn luyện Baseline "Mean pooling + linear" (Table 2)
# Khối này bù đắp đúng điểm khuyết thiếu duy nhất trong toàn bộ bài báo (2,412 params).
# Bạn có thể chọn train 1 seed nhanh hoặc 5 seeds để lấy mean ± std.
# -------------------------------------------------------------------------
echo "--> Đang train baseline Mean pooling + linear (5 seeds)..."
python -u train_missing.py \
  --target mean_linear \
  --dataset gsc_v2 \
  --root "${DATA_DIR}" \
  --device cuda \
  --amp \
  --num-workers 2 \
  --batch-size 64 \
  --epochs 100 \
  --seeds 59185 59186 59187 59188 59189 \
  --output "${CHECKPOINT_DIR}" \
  2>&1 | tee "${LOG_DIR}/train_mean_linear.log"

# -------------------------------------------------------------------------
# LỰA CHỌN 2 (Tuỳ chọn): Train thêm 3 seeds còn thiếu cho 4 nhóm Ablation (Bảng 2)
# Bỏ comment các dòng bên dưới nếu bạn muốn train bổ sung cho đủ 5 seeds ablation.
# -------------------------------------------------------------------------
# echo "--> Đang train bổ sung seeds 3, 4, 5 cho 4 nhóm Ablation..."
# python -u train_missing.py \
#   --target ablations \
#   --dataset gsc_v2 \
#   --root "${DATA_DIR}" \
#   --device cuda \
#   --amp \
#   --num-workers 2 \
#   --batch-size 64 \
#   --epochs 100 \
#   --seeds 59187 59188 59189 \
#   --output "${CHECKPOINT_DIR}" \
#   2>&1 | tee "${LOG_DIR}/train_ablations.log"

echo "=== HOÀN TẤT HUẤN LUYỆN THÀNH CÔNG! Checkpoints đã lưu tại Google Drive ==="
