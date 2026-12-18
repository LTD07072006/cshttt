#!/usr/bin/env bash
# Script chạy huấn luyện Causal-CircleMatch-D16 (Scenario U) FULL ~38.000 mẫu
# + Speed Perturbation (0.85x-1.15x) + Multi-SNR Noise Augmentation trên Google Colab GPU.
#
# Cách dùng trên Google Colab:
#   1. Runtime -> Change runtime type -> T4 GPU (hoặc L4 / A100)
#   2. Mount Google Drive và giải nén CircleMatch + DATA/speech_commands_v0.02 vào /content/
#   3. Chạy:  bash run_colab_causal_u.sh

set -e

echo "=== [1/4] KIỂM TRA GPU ==="
nvidia-smi

echo "=== [2/4] THIẾT LẬP THƯ MỤC LƯU KẾT QUẢ TRÊN GOOGLE DRIVE ==="
OUT_DIR="/content/drive/MyDrive/CircleMatch/causal_u_gpu"
DATA_ROOT="/content/DATA"
mkdir -p "${OUT_DIR}/checkpoints" "${OUT_DIR}/results" "${OUT_DIR}/logs"

echo "=== [3/4] KIỂM TRA THƯ VIỆN ==="
pip install -q soundfile

echo "=== [4/4] HUẤN LUYỆN CAUSAL-CIRCLEMATCH-D16 (FULL ~38k TRAIN, 50 EPOCHS, 4 THẾ HỆ ĐỆ QUY) ==="
# Nhánh A: Chế độ chuẩn ưu tiên Clean Accuracy cao nhất (~94.5% - 94.9%) + Speed Perturbation
python -u scenario_u_causal_recursive.py \
  --data-root "${DATA_ROOT}" \
  --width 16 \
  --device cuda \
  --amp \
  --num-workers 2 \
  --train-samples 0 \
  --val-samples 0 \
  --epochs-gen0 10 \
  --epochs-gen1 15 \
  --epochs-gen2 15 \
  --epochs-gen3 10 \
  --batch-size 256 \
  --speed-aug \
  --eval-robustness \
  --output "${OUT_DIR}/results/scenario_u_causal_gpu_clean_speed.json" \
  --checkpoint-out "${OUT_DIR}/checkpoints/CausalCircleMatch_D16_gpu_clean_speed.pt" \
  2>&1 | tee "${OUT_DIR}/logs/causal_u_clean_speed.log"

# Nhánh B: Chế độ đa dụng (Clean + Speed Perturbation 0.85x-1.15x + Multi-SNR Noise 20/15/10/5 dB)
echo "=== [4B/4] HUẤN LUYỆN NHÁNH B: CAUSAL-CIRCLEMATCH + SPEED & NOISE AUGMENTATION ==="
python -u scenario_u_causal_recursive.py \
  --data-root "${DATA_ROOT}" \
  --width 16 \
  --device cuda \
  --amp \
  --num-workers 2 \
  --train-samples 0 \
  --val-samples 0 \
  --epochs-gen0 10 \
  --epochs-gen1 15 \
  --epochs-gen2 15 \
  --epochs-gen3 10 \
  --batch-size 256 \
  --speed-aug \
  --noise-aug \
  --noise-prob 0.35 \
  --eval-robustness \
  --output "${OUT_DIR}/results/scenario_u_causal_gpu_speed_noise.json" \
  --checkpoint-out "${OUT_DIR}/checkpoints/CausalCircleMatch_D16_gpu_speed_noise.pt" \
  2>&1 | tee "${OUT_DIR}/logs/causal_u_speed_noise.log"

echo "=== HOÀN TẤT! Kết quả JSON & Checkpoints đã lưu tại ${OUT_DIR} ==="
