#!/bin/bash
# =============================================================================
# UHD-Processor 完整训练脚本
# 训练流程：Stage 1a (分类器) → Stage 1b (VAE) → Stage 2 (统一修复)
# 数据集路径: /root/autodl-tmp/lbh/dataset
# =============================================================================

set -e  # 遇到错误立即退出

# ─────────────────────────────────────────────────────────────
# 0. 环境与路径配置
# ─────────────────────────────────────────────────────────────
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"   # /root/lbh/UHD-processer
DATASET_ROOT="/root/autodl-tmp/lbh/dataset"
WEIGHT_DIR="${REPO_ROOT}/weight/six_deg"
DATA_LIST_DIR="${REPO_ROOT}/data_list"
EXP_ROOT="${REPO_ROOT}/experiments"

# GPU 配置（单卡训练，有多卡则改 NUM_GPUS 并启用 torchrun）
NUM_GPUS=1
export CUDA_VISIBLE_DEVICES=0

# 激活正确的 conda 环境（含 basicsr / cv2 / torch）
source /root/miniconda3/etc/profile.d/conda.sh
conda activate uhd310

echo "============================================================"
echo "  UHD-Processor 训练启动"
echo "  Repo : ${REPO_ROOT}"
echo "  Data : ${DATASET_ROOT}"
echo "  GPU  : ${CUDA_VISIBLE_DEVICES}  (共 ${NUM_GPUS} 张)"
echo "============================================================"

# ─────────────────────────────────────────────────────────────
# 1. 生成 data_list 文本索引文件（如已存在则跳过）
# ─────────────────────────────────────────────────────────────
generate_filelist() {
    local src_dir="$1"
    local out_file="$2"
    local pattern="${3:-*.png *.jpg *.jpeg *.PNG *.JPG}"

    if [ -f "${out_file}" ]; then
        echo "[skip] ${out_file} 已存在"
        return
    fi
    mkdir -p "$(dirname "${out_file}")"
    find "${src_dir}" -maxdepth 1 -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \
         -o -name "*.PNG" -o -name "*.JPG" \) | sort | \
         sed "s|${src_dir}/||" > "${out_file}"
    local cnt
    cnt=$(wc -l < "${out_file}")
    echo "[OK] ${out_file}  (${cnt} 条)"
}

echo ""
echo ">>> [Step 0] 生成数据列表索引 ..."
# 噪声（去噪任务用干净图像，在 dataset 代码里动态加噪）
generate_filelist "${DATASET_ROOT}/UHD_noise/tarin" \
                  "${DATA_LIST_DIR}/noisy/denoise.txt"
# 去雨
generate_filelist "${DATASET_ROOT}/UHD_rain/train/input" \
                  "${DATA_LIST_DIR}/rainy/rainTrain.txt"
# 去雾
generate_filelist "${DATASET_ROOT}/UHD_haze/train/input" \
                  "${DATA_LIST_DIR}/hazy/hazy.txt"
# 去模糊
generate_filelist "${DATASET_ROOT}/UHD_deblur/train/input" \
                  "${DATA_LIST_DIR}/bulr/bulr.txt"
# 低光增强
generate_filelist "${DATASET_ROOT}/UHD_LL/training_set/input" \
                  "${DATA_LIST_DIR}/ll/ll.txt"
# 去雪
generate_filelist "${DATASET_ROOT}/UHD_snow/train/input" \
                  "${DATA_LIST_DIR}/snow/snow_train.txt"

# ─────────────────────────────────────────────────────────────
# 2. 生成动态训练配置（基于 train_6d.yml，替换本地路径）
# ─────────────────────────────────────────────────────────────
TRAIN_CFG="${REPO_ROOT}/weight/six_deg/train_6d_local.yml"

echo ""
echo ">>> [Step 0b] 生成本地化训练配置 -> ${TRAIN_CFG}"
cat > "${TRAIN_CFG}" << YAML
# 自动生成 - 请勿手动修改此文件
name: uhd_processor_6d_gated_residual_v2
model_type: FeMaSRModel
scale: &upscale 1
num_gpu: ${NUM_GPUS}
manual_seed: 42

datasets:
  train:
    name: General_Image_Train
    type: mutiPairedcropImageDataset
    data_file_dir: ${DATA_LIST_DIR}/
    io_backend:
      type: disk
    de_type: ['denoise_50', 'derain', 'dehaze', 'deblur', 'enhance', 'snow']
    de_type_scale: [1, 1, 1, 1, 1, 1]
    denoise_dir: ${DATASET_ROOT}/UHD_noise/tarin/
    bulr_dir: ${DATASET_ROOT}/UHD_deblur/train/
    enhance_dir: ${DATASET_ROOT}/UHD_LL/training_set/
    dehaze_dir: ${DATASET_ROOT}/UHD_haze/train/
    derain_dir: ${DATASET_ROOT}/UHD_rain/train/
    snow_dir: ${DATASET_ROOT}/UHD_snow/train/
    gt_size: 1024
    use_resize_crop: False
    use_flip: False
    use_rot: False
    use_shuffle: true
    geometric_augs: True
    batch_size_per_gpu: &bsz 16
    num_worker_per_gpu: 8
    dataset_enlarge_ratio: 1
    prefetch_mode: cpu
    num_prefetch_queue: *bsz
    iters: [60000, 60000, 60000]
    mini_batch_sizes: [16, 8, 8]

  val:
    name: LL
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_LL/testing_set/gt
    dataroot_lq: ${DATASET_ROOT}/UHD_LL/testing_set/input
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

  val_2:
    name: deblur
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_deblur/test/gt300
    dataroot_lq: ${DATASET_ROOT}/UHD_deblur/test/input300
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

  val_3:
    name: hazy
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_haze/test/gt
    dataroot_lq: ${DATASET_ROOT}/UHD_haze/test/input
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

  val_4:
    name: denoise_50
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_noise/test/
    dataroot_lq: ${DATASET_ROOT}/UHD_noise/test_noise_50/
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

  val_5:
    name: derain
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_rain/test/target
    dataroot_lq: ${DATASET_ROOT}/UHD_rain/test/input
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

  val_6:
    name: snow
    type: PairedImageDataset
    dataroot_gt: ${DATASET_ROOT}/UHD_snow/test/gt
    dataroot_lq: ${DATASET_ROOT}/UHD_snow/test/input
    gt_size: 0
    io_backend:
      type: disk
    use_resize_crop: False
    use_flip: False
    use_rot: False

network_g:
  type: dwt_aio28
  dim: 16
  dwt_dim: 3
  deg_num: 6
  n_blocks: [8, 6, 4, 2]
  rank: [8, 6, 4]
  rank_scale: [1, 0.8, 0.6, 0.8, 0.8, 1]
  ffn_scale: 2.0
  upscaling_factor: 4
  num_heads: 3
  vae_weight: ${WEIGHT_DIR}/VAE_6d.pth
  cls_weight: ${WEIGHT_DIR}/cls_6d.pth
  prompt_scale: 4
  config: ${WEIGHT_DIR}/VAE_6d.yml
  sample: True

network_d:
  type: UNetDiscriminatorSN
  num_in_ch: 3

path:
  pretrain_network_g: ${WEIGHT_DIR}/6d_UHDprocessor_baseline.pth
  param_key: params
  strict_load: false
  resume_state: ~

train:
  optim_g:
    type: AdamW
    lr: !!float 4e-4
    weight_decay: !!float 1e-3
    betas: [0.9, 0.99]

  scheduler:
    type: CosineAnnealingRestartCyclicLR
    periods: [1000, 180000]
    restart_weights: [1, 1]
    eta_mins: [0.0004, 0.00001]

  total_iter: 180000
  warmup_iter: -1

  pixel_opt:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean

  fft_opt:
    type: FFTLoss
    loss_weight: !!float 0.1

  # Gated Residual 熵正则权重（0 = 禁用）
  gate_reg_weight: !!float 0.01

val:
  val_freq: !!float 2e9
  save_img: False
  key_metric: ssim
  metrics:
    psnr:
      type: psnr
      crop_border: 4
      test_y_channel: true
    ssim:
      type: ssim
      crop_border: 4
      test_y_channel: true

logger:
  print_freq: 100
  save_checkpoint_freq: !!float 6e4
  save_latest_freq: !!float 5000
  show_tf_imgs_freq: !!float 5000
  use_tb_logger: true
  wandb:
    project: ~
    resume_id: ~

dist_params:
  backend: nccl
  port: 29500
find_unused_parameters: true
YAML

echo "[OK] 配置文件已写入: ${TRAIN_CFG}"

# ─────────────────────────────────────────────────────────────
# 3. Stage 1a：分类器预训练（已有权重则跳过）
# ─────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo ">>> [Stage 1a] 分类器预训练"
echo "============================================================"
if [ -f "${WEIGHT_DIR}/cls_6d.pth" ]; then
    echo "[skip] 分类器权重已存在: ${WEIGHT_DIR}/cls_6d.pth"
else
    echo "[run] 开始训练分类器..."
    python "${REPO_ROOT}/basicsr/train_cls.py" \
        --opt "${WEIGHT_DIR}/cls_6d.yml" \
        2>&1 | tee "${EXP_ROOT}/stage1a_cls.log"
    echo "[OK] Stage 1a 完成"
fi

# ─────────────────────────────────────────────────────────────
# 4. Stage 1b：VAE 预训练（已有权重则跳过）
# ─────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo ">>> [Stage 1b] VAE 预训练"
echo "============================================================"
if [ -f "${WEIGHT_DIR}/VAE_6d.pth" ]; then
    echo "[skip] VAE 权重已存在: ${WEIGHT_DIR}/VAE_6d.pth"
else
    echo "[run] 开始训练 VAE..."
    python "${REPO_ROOT}/basicsr/train.py" \
        --opt "${WEIGHT_DIR}/VAE_6d.yml" \
        2>&1 | tee "${EXP_ROOT}/stage1b_vae.log"
    echo "[OK] Stage 1b 完成"
fi

# ─────────────────────────────────────────────────────────────
# 5. Stage 2：统一修复训练（含 Gated Residual + PFL）
# ─────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo ">>> [Stage 2] 统一修复训练（Gated Residual + PFL）"
echo "============================================================"

mkdir -p "${EXP_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"

if [ "${NUM_GPUS}" -gt 1 ]; then
    echo "[run] 多卡训练: ${NUM_GPUS} GPUs"
    torchrun \
        --nproc_per_node="${NUM_GPUS}" \
        --master_port=29500 \
        "${REPO_ROOT}/basicsr/train_fgt.py" \
        -opt "${TRAIN_CFG}" \
        --launcher pytorch \
        2>&1 | tee "${EXP_ROOT}/stage2_train.log"
else
    echo "[run] 单卡训练"
    python "${REPO_ROOT}/basicsr/train_fgt.py" \
        -opt "${TRAIN_CFG}" \
        2>&1 | tee "${EXP_ROOT}/stage2_train.log"
fi

echo ""
echo "============================================================"
echo ">>> 训练完成！"
echo "    日志: ${EXP_ROOT}/stage2_train.log"
echo "    模型: ${EXP_ROOT}/uhd_processor_6d_gated_residual/models/"
echo "============================================================"
