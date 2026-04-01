#!/bin/bash
# 对6个任务跑inference + calculate_mean
# 用法: bash eval_all.sh <pth路径> <结果输出根目录>
# 例如: bash eval_all.sh experiments/uhd_processor_6d_gated_residual_v2/models/net_g_180000.pth results/180k

set -e

PTH=$1
OUT_ROOT=$2

if [ -z "$PTH" ] || [ -z "$OUT_ROOT" ]; then
    echo "用法: bash eval_all.sh <pth路径> <结果输出根目录>"
    exit 1
fi

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/infer_6d.yml
DATASET=/root/autodl-tmp/lbh/dataset
LOG=$OUT_ROOT/eval_results.log

cd $REPO
mkdir -p $OUT_ROOT

# 所有输出同时写到终端和log文件
exec > >(tee -a $LOG) 2>&1

echo "============================================"
echo "PTH: $PTH"
echo "Output: $OUT_ROOT"
echo "Log: $LOG"
echo "Time: $(date)"
echo "============================================"

# ── LL ──────────────────────────────────────────
echo ""
echo ">>> [1/6] Low Light (LL)"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_LL/testing_set/input \
#     --output $OUT_ROOT/LL
python calculate_mean.py \
    --pred_dir $OUT_ROOT/LL \
    --gt_dir $DATASET/UHD_LL/testing_set/gt \
    --test_y_channel --crop_border 4 --lpips

# ── Deblur ──────────────────────────────────────
echo ""
echo ">>> [2/6] Deblur"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_deblur/test/input300 \
#     --output $OUT_ROOT/deblur
python calculate_mean.py \
    --pred_dir $OUT_ROOT/deblur \
    --gt_dir $DATASET/UHD_deblur/test/gt300 \
    --test_y_channel --crop_border 4 --lpips

# ── Haze ────────────────────────────────────────
echo ""
echo ">>> [3/6] Haze"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_haze/test/input \
#     --output $OUT_ROOT/haze
python calculate_mean.py \
    --pred_dir $OUT_ROOT/haze \
    --gt_dir $DATASET/UHD_haze/test/gt \
    --test_y_channel --crop_border 4 --lpips

# ── Denoise ─────────────────────────────────────
echo ""
echo ">>> [4/6] Denoise (noise sigma=50)"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_noise/test_noise_50 \
#     --output $OUT_ROOT/denoise
python calculate_mean.py \
    --pred_dir $OUT_ROOT/denoise \
    --gt_dir $DATASET/UHD_noise/test \
    --test_y_channel --crop_border 4 --lpips

# ── Derain ──────────────────────────────────────
echo ""
echo ">>> [5/6] Derain"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_rain/test/input \
#     --output $OUT_ROOT/derain
python calculate_mean.py \
    --pred_dir $OUT_ROOT/derain \
    --gt_dir $DATASET/UHD_rain/test/target \
    --test_y_channel --crop_border 4 --lpips

# ── Snow ────────────────────────────────────────
echo ""
echo ">>> [6/6] Snow"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_snow/test/input \
#     --output $OUT_ROOT/snow
python calculate_mean.py \
    --pred_dir $OUT_ROOT/snow \
    --gt_dir $DATASET/UHD_snow/test/gt \
    --test_y_channel --crop_border 4 --lpips

echo ""
echo "============================================"
echo "全部完成！结果在: $OUT_ROOT"
echo "============================================"
