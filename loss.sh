#!/bin/bash
# 对6个任务只跑 calculate_mean
# 用法: bash loss.sh <结果输出根目录>
# 例如: bash loss.sh results/180k

set -e

OUT_ROOT=$1

if [ -z "$OUT_ROOT" ]; then
    echo "用法: bash loss.sh <结果输出根目录>"
    exit 1
fi

REPO=/root/lbh/UHD-processer
DATASET=/root/autodl-tmp/lbh/dataset
LOG=$OUT_ROOT/eval_results_crop0.log

cd $REPO

# 所有输出同时写到终端和log文件
exec > >(tee -a $LOG) 2>&1

echo "============================================"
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
    --test_y_channel --crop_border 0 --lpips

# ── Deblur ──────────────────────────────────────
echo ""
echo ">>> [2/6] Deblur"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_deblur/test/input300 \
#     --output $OUT_ROOT/deblur
python calculate_mean.py \
    --pred_dir $OUT_ROOT/deblur \
    --gt_dir $DATASET/UHD_deblur/test/gt300 \
    --test_y_channel --crop_border 0 --lpips

# ── Haze ────────────────────────────────────────
echo ""
echo ">>> [3/6] Haze"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_haze/test/input \
#     --output $OUT_ROOT/haze
python calculate_mean.py \
    --pred_dir $OUT_ROOT/haze \
    --gt_dir $DATASET/UHD_haze/test/gt \
    --test_y_channel --crop_border 0 --lpips

# ── Denoise ─────────────────────────────────────
echo ""
echo ">>> [4/6] Denoise (noise sigma=50)"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_noise/test_noise_50 \
#     --output $OUT_ROOT/denoise
python calculate_mean.py \
    --pred_dir $OUT_ROOT/denoise \
    --gt_dir $DATASET/UHD_noise/test \
    --test_y_channel --crop_border 0 --lpips

# ── Derain ──────────────────────────────────────
echo ""
echo ">>> [5/6] Derain"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_rain/test/input \
#     --output $OUT_ROOT/derain
python calculate_mean.py \
    --pred_dir $OUT_ROOT/derain \
    --gt_dir $DATASET/UHD_rain/test/target \
    --test_y_channel --crop_border 0 --lpips

# ── Snow ────────────────────────────────────────
echo ""
echo ">>> [6/6] Snow"
# python inference.py -c $CFG -w $PTH \
#     --input $DATASET/UHD_snow/test/input \
#     --output $OUT_ROOT/snow
python calculate_mean.py \
    --pred_dir $OUT_ROOT/snow \
    --gt_dir $DATASET/UHD_snow/test/gt \
    --test_y_channel --crop_border 0 --lpips

echo ""
echo "============================================"
echo "全部完成！结果在: $OUT_ROOT"
echo "============================================"
