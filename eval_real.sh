#!/bin/bash
# Real-world场景测试（WeatherBench）
# 用法: bash eval_real.sh <pth路径> <结果输出根目录>
# 例如: bash eval_real.sh experiments/uhd_processor_6d_gated_residual_v2/models/net_g_180000.pth results/real_180k

set -e

PTH=$1
OUT_ROOT=$2

if [ -z "$PTH" ] || [ -z "$OUT_ROOT" ]; then
    echo "用法: bash eval_real.sh <pth路径> <结果输出根目录>"
    exit 1
fi

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/infer_6d.yml
DATASET=/root/autodl-tmp/lbh/dataset/real
LOG=$OUT_ROOT/eval_results.log

cd $REPO
mkdir -p $OUT_ROOT
exec > >(tee -a $LOG) 2>&1

echo "============================================"
echo "Real-World Test (WeatherBench)"
echo "PTH: $PTH"
echo "Output: $OUT_ROOT"
echo "Time: $(date)"
echo "============================================"

echo ""
echo ">>> [1/3] Haze"
python inference.py -c $CFG -w $PTH \
    --input $DATASET/haze/test/input \
    --output $OUT_ROOT/haze
python calculate_mean.py \
    --pred_dir $OUT_ROOT/haze \
    --gt_dir $DATASET/haze/test/target \
    --test_y_channel --crop_border 0 --lpips

echo ""
echo ">>> [2/3] Rain"
python inference.py -c $CFG -w $PTH \
    --input $DATASET/rain/test/input \
    --output $OUT_ROOT/rain
python calculate_mean.py \
    --pred_dir $OUT_ROOT/rain \
    --gt_dir $DATASET/rain/test/target \
    --test_y_channel --crop_border 0 --lpips

echo ""
echo ">>> [3/3] Snow"
python inference.py -c $CFG -w $PTH \
    --input $DATASET/snow/test/input \
    --output $OUT_ROOT/snow
python calculate_mean.py \
    --pred_dir $OUT_ROOT/snow \
    --gt_dir $DATASET/snow/test/target \
    --test_y_channel --crop_border 0 --lpips

echo ""
echo "============================================"
echo "全部完成！Log: $LOG"
echo "============================================"
