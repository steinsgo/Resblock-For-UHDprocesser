#!/bin/bash
# 用原始架构（无GatedResidual）跑baseline评测
# 临时替换 dwt_aio28_arch.py → 跑inference → 换回来
set -e

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/infer_6d.yml
PTH=$REPO/weight/six_deg/6d_UHDprocessor_baseline.pth
DATASET=/root/autodl-tmp/lbh/dataset
OUT_ROOT=$REPO/results/baseline_original
LOG=$OUT_ROOT/eval_results.log
ARCH=$REPO/basicsr/archs/dwt_aio28_arch.py
ARCH_BACKUP=$REPO/basicsr/archs/dwt_aio28_arch_gated.py
ARCH_ORIG=$REPO/basicsr/archs/dwt_aio28_arch_original.py

cd $REPO
rm -rf $OUT_ROOT
mkdir -p $OUT_ROOT
exec > >(tee -a $LOG) 2>&1

echo "============================================"
echo "Baseline Original Arch Eval (无GatedResidual)"
echo "PTH: $PTH"
echo "Output: $OUT_ROOT"
echo "Time: $(date)"
echo "============================================"

# 1. 备份当前(含GatedResidual)的arch，替换为原始版本
cp $ARCH $ARCH_BACKUP
cp $ARCH_ORIG $ARCH
echo "[OK] 已替换为原始 dwt_aio28_arch.py (无GatedResidual)"

# 确保跑完后一定恢复
trap "cp $ARCH_BACKUP $ARCH; echo '[OK] 已恢复 GatedResidual 版本的 dwt_aio28_arch.py'" EXIT

# 2. 用原始 inference_base.py 跑6个任务
TASKS=(
    "LL       $DATASET/UHD_LL/testing_set/input    $DATASET/UHD_LL/testing_set/gt"
    "deblur   $DATASET/UHD_deblur/test/input300     $DATASET/UHD_deblur/test/gt300"
    "haze     $DATASET/UHD_haze/test/input          $DATASET/UHD_haze/test/gt"
    "denoise  $DATASET/UHD_noise/test_noise_50      $DATASET/UHD_noise/test"
    "derain   $DATASET/UHD_rain/test/input           $DATASET/UHD_rain/test/target"
    "snow     $DATASET/UHD_snow/test/input           $DATASET/UHD_snow/test/gt"
)

TASK_NUM=0
for task_line in "${TASKS[@]}"; do
    read -r TASK_NAME INPUT_DIR GT_DIR <<< "$task_line"
    TASK_NUM=$((TASK_NUM + 1))

    echo ""
    echo ">>> [$TASK_NUM/6] $TASK_NAME - Inference"
    python inference_base.py \
        -c $CFG \
        -w $PTH \
        -i $INPUT_DIR \
        -o $OUT_ROOT/$TASK_NAME

    echo ">>> [$TASK_NUM/6] $TASK_NAME - Metrics"
    python calculate_mean.py \
        --pred_dir $OUT_ROOT/$TASK_NAME \
        --gt_dir $GT_DIR \
        --test_y_channel --crop_border 0 --lpips
done

# 3. 单张验证 (VID_011_00181.jpg)
echo ""
echo ">>> 单张验证: VID_011_00181.jpg"
python -c "
import sys; sys.path.insert(0, '.')
import cv2
from metrics import calculate_psnr, calculate_ssim
a = cv2.imread('$OUT_ROOT/deblur/VID_011_00181.jpg')
b = cv2.imread('$DATASET/UHD_deblur/test/gt300/VID_011_00181.jpg')
print('PSNR_Y:', calculate_psnr(a, b, test_y_channel=True))
print('SSIM_Y:', calculate_ssim(a, b, test_y_channel=True))
"

echo ""
echo "============================================"
echo "全部完成！Log: $LOG"
echo "============================================"
