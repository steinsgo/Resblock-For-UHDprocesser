#!/bin/bash
# 消融实验：用180k的pth跑3种消融模式
# 用法: bash eval_ablation.sh

set -e

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/infer_6d.yml
PTH=$REPO/experiments/uhd_processor_6d_gated_residual_v2/models/net_g_180000.pth
DATASET=/root/autodl-tmp/lbh/dataset

cd $REPO

# 消融模式列表: residual, fixed05, none
# gated(默认)已经在 results/180k 里有了
for MODE in residual fixed05 none; do
    OUT=$REPO/results/ablation_${MODE}
    LOG=$OUT/eval_results.log
    rm -rf $OUT
    mkdir -p $OUT
    exec > >(tee -a $LOG) 2>&1

    echo "============================================"
    echo "Ablation: ${MODE}"
    echo "PTH: $PTH"
    echo "Output: $OUT"
    echo "Time: $(date)"
    echo "============================================"

    TASKS=(
        "LL       $DATASET/UHD_LL/testing_set/input    $DATASET/UHD_LL/testing_set/gt"
        "deblur   $DATASET/UHD_deblur/test/input300     $DATASET/UHD_deblur/test/gt300"
        "haze     $DATASET/UHD_haze/test/input          $DATASET/UHD_haze/test/gt"
        "denoise  $DATASET/UHD_noise/test_noise_50      $DATASET/UHD_noise/test"
        "derain   $DATASET/UHD_rain/test/input           $DATASET/UHD_rain/test/target"
        "snow     $DATASET/UHD_snow/test/input           $DATASET/UHD_snow/test/gt"
    )

    N=0
    for task_line in "${TASKS[@]}"; do
        read -r TASK_NAME INPUT_DIR GT_DIR <<< "$task_line"
        N=$((N + 1))

        echo ""
        echo ">>> [$N/6] $TASK_NAME"
        python inference.py -c $CFG -w $PTH \
            --input $INPUT_DIR \
            --output $OUT/$TASK_NAME \
            --ablation $MODE

        python calculate_mean.py \
            --pred_dir $OUT/$TASK_NAME \
            --gt_dir $GT_DIR \
            --test_y_channel --crop_border 0 --lpips
    done

    echo ""
    echo "============================================"
    echo "Ablation ${MODE} 完成！"
    echo "============================================"

    # 重置exec给下一个mode
    exec > /dev/tty 2>&1
done

echo ""
echo "全部消融完成！结果在:"
echo "  results/ablation_residual/"
echo "  results/ablation_fixed05/"
echo "  results/ablation_none/"
