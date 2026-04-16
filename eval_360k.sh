#!/bin/bash
# Eval script for 360k GatedResidual model on all 6 degradation tasks
# Uses inference.py with PSNR/SSIM/LPIPS metrics

WEIGHT="/root/lbh/UHD-processer/experiments/uhd_processor_6d_gated_residual_360k/models/net_g_360000.pth"
CONFIG="/root/lbh/UHD-processer/weight/six_deg/infer_6d.yml"
BASE_OUTPUT="/root/autodl-tmp/lbh/eval_360k"
SCRIPT="/root/lbh/UHD-processer/inference.py"

mkdir -p "$BASE_OUTPUT"

# Define tasks: name, input_path, gt_path, add_gaussian_flag
declare -A TASKS_INPUT TASKS_GT TASKS_GAUSS

TASKS_INPUT[LL]="/root/autodl-tmp/lbh/dataset/UHD_LL/testing_set/input"
TASKS_GT[LL]="/root/autodl-tmp/lbh/dataset/UHD_LL/testing_set/gt"
TASKS_GAUSS[LL]=0

TASKS_INPUT[deblur]="/root/autodl-tmp/lbh/dataset/UHD_deblur/test/input300"
TASKS_GT[deblur]="/root/autodl-tmp/lbh/dataset/UHD_deblur/test/gt300"
TASKS_GAUSS[deblur]=0

TASKS_INPUT[haze]="/root/autodl-tmp/lbh/dataset/UHD_haze/test/input"
TASKS_GT[haze]="/root/autodl-tmp/lbh/dataset/UHD_haze/test/gt"
TASKS_GAUSS[haze]=0

TASKS_INPUT[denoise]="/root/autodl-tmp/lbh/dataset/UHD_noise/test"
TASKS_GT[denoise]="/root/autodl-tmp/lbh/dataset/UHD_noise/test"
TASKS_GAUSS[denoise]=50

TASKS_INPUT[derain]="/root/autodl-tmp/lbh/dataset/UHD_rain/test/input"
TASKS_GT[derain]="/root/autodl-tmp/lbh/dataset/UHD_rain/test/gt"
TASKS_GAUSS[derain]=0

TASKS_INPUT[desnow]="/root/autodl-tmp/lbh/dataset/UHD_snow/test/input"
TASKS_GT[desnow]="/root/autodl-tmp/lbh/dataset/UHD_snow/test/gt"
TASKS_GAUSS[desnow]=0

for task in LL deblur haze denoise derain desnow; do
    echo ""
    echo "============================================"
    echo "  Evaluating: $task"
    echo "============================================"

    OUTPUT_DIR="${BASE_OUTPUT}/${task}"
    mkdir -p "$OUTPUT_DIR"

    GAUSS_FLAG=""
    if [ "${TASKS_GAUSS[$task]}" -gt 0 ]; then
        GAUSS_FLAG="--add_gaussian ${TASKS_GAUSS[$task]}"
    fi

    cd /root/lbh/UHD-processer
    python inference.py \
        -i "${TASKS_INPUT[$task]}" \
        -g "${TASKS_GT[$task]}" \
        -w "$WEIGHT" \
        -c "$CONFIG" \
        -o "$OUTPUT_DIR" \
        --ablation gated \
        $GAUSS_FLAG \
        2>&1 | tee "${OUTPUT_DIR}/eval_log.txt"

    echo "  Done: $task -> $OUTPUT_DIR"
done

echo ""
echo "============================================"
echo "  All evaluations complete!"
echo "  Results in: $BASE_OUTPUT"
echo "============================================"
