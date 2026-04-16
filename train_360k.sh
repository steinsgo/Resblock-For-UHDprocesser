#!/bin/bash
# 360k完整训练：从baseline出发，三阶段各120k
set -e

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/train_6d_360k.yml
LOG=$REPO/experiments/stage2_train_360k.log

echo "============================================"
echo "360k训练 (从baseline出发)"
echo "配置: $CFG"
echo "日志: $LOG"
echo "Time: $(date)"
echo "============================================"
echo ""
echo "预计时间:"
echo "  阶段1 (256px, bs=16): ~14h (120k × 0.44s)"
echo "  阶段2 (512px, bs=8):  ~22h (120k × 0.65s)"
echo "  阶段3 (1024px, bs=4): ~36h (120k × 1.08s)"
echo "  总计: ~72h"
echo ""

export PYTHONPATH=$REPO:$PYTHONPATH

python $REPO/basicsr/train_fgt.py \
    -opt $CFG \
    2>&1 | tee -a $LOG

echo ""
echo "============================================"
echo "训练完成！"
echo "日志: $LOG"
echo "模型: $REPO/experiments/uhd_processor_6d_gated_residual_360k/models/"
echo "============================================"
