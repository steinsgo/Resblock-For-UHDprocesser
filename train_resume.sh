#!/bin/bash
# 续训脚本：从v2的180k checkpoint继续，只跑第三阶段(1024px)
# 不修改任何原有文件，使用独立的 train_6d_resume.yml
#
# 用法: bash train_resume.sh
#
# 原始180k配置备份在:
#   weight/six_deg/train_6d_local_180k_backup.yml
#   train_180k_backup.sh

set -e

REPO=/root/lbh/UHD-processer
RESUME_CFG=${REPO}/weight/six_deg/train_6d_resume.yml
LOG=${REPO}/experiments/stage3_resume_v3.log

echo "============================================"
echo "续训：从 v2 180k → v3"
echo "配置: ${RESUME_CFG}"
echo "日志: ${LOG}"
echo "Time: $(date)"
echo "============================================"

# 检查180k权重是否存在
if [ ! -f "${REPO}/experiments/uhd_processor_6d_gated_residual_v2/models/net_g_180000.pth" ]; then
    echo "[ERROR] 180k权重不存在！"
    exit 1
fi

export PYTHONPATH=${REPO}:$PYTHONPATH

python ${REPO}/basicsr/train_fgt.py \
    -opt ${RESUME_CFG} \
    2>&1 | tee ${LOG}

echo ""
echo "============================================"
echo "续训完成！"
echo "日志: ${LOG}"
echo "模型: ${REPO}/experiments/uhd_processor_6d_gated_residual_v3/models/"
echo "============================================"
