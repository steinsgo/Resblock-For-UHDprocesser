#!/bin/bash
# 纯Baseline评测脚本（基于原始 inference_base.py + calculate_mean_base.py）
# 加入 LPIPS + FLOPs/Params 计算
# 用法: bash eval_baseline_clean.sh

set -e

REPO=/root/lbh/UHD-processer
CFG=$REPO/weight/six_deg/infer_6d.yml
PTH=$REPO/weight/six_deg/6d_UHDprocessor_baseline.pth
DATASET=/root/autodl-tmp/lbh/dataset
OUT_ROOT=$REPO/results/baseline_clean
LOG=$OUT_ROOT/eval_results.log

cd $REPO
rm -rf $OUT_ROOT
mkdir -p $OUT_ROOT

exec > >(tee -a $LOG) 2>&1

echo "============================================"
echo "Baseline Clean Eval"
echo "使用 inference_base.py (strict=False, 无GatedResidual干扰)"
echo "PTH: $PTH"
echo "Output: $OUT_ROOT"
echo "Time: $(date)"
echo "============================================"

# ── 计算 FLOPs / Params ────────────────────────
echo ""
echo ">>> 计算模型 FLOPs & Params"
python -c "
import sys, yaml, torch
sys.path.insert(0, '$REPO')
from basicsr.archs import build_network

with open('$CFG') as f:
    config = yaml.load(f, Loader=yaml.FullLoader)
net = build_network(config['network_g'])

# 加载baseline权重，strict=False跳过gate_res
ckpt = torch.load('$PTH', map_location='cpu')['params']
net.load_state_dict(ckpt, strict=False)
net.use_gate = False
net.eval()

# Params（只算baseline有的参数，排除gate_res）
total_params = 0
gate_params = 0
for name, p in net.named_parameters():
    if name.startswith('gate_res.'):
        gate_params += p.numel()
    else:
        total_params += p.numel()
print(f'Baseline Params: {total_params:,} ({total_params/1e6:.2f}M)')
print(f'GatedResidual Params (excluded): {gate_params:,} ({gate_params/1e6:.2f}M)')

# FLOPs
try:
    from thop import profile
    dummy = torch.randn(1, 3, 256, 256)
    flops, params = profile(net, inputs=(dummy,), verbose=False)
    print(f'FLOPs (256x256): {flops/1e9:.2f}G')
    # 按4K图(3840x2160)等比缩放
    scale = (3840*2160) / (256*256)
    print(f'FLOPs (3840x2160, estimated): {flops*scale/1e12:.2f}T')
except ImportError:
    print('[WARN] thop not installed, skipping FLOPs. Install with: pip install thop')
except Exception as e:
    print(f'[WARN] FLOPs calculation failed: {e}')
"

# ── 6个任务推理 ─────────────────────────────────
# 使用原始inference_base.py逻辑，但strict=False
TASKS=(
    "LL       $DATASET/UHD_LL/testing_set/input    $DATASET/UHD_LL/testing_set/gt"
    "deblur   $DATASET/UHD_deblur/test/input300     $DATASET/UHD_deblur/test/gt300"
    "haze     $DATASET/UHD_haze/test/input          $DATASET/UHD_haze/test/gt"
    "denoise  $DATASET/UHD_noise/test_noise_50      $DATASET/UHD_noise/test"
    "derain   $DATASET/UHD_rain/test/input           $DATASET/UHD_rain/test/target"
    "snow     $DATASET/UHD_snow/test/input           $DATASET/UHD_snow/test/gt"
)

TASK_NUM=0
TOTAL_TASKS=6
for task_line in "${TASKS[@]}"; do
    read -r TASK_NAME INPUT_DIR GT_DIR <<< "$task_line"
    TASK_NUM=$((TASK_NUM + 1))

    echo ""
    echo ">>> [$TASK_NUM/$TOTAL_TASKS] $TASK_NAME - Inference"
    python -c "
import sys, os, glob, yaml, torch, cv2, math
import torch.nn.functional as F
sys.path.insert(0, '$REPO')
from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img, imwrite

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open('$CFG') as f:
    config = yaml.load(f, Loader=yaml.FullLoader)
net = build_network(config['network_g']).to(device)
ckpt = torch.load('$PTH', map_location=device)['params']
net.load_state_dict(ckpt, strict=False)
net.use_gate = False
net.eval()

def check_image_size(x, window_size=128):
    _, _, h, w = x.size()
    mod_pad_h = (window_size - h % window_size) % window_size
    mod_pad_w = (window_size - w % window_size) % window_size
    return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

input_dir = '$INPUT_DIR'
output_dir = '$OUT_ROOT/$TASK_NAME'
os.makedirs(output_dir, exist_ok=True)

paths = sorted(glob.glob(os.path.join(input_dir, '*')))
paths = [p for p in paths if os.path.splitext(p)[1].lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.JPG'}]
print(f'Processing {len(paths)} images...')

for i, path in enumerate(paths):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    img_tensor = img2tensor(img).to(device) / 255.
    img_tensor = img_tensor.unsqueeze(0)
    b, c, h, w = img_tensor.size()
    img_tensor = check_image_size(img_tensor)
    with torch.no_grad():
        output = net(img_tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]
    output = output[:, :, :h, :w]
    output_img = tensor2img(output)
    imwrite(output_img, os.path.join(output_dir, os.path.basename(path)))
    if (i+1) % 50 == 0 or (i+1) == len(paths):
        print(f'  {i+1}/{len(paths)}')
print('Done.')
"

    echo ">>> [$TASK_NUM/$TOTAL_TASKS] $TASK_NAME - Metrics (PSNR/SSIM/LPIPS)"
    python calculate_mean.py \
        --pred_dir $OUT_ROOT/$TASK_NAME \
        --gt_dir $GT_DIR \
        --test_y_channel --crop_border 4 --lpips
done

echo ""
echo "============================================"
echo "全部完成！"
echo "Log: $LOG"
echo "Results: $OUT_ROOT"
echo "============================================"
