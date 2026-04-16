#!/bin/bash
# 纯baseline推理+指标计算（强制禁用GatedResidual）
# 用法: bash eval_baseline.sh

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
echo "Baseline Clean Eval (GatedResidual forcibly removed)"
echo "PTH: $PTH"
echo "Output: $OUT_ROOT"
echo "Time: $(date)"
echo "============================================"

# 用python -c 来跑inference，加载后直接删掉gate_res模块
INFER_SCRIPT='
import sys, os, glob, yaml, torch, cv2, numpy as np
sys.path.insert(0, "'$REPO'")
from basicsr.archs import build_network

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("'$CFG'") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

net = build_network(config["network_g"]).to(device)
ckpt = torch.load("'$PTH'", map_location=device)["params"]
# 用strict=False加载，忽略gate_res缺失
net.load_state_dict(ckpt, strict=False)
# 强制禁用gate
net.use_gate = False
net.eval()
print(f"Model loaded, use_gate={net.use_gate}")

def infer_folder(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    exts = {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".JPG"}
    paths = sorted([p for p in glob.glob(os.path.join(input_dir,"*")) if os.path.splitext(p)[1] in exts])
    print(f"Input: {input_dir}, {len(paths)} images")
    for i, p in enumerate(paths):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        img_t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2,0,1)).float().div(255.).unsqueeze(0).to(device)
        # pad to multiple of 64
        _,_,h,w = img_t.shape
        ph = (64 - h % 64) % 64
        pw = (64 - w % 64) % 64
        if ph or pw:
            img_t = torch.nn.functional.pad(img_t, (0,pw,0,ph), mode="reflect")
        with torch.no_grad():
            out = net(img_t)
            if isinstance(out, (tuple, list)):
                out = out[0]
        out = out[:,:,:h,:w]
        out = out.squeeze(0).clamp(0,1).mul(255).byte().cpu().numpy()
        out = cv2.cvtColor(out.transpose(1,2,0), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_dir, os.path.basename(p)), out)
        if (i+1) % 50 == 0:
            print(f"  {i+1}/{len(paths)}")
    print(f"  Done: {len(paths)} images -> {output_dir}")

tasks = [
    ("LL",     "'$DATASET'/UHD_LL/testing_set/input"),
    ("deblur", "'$DATASET'/UHD_deblur/test/input300"),
    ("haze",   "'$DATASET'/UHD_haze/test/input"),
    ("denoise","'$DATASET'/UHD_noise/test_noise_50"),
    ("derain", "'$DATASET'/UHD_rain/test/input"),
    ("snow",   "'$DATASET'/UHD_snow/test/input"),
]

for name, inp in tasks:
    print(f"\n>>> Inference: {name}")
    infer_folder(inp, "'$OUT_ROOT'/" + name)

print("\nAll inference done.")
'

echo ">>> Running inference..."
python -c "$INFER_SCRIPT"

echo ""
echo ">>> [1/6] Low Light (LL)"
python calculate_mean.py --pred_dir $OUT_ROOT/LL --gt_dir $DATASET/UHD_LL/testing_set/gt --test_y_channel --crop_border 4 --lpips

echo ""
echo ">>> [2/6] Deblur"
python calculate_mean.py --pred_dir $OUT_ROOT/deblur --gt_dir $DATASET/UHD_deblur/test/gt300 --test_y_channel --crop_border 4 --lpips

echo ""
echo ">>> [3/6] Haze"
python calculate_mean.py --pred_dir $OUT_ROOT/haze --gt_dir $DATASET/UHD_haze/test/gt --test_y_channel --crop_border 4 --lpips

echo ""
echo ">>> [4/6] Denoise"
python calculate_mean.py --pred_dir $OUT_ROOT/denoise --gt_dir $DATASET/UHD_noise/test --test_y_channel --crop_border 4 --lpips

echo ""
echo ">>> [5/6] Derain"
python calculate_mean.py --pred_dir $OUT_ROOT/derain --gt_dir $DATASET/UHD_rain/test/target --test_y_channel --crop_border 4 --lpips

echo ""
echo ">>> [6/6] Snow"
python calculate_mean.py --pred_dir $OUT_ROOT/snow --gt_dir $DATASET/UHD_snow/test/gt --test_y_channel --crop_border 4 --lpips

echo ""
echo "============================================"
echo "全部完成！Log: $LOG"
echo "============================================"
