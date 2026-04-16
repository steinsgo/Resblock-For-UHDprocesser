#!/usr/bin/env python
"""
Robustness Analysis: 故意错误分类，测试GatedResidual的补救能力
配对: haze↔denoise, snow↔LL, rain↔deblur
"""
import sys, os, yaml, torch, cv2, glob
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img
from metrics import calculate_psnr, calculate_ssim

DEG_NAMES = ['Denoise', 'Derain', 'Dehaze', 'Deblur', 'Low-Light', 'Desnow', 'Clean']
# 索引:      0          1         2         3         4           5         6

DATASET = '/root/autodl-tmp/lbh/dataset'

# 配对: (真实任务名, lq路径, gt路径, 正确cls索引, 错误cls索引, 错误任务名)
PAIRS = [
    ('Haze',    f'{DATASET}/UHD_haze/test/input',       f'{DATASET}/UHD_haze/test/gt',        2, 0, 'Denoise'),
    ('Denoise', f'{DATASET}/UHD_noise/test_noise_50',   f'{DATASET}/UHD_noise/test',          0, 2, 'Haze'),
    ('Snow',    f'{DATASET}/UHD_snow/test/input',       f'{DATASET}/UHD_snow/test/gt',        5, 4, 'Low-Light'),
    ('LL',      f'{DATASET}/UHD_LL/testing_set/input',  f'{DATASET}/UHD_LL/testing_set/gt',   4, 5, 'Snow'),
    ('Derain',  f'{DATASET}/UHD_rain/test/input',       f'{DATASET}/UHD_rain/test/target',    1, 3, 'Deblur'),
    ('Deblur',  f'{DATASET}/UHD_deblur/test/input300',  f'{DATASET}/UHD_deblur/test/gt300',   3, 1, 'Derain'),
]


def check_image_size(x, window_size=128):
    _, _, h, w = x.size()
    return F.pad(x, (0, (window_size - w % window_size) % window_size,
                      0, (window_size - h % window_size) % window_size), 'reflect')


def eval_one_image(net, img_path, gt_path, wrong_cls_idx, device):
    img = cv2.imread(img_path)
    gt = cv2.imread(gt_path)
    if img is None or gt is None:
        return None

    img_t = (img2tensor(img).to(device) / 255.).unsqueeze(0)
    h, w = img_t.shape[2], img_t.shape[3]
    img_padded = check_image_size(img_t)

    original_cls = net.cls.forward

    # 1. 正确分类
    with torch.no_grad():
        out1 = net(img_padded)
        if isinstance(out1, (list, tuple)): out1 = out1[0]
    alpha1 = net.gate_mask[:, :, :h, :w].mean(dim=1).squeeze(0).cpu().numpy().mean()
    out1_img = tensor2img(out1[:, :, :h, :w])
    psnr1 = calculate_psnr(out1_img, gt[:h, :w], test_y_channel=True)

    # Hook: 强制错误分类
    def fake_cls(x):
        fake = torch.zeros(x.shape[0], 7).to(x.device)
        fake[:, wrong_cls_idx] = 1.0
        return fake
    net.cls.forward = fake_cls

    # 2. 错误分类 + Gate
    net.ablation_mode = 'gated'
    with torch.no_grad():
        out2 = net(img_padded)
        if isinstance(out2, (list, tuple)): out2 = out2[0]
    alpha2 = net.gate_mask[:, :, :h, :w].mean(dim=1).squeeze(0).cpu().numpy().mean()
    out2_img = tensor2img(out2[:, :, :h, :w])
    psnr2 = calculate_psnr(out2_img, gt[:h, :w], test_y_channel=True)

    # 3. 错误分类 + 无Gate
    net.ablation_mode = 'none'
    with torch.no_grad():
        out3 = net(img_padded)
        if isinstance(out3, (list, tuple)): out3 = out3[0]
    out3_img = tensor2img(out3[:, :, :h, :w])
    psnr3 = calculate_psnr(out3_img, gt[:h, :w], test_y_channel=True)

    # 恢复
    net.cls.forward = original_cls
    net.ablation_mode = 'gated'

    return psnr1, psnr2, psnr3, alpha1, alpha2


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with open('weight/six_deg/infer_6d.yml') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    net = build_network(config['network_g']).to(device)
    ckpt = torch.load('experiments/uhd_processor_6d_gated_residual_v2/models/net_g_180000.pth',
                       map_location=device)['params']
    net.load_state_dict(ckpt, strict=False)
    net.use_gate = True
    net.ablation_mode = 'gated'
    net.eval()

    # 用完整测试集
    N_SAMPLES = None  # None = 全量

    print('=' * 75)
    print('Robustness Analysis: Misclassification Recovery by GatedResidual')
    print('=' * 75)
    print(f'{"Task":<10} {"Wrong→":<10} {"Correct":>8} {"+Gate":>8} {"NoGate":>8} {"Rescue":>8} {"α_ok":>6} {"α_bad":>6}')
    print('-' * 75)

    all_rescue = []

    for real_task, lq_dir, gt_dir, correct_idx, wrong_idx, wrong_name in PAIRS:
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.JPG'}
        lq_files = sorted([f for f in os.listdir(lq_dir) if os.path.splitext(f)[1] in exts])
        if N_SAMPLES:
            lq_files = lq_files[:N_SAMPLES]

        psnr_correct, psnr_gate, psnr_nogate = [], [], []
        alpha_ok, alpha_bad = [], []

        for fname in tqdm(lq_files, desc=f'{real_task}→{wrong_name}', leave=False):
            lq_path = os.path.join(lq_dir, fname)
            gt_path = os.path.join(gt_dir, fname)
            if not os.path.exists(gt_path):
                continue
            result = eval_one_image(net, lq_path, gt_path, wrong_idx, device)
            if result is None:
                continue
            p1, p2, p3, a1, a2 = result
            psnr_correct.append(p1)
            psnr_gate.append(p2)
            psnr_nogate.append(p3)
            alpha_ok.append(a1)
            alpha_bad.append(a2)

        if not psnr_correct:
            continue

        mc = np.mean(psnr_correct)
        mg = np.mean(psnr_gate)
        mn = np.mean(psnr_nogate)
        rescue = mg - mn
        all_rescue.append(rescue)

        print(f'{real_task:<10} {wrong_name:<10} {mc:>8.2f} {mg:>8.2f} {mn:>8.2f} {rescue:>+8.2f} {np.mean(alpha_ok):>6.3f} {np.mean(alpha_bad):>6.3f}')

    print('-' * 75)
    print(f'{"Average":<10} {"":>10} {"":>8} {"":>8} {"":>8} {np.mean(all_rescue):>+8.2f}')
    print('=' * 75)
    print()
    print('Correct = 正确分类下的PSNR')
    print('+Gate   = 错误分类 + GatedResidual的PSNR')
    print('NoGate  = 错误分类 + 无Gate的PSNR (坍缩)')
    print('Rescue  = Gate补救的dB数 (+Gate - NoGate)')
    print('α_ok    = 正确分类下的平均Gate α')
    print('α_bad   = 错误分类下的平均Gate α')


if __name__ == '__main__':
    main()
