#!/usr/bin/env python
"""
Gate Mask Visualization - 生成GatedResidual的α热力图
对6个任务各选一张代表图，输出:
  1. 原始输入图 (input)
  2. 网络恢复结果 (output)
  3. Gate mask α 热力图 (α≈1红色=信任网络, α≈0蓝色=保留输入)
  4. 三张并排拼接大图
"""
import sys, os, yaml, glob, argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img

def check_image_size(x, window_size=128):
    _, _, h, w = x.size()
    mod_pad_h = (window_size - h % window_size) % window_size
    mod_pad_w = (window_size - w % window_size) % window_size
    return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

def run_inference_with_gate(net, img_path, device):
    """推理一张图，返回output和gate_mask"""
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    img_tensor = img2tensor(img).to(device) / 255.
    img_tensor = img_tensor.unsqueeze(0)
    _, _, h, w = img_tensor.size()
    img_padded = check_image_size(img_tensor)

    with torch.no_grad():
        output = net(img_padded)
        if isinstance(output, (list, tuple)):
            output = output[0]

    output = output[:, :, :h, :w]
    output_img = tensor2img(output)

    # 获取gate_mask (α)
    gate_mask = net.gate_mask  # shape: [1, 3, H, W]
    gate_mask = gate_mask[:, :, :h, :w]
    # 取3通道均值得到单通道α map
    alpha_map = gate_mask.mean(dim=1).squeeze(0).cpu().numpy()  # [H, W]

    return img, output_img, alpha_map

def make_visualization(input_img, output_img, alpha_map, task_name, save_path):
    """生成三列并排可视化"""
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # 1. Input
    axes[0].imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Input (Degraded)', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # 2. Output
    axes[1].imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Output (Restored)', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # 3. Gate Mask Heatmap
    im = axes[2].imshow(alpha_map, cmap='RdBu_r', vmin=0, vmax=1)
    axes[2].set_title(f'Gate Mask α ({task_name})', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label('α (1=trust network, 0=preserve input)', fontsize=10)

    # 4. Gate Mask叠加在原图上
    input_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    # resize alpha_map to match input size
    alpha_resized = cv2.resize(alpha_map, (input_rgb.shape[1], input_rgb.shape[0]))
    # 创建热力图叠加
    heatmap = plt.cm.RdBu_r(alpha_resized)[:, :, :3]
    overlay = 0.5 * input_rgb + 0.5 * heatmap
    axes[3].imshow(overlay)
    axes[3].set_title('Gate Mask Overlay', fontsize=14, fontweight='bold')
    axes[3].axis('off')

    # 统计信息
    mean_alpha = alpha_map.mean()
    std_alpha = alpha_map.std()
    fig.suptitle(f'{task_name}  |  Mean α = {mean_alpha:.3f}  |  Std α = {std_alpha:.3f}',
                 fontsize=16, fontweight='bold', y=0.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f'  Saved: {save_path}  (mean α={mean_alpha:.3f}, std={std_alpha:.3f})')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-w', '--weight', type=str, required=True)
    parser.add_argument('-c', '--config', type=str, default='weight/six_deg/infer_6d.yml')
    parser.add_argument('-o', '--output', type=str, default='results/gate_vis')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = '/root/autodl-tmp/lbh/dataset'

    # 每个任务选一张代表图
    tasks = {
        'Low_Light': f'{dataset}/UHD_LL/testing_set/input',
        'Deblur':    f'{dataset}/UHD_deblur/test/input300',
        'Haze':      f'{dataset}/UHD_haze/test/input',
        'Denoise':   f'{dataset}/UHD_noise/test_noise_50',
        'Derain':    f'{dataset}/UHD_rain/test/input',
        'Snow':      f'{dataset}/UHD_snow/test/input',
    }

    # 加载模型
    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    net = build_network(config['network_g']).to(device)
    ckpt = torch.load(args.weight, map_location=device)['params']
    net.load_state_dict(ckpt, strict=False)
    net.use_gate = True
    net.ablation_mode = 'gated'
    net.eval()
    print(f'Model loaded from {args.weight}')

    os.makedirs(args.output, exist_ok=True)

    for task_name, input_dir in tasks.items():
        print(f'\n>>> {task_name}')
        # 选第3张图（避免第1张可能是极端case）
        imgs = sorted(glob.glob(os.path.join(input_dir, '*')))
        imgs = [p for p in imgs if os.path.splitext(p)[1].lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}]

        if len(imgs) < 3:
            print(f'  [SKIP] Only {len(imgs)} images')
            continue

        img_path = imgs[2]  # 取第3张
        print(f'  Image: {os.path.basename(img_path)}')

        input_img, output_img, alpha_map = run_inference_with_gate(net, img_path, device)

        save_path = os.path.join(args.output, f'gate_vis_{task_name}.png')
        make_visualization(input_img, output_img, alpha_map, task_name, save_path)

    # 生成一张汇总图（6个任务的alpha统计对比）
    print('\n>>> Generating summary statistics...')
    fig, ax = plt.subplots(figsize=(10, 5))
    stats = []
    for task_name, input_dir in tasks.items():
        imgs = sorted(glob.glob(os.path.join(input_dir, '*')))
        imgs = [p for p in imgs if os.path.splitext(p)[1].lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}]
        if len(imgs) < 5:
            continue
        # 对前5张图取平均alpha
        alphas = []
        for img_path in imgs[:5]:
            _, _, alpha_map = run_inference_with_gate(net, img_path, device)
            alphas.append(alpha_map.mean())
        stats.append((task_name, np.mean(alphas), np.std(alphas)))

    names = [s[0] for s in stats]
    means = [s[1] for s in stats]
    stds = [s[2] for s in stats]
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    bars = ax.bar(names, means, yerr=stds, color=colors[:len(names)], capsize=5, edgecolor='black', linewidth=0.8)
    ax.set_ylabel('Mean Gate α', fontsize=13)
    ax.set_title('Gate Confidence Across Degradation Types', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='α=0.5 (equal blend)')
    ax.legend(fontsize=10)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02, f'{m:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.tight_layout()
    summary_path = os.path.join(args.output, 'gate_summary.png')
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {summary_path}')
    print('\nAll done!')

if __name__ == '__main__':
    main()
