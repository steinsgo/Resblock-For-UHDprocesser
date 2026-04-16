#!/usr/bin/env python
"""
导师Demo：展示模型自动识别退化类型 + GatedResidual自适应恢复
输入任意一张图，模型自动判断退化类型并修复，输出：
  1. 退化分类概率分布（柱状图）
  2. 修复前后对比
  3. Gate Mask α 热力图（GatedResidual置信度）
"""
import sys, os, yaml, argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img


DEG_NAMES = ['Denoise', 'Derain', 'Dehaze', 'Deblur', 'Low-Light', 'Desnow', 'Clean']


def check_image_size(x, window_size=128):
    _, _, h, w = x.size()
    mod_h = (window_size - h % window_size) % window_size
    mod_w = (window_size - w % window_size) % window_size
    return F.pad(x, (0, mod_w, 0, mod_h), 'reflect')


def load_model(weight_path, config_path, device):
    with open(config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    net = build_network(config['network_g']).to(device)
    ckpt = torch.load(weight_path, map_location=device)['params']
    net.load_state_dict(ckpt, strict=False)
    net.use_gate = True
    net.ablation_mode = 'gated'
    net.eval()
    return net


def infer_single(net, img_path, device):
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    img_tensor = img2tensor(img).to(device) / 255.
    img_tensor = img_tensor.unsqueeze(0)
    _, _, h, w = img_tensor.size()
    img_padded = check_image_size(img_tensor)

    with torch.no_grad():
        # 获取分类器输出
        cls_probs = net.cls(img_padded)  # [1, 7] softmax
        cls_probs_np = cls_probs.squeeze(0).cpu().numpy()

        # 完整forward
        output = net(img_padded)
        if isinstance(output, (list, tuple)):
            output = output[0]

    output = output[:, :, :h, :w]
    output_img = tensor2img(output)

    # Gate mask
    gate_mask = net.gate_mask[:, :, :h, :w]
    alpha_map = gate_mask.mean(dim=1).squeeze(0).cpu().numpy()

    return img, output_img, cls_probs_np, alpha_map


def make_demo_figure(input_img, output_img, cls_probs, alpha_map, img_name, save_path):
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)

    # ── 上排：输入 / 输出 / Gate Mask ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
    ax1.set_title('Input (Unknown Degradation)', fontsize=13, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    ax2.set_title('Output (Auto-Restored)', fontsize=13, fontweight='bold')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    im = ax3.imshow(alpha_map, cmap='RdBu_r', vmin=0, vmax=1)
    ax3.set_title(f'Gate Mask α (mean={alpha_map.mean():.3f})', fontsize=13, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    # ── 下排左：分类概率柱状图 ──
    ax4 = fig.add_subplot(gs[1, 0])
    colors = ['#e74c3c' if i == np.argmax(cls_probs) else '#bdc3c7' for i in range(len(DEG_NAMES))]
    bars = ax4.barh(DEG_NAMES, cls_probs, color=colors, edgecolor='black', linewidth=0.5)
    ax4.set_xlim(0, 1)
    ax4.set_xlabel('Probability', fontsize=11)
    ax4.set_title('Auto Classification', fontsize=13, fontweight='bold')
    for bar, prob in zip(bars, cls_probs):
        if prob > 0.01:
            ax4.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                     f'{prob:.3f}', va='center', fontsize=10)
    predicted = DEG_NAMES[np.argmax(cls_probs)]
    confidence = cls_probs[np.argmax(cls_probs)]
    ax4.text(0.5, -0.15, f'Predicted: {predicted} ({confidence:.1%})',
             transform=ax4.transAxes, ha='center', fontsize=12, fontweight='bold',
             color='#e74c3c')

    # ── 下排中+右：Gate Mask叠加 + 说明文字 ──
    ax5 = fig.add_subplot(gs[1, 1])
    input_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    alpha_resized = cv2.resize(alpha_map, (input_rgb.shape[1], input_rgb.shape[0]))
    heatmap = plt.cm.RdBu_r(alpha_resized)[:, :, :3]
    overlay = 0.5 * input_rgb + 0.5 * heatmap
    ax5.imshow(overlay)
    ax5.set_title('Gate Mask Overlay on Input', fontsize=13, fontweight='bold')
    ax5.axis('off')

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    explanation = (
        f"Pipeline Explanation\n"
        f"{'='*35}\n\n"
        f"1. Classifier auto-detects:\n"
        f"   → {predicted} ({confidence:.1%})\n\n"
        f"2. Network restores the image\n"
        f"   using task-specific prompts\n\n"
        f"3. GatedResidual decides per-pixel:\n"
        f"   → mean α = {alpha_map.mean():.3f}\n"
        f"   → α≈1 (red): trust network\n"
        f"   → α≈0 (blue): preserve input\n\n"
        f"If classifier is wrong,\n"
        f"gate α→0 prevents catastrophic\n"
        f"failure (safety mechanism)"
    )
    ax6.text(0.05, 0.95, explanation, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    fig.suptitle(f'Auto-Degradation Recognition & Adaptive Restoration Demo\n'
                 f'Input: {img_name}', fontsize=15, fontweight='bold')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Demo: auto-detect degradation & restore')
    parser.add_argument('-w', '--weight', type=str, required=True, help='Model weight path')
    parser.add_argument('-c', '--config', type=str, default='weight/six_deg/infer_6d.yml')
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Input image path or folder')
    parser.add_argument('-o', '--output', type=str, default='results/demo')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_model(args.weight, args.config, device)
    os.makedirs(args.output, exist_ok=True)

    # 支持单张或文件夹
    if os.path.isfile(args.input):
        paths = [args.input]
    else:
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.JPG'}
        paths = sorted([os.path.join(args.input, f) for f in os.listdir(args.input)
                        if os.path.splitext(f)[1] in exts])

    print(f'Processing {len(paths)} images...')
    for path in paths:
        img_name = os.path.basename(path)
        print(f'\n>>> {img_name}')
        input_img, output_img, cls_probs, alpha_map = infer_single(net, path, device)

        # 打印分类结果
        top_idx = np.argmax(cls_probs)
        print(f'  Classification: {DEG_NAMES[top_idx]} ({cls_probs[top_idx]:.1%})')
        print(f'  Gate α: mean={alpha_map.mean():.3f}, std={alpha_map.std():.3f}')

        # 保存demo图
        save_path = os.path.join(args.output, f'demo_{os.path.splitext(img_name)[0]}.png')
        make_demo_figure(input_img, output_img, cls_probs, alpha_map, img_name, save_path)

        # 同时保存修复结果
        cv2.imwrite(os.path.join(args.output, f'restored_{img_name}'), output_img)

    print(f'\nAll done! Results in: {args.output}')


if __name__ == '__main__':
    main()
