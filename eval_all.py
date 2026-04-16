#!/usr/bin/env python3
"""
Complete evaluation script for 360k GatedResidual model.
Computes PSNR (Y-channel), SSIM (Y-channel), LPIPS for all 6 degradation tasks.
Also saves restored images for thesis qualitative figures.
"""
import sys, os, glob, argparse, yaml, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, '/root/lbh/UHD-processer')
from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img, imwrite

_ = torch.manual_seed(123)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr


def check_image_size(x, window_size=128):
    _, _, h, w = x.size()
    mod_h = (window_size - h % window_size) % window_size
    mod_w = (window_size - w % window_size) % window_size
    return F.pad(x, (0, mod_w, 0, mod_h), 'reflect')


def psnr_y(img1, img2):
    """PSNR on Y channel (luminance)"""
    y1 = cv2.cvtColor(img1, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    y2 = cv2.cvtColor(img2, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    mse = np.mean((y1 - y2) ** 2)
    if mse == 0:
        return 100.0
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim_y(img1, img2):
    """SSIM on Y channel"""
    y1 = cv2.cvtColor(img1, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    y2 = cv2.cvtColor(img2, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return compare_ssim(y1, y2)


def add_gaussian_noise(img, sigma):
    noise = np.random.randn(*img.shape) * sigma
    noisy = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return noisy


TASKS = {
    'LL': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_LL/testing_set/input',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_LL/testing_set/gt',
        'noise': 0,
    },
    'deblur': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_deblur/test/input300',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_deblur/test/gt300',
        'noise': 0,
    },
    'haze': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_haze/test/input',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_haze/test/gt',
        'noise': 0,
    },
    'denoise': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_noise/test',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_noise/test',
        'noise': 50,
    },
    'derain': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_rain/test/input',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_rain/test/gt',
        'noise': 0,
    },
    'desnow': {
        'input': '/root/autodl-tmp/lbh/dataset/UHD_snow/test/input',
        'gt': '/root/autodl-tmp/lbh/dataset/UHD_snow/test/gt',
        'noise': 0,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-w', '--weight', type=str,
                        default='/root/lbh/UHD-processer/experiments/uhd_processor_6d_gated_residual_360k/models/net_g_360000.pth')
    parser.add_argument('-c', '--config', type=str,
                        default='/root/lbh/UHD-processer/weight/six_deg/infer_6d.yml')
    parser.add_argument('-o', '--output', type=str,
                        default='/root/autodl-tmp/lbh/eval_360k')
    parser.add_argument('--tasks', type=str, nargs='+',
                        default=['LL', 'deblur', 'haze', 'denoise', 'derain', 'desnow'],
                        help='Tasks to evaluate')
    parser.add_argument('--save_img', action='store_true', default=True,
                        help='Save restored images')
    parser.add_argument('--ablation', type=str, default='gated',
                        choices=['gated', 'residual', 'fixed05', 'none'])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    net = build_network(config['network_g']).to(device)
    ckpt = torch.load(args.weight, map_location=device)['params']
    has_gate = any(k.startswith('gate_res.') for k in ckpt.keys())
    net.load_state_dict(ckpt, strict=False)
    net.use_gate = has_gate
    net.ablation_mode = args.ablation
    net.eval()
    print(f"Model loaded: {args.weight}")
    print(f"  GatedResidual: {'ON' if has_gate else 'OFF'}, ablation: {args.ablation}")
    total_params = sum(p.numel() for p in net.parameters())
    print(f"  Total params: {total_params:,}")

    # LPIPS
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex').to(device)

    os.makedirs(args.output, exist_ok=True)

    # Results summary
    all_results = {}

    for task_name in args.tasks:
        if task_name not in TASKS:
            print(f"Unknown task: {task_name}, skipping")
            continue

        task = TASKS[task_name]
        print(f"\n{'='*60}")
        print(f"  Evaluating: {task_name}")
        print(f"{'='*60}")

        out_dir = os.path.join(args.output, task_name)
        os.makedirs(out_dir, exist_ok=True)

        # Get file list
        input_files = sorted(glob.glob(os.path.join(task['input'], '*')))
        gt_files = sorted(glob.glob(os.path.join(task['gt'], '*')))

        if task['noise'] > 0:
            # For denoise: input = gt + noise
            gt_files = input_files  # same files, noise added on-the-fly

        print(f"  Input images: {len(input_files)}")

        psnr_list, ssim_list, lpips_list = [], [], []
        pbar = tqdm(total=len(input_files), desc=task_name)

        for idx, inp_path in enumerate(input_files):
            fname = os.path.basename(inp_path)

            # Find matching GT
            if task['noise'] > 0:
                gt_img = cv2.imread(inp_path, cv2.IMREAD_UNCHANGED)
                noisy_img = add_gaussian_noise(gt_img, task['noise'])
                img_tensor = img2tensor(noisy_img).to(device) / 255.0
            else:
                img = cv2.imread(inp_path, cv2.IMREAD_UNCHANGED)
                img_tensor = img2tensor(img).to(device) / 255.0
                # Load GT
                gt_path = os.path.join(task['gt'], fname)
                if not os.path.exists(gt_path):
                    # Try matching by index
                    if idx < len(gt_files):
                        gt_path = gt_files[idx]
                    else:
                        pbar.update(1)
                        continue
                gt_img = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)

            img_tensor = img_tensor.unsqueeze(0)
            _, _, h, w = img_tensor.size()
            img_padded = check_image_size(img_tensor)

            with torch.no_grad():
                output = net(img_padded)
                if isinstance(output, (list, tuple)):
                    output = output[0]

            output = output[:, :, :h, :w]
            output_img = tensor2img(output)

            # Ensure same size
            if gt_img.shape[:2] != output_img.shape[:2]:
                gt_img = cv2.resize(gt_img, (output_img.shape[1], output_img.shape[0]))

            # Metrics
            p = psnr_y(output_img, gt_img)
            s = ssim_y(output_img, gt_img)

            # LPIPS
            out_t = img2tensor(output_img).unsqueeze(0).to(device) / 255.0
            gt_t = img2tensor(gt_img).unsqueeze(0).to(device) / 255.0
            l = lpips_fn(2 * torch.clamp(out_t, 0, 1) - 1,
                         2 * torch.clamp(gt_t, 0, 1) - 1).item()

            psnr_list.append(p)
            ssim_list.append(s)
            lpips_list.append(l)

            # Save restored image
            if args.save_img:
                imwrite(output_img, os.path.join(out_dir, fname))

            pbar.set_postfix(PSNR=f"{p:.2f}", SSIM=f"{s:.4f}", LPIPS=f"{l:.4f}")
            pbar.update(1)

        pbar.close()

        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        avg_lpips = np.mean(lpips_list)

        all_results[task_name] = {
            'PSNR': avg_psnr,
            'SSIM': avg_ssim,
            'LPIPS': avg_lpips,
            'count': len(psnr_list),
        }

        print(f"\n  {task_name} Results ({len(psnr_list)} images):")
        print(f"    PSNR:  {avg_psnr:.2f} dB")
        print(f"    SSIM:  {avg_ssim:.4f}")
        print(f"    LPIPS: {avg_lpips:.4f}")

    # Final summary
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY (360k, ablation={args.ablation})")
    print(f"{'='*60}")
    print(f"  {'Task':<10} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8} {'Count':>6}")
    print(f"  {'-'*42}")
    total_psnr, total_ssim, total_lpips, total_n = 0, 0, 0, 0
    for t in args.tasks:
        if t in all_results:
            r = all_results[t]
            print(f"  {t:<10} {r['PSNR']:>8.2f} {r['SSIM']:>8.4f} {r['LPIPS']:>8.4f} {r['count']:>6}")
            total_psnr += r['PSNR']
            total_ssim += r['SSIM']
            total_lpips += r['LPIPS']
            total_n += 1
    if total_n > 0:
        print(f"  {'-'*42}")
        print(f"  {'Average':<10} {total_psnr/total_n:>8.2f} {total_ssim/total_n:>8.4f} {total_lpips/total_n:>8.4f}")

    # Save summary to file
    summary_path = os.path.join(args.output, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Evaluation Summary\n")
        f.write(f"Weight: {args.weight}\n")
        f.write(f"Ablation: {args.ablation}\n\n")
        f.write(f"{'Task':<10} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8} {'Count':>6}\n")
        f.write(f"{'-'*42}\n")
        for t in args.tasks:
            if t in all_results:
                r = all_results[t]
                f.write(f"{t:<10} {r['PSNR']:>8.2f} {r['SSIM']:>8.4f} {r['LPIPS']:>8.4f} {r['count']:>6}\n")
        if total_n > 0:
            f.write(f"{'-'*42}\n")
            f.write(f"{'Average':<10} {total_psnr/total_n:>8.2f} {total_ssim/total_n:>8.4f} {total_lpips/total_n:>8.4f}\n")

    print(f"\n  Summary saved to: {summary_path}")
    print(f"  Restored images in: {args.output}")


if __name__ == '__main__':
    main()
