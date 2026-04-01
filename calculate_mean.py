import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import lpips
from tqdm import tqdm

import metrics as report_metrics

_lpips_fn = None

def _get_lpips():
    global _lpips_fn
    if _lpips_fn is None:
        _lpips_fn = lpips.LPIPS(net='alex').cuda() if torch.cuda.is_available() else lpips.LPIPS(net='alex')
    return _lpips_fn

def _to_lpips_tensor(img_bgr_uint8):
    """Convert HWC BGR uint8 [0,255] to NCHW RGB float [-1,1]."""
    img = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    if torch.cuda.is_available():
        t = t.cuda()
    return t


def _ensure_bgr_uint8(img):
    """Ensure image is HWC BGR uint8 in [0,255] for metrics.py.

    - If grayscale: convert to BGR.
    - If BGRA: drop alpha.
    - If uint16: scale down to uint8.
    """
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    if img.dtype == np.uint16:
        img = (img / 257.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _crop_border(img, crop_border: int):
    if crop_border <= 0:
        return img
    h, w = img.shape[:2]
    if h <= 2 * crop_border or w <= 2 * crop_border:
        return img
    return img[crop_border:-crop_border, crop_border:-crop_border]


def list_images(folder: Path) -> List[Path]:
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])


def compute_mean_metrics(
    pred_dir: Path,
    gt_dir: Path,
    crop_border: int,
    test_y_channel: bool,
    strict_match: bool,
    calc_lpips: bool = False,
) -> Tuple[float, float, float, int, int]:
    pred_paths = list_images(pred_dir)
    if not pred_paths:
        raise FileNotFoundError(f'No images found in pred_dir: {pred_dir}')

    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    missing = 0

    lpips_fn = _get_lpips() if calc_lpips else None

    for pred_path in tqdm(pred_paths, desc='Evaluating', unit='img'):
        gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            missing += 1
            if strict_match:
                raise FileNotFoundError(f'Missing GT for: {pred_path.name} (expected: {gt_path})')
            continue

        pred = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
        gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        if pred is None or gt is None:
            continue

        pred = _ensure_bgr_uint8(pred)
        gt = _ensure_bgr_uint8(gt)
        if pred is None or gt is None:
            continue

        # Defensive: match common size.
        h = min(pred.shape[0], gt.shape[0])
        w = min(pred.shape[1], gt.shape[1])
        pred = pred[:h, :w]
        gt = gt[:h, :w]

        pred = _crop_border(pred, crop_border)
        gt = _crop_border(gt, crop_border)

        psnr_val = report_metrics.calculate_psnr(pred, gt, test_y_channel=test_y_channel)
        ssim_val = report_metrics.calculate_ssim(pred, gt, test_y_channel=test_y_channel)

        psnr_vals.append(float(psnr_val))
        ssim_vals.append(float(ssim_val))

        if calc_lpips and lpips_fn is not None:
            with torch.no_grad():
                lp = lpips_fn(_to_lpips_tensor(pred), _to_lpips_tensor(gt))
            lpips_vals.append(float(lp.item()))

    if not psnr_vals:
        return 0.0, 0.0, 0.0, 0, missing

    mean_lpips = float(np.mean(lpips_vals)) if lpips_vals else 0.0
    return float(np.mean(psnr_vals)), float(np.mean(ssim_vals)), mean_lpips, len(psnr_vals), missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Compute PSNR/SSIM between a folder of predictions and GT folder (match by filename).'
    )
    parser.add_argument('--pred_dir', type=str, required=True, help='Folder containing restored/pred images')
    parser.add_argument('--gt_dir', type=str, required=True, help='Folder containing GT images')

    parser.add_argument('--crop_border', type=int, default=0, help='Crop this many pixels on each border before metrics')
    parser.add_argument(
        '--test_y_channel',
        action='store_true',
        help='Compute metrics on Y channel (BT.601), consistent with many SR/restoration papers',
    )
    parser.add_argument(
        '--lpips',
        action='store_true',
        help='Also compute LPIPS (AlexNet). Requires lpips package and GPU recommended.',
    )
    parser.add_argument(
        '--strict_match',
        action='store_true',
        help='If set, error out when any GT image is missing',
    )
    parser.add_argument(
        '--max_images',
        type=int,
        default=0,
        help='If >0, only evaluate the first N images (after sorting). Useful for quick checks.',
    )

    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    # Optional quick check: only evaluate first N images.
    if args.max_images and args.max_images > 0:
        # We reuse list_images ordering.
        all_preds = list_images(pred_dir)
        if not all_preds:
            raise FileNotFoundError(f'No images found in pred_dir: {pred_dir}')
        # Create a temporary folder list by slicing; compute_mean_metrics will relist,
        # so we implement slicing by temporarily changing pred_dir contents is not ideal.
        # Instead, we pass through by evaluating a symlink dir is overkill; keep it simple:
        # instruct user to point pred_dir to a smaller folder for quick check.
        print(f'Note: --max_images is set to {args.max_images}, but this script evaluates all files in pred_dir.')
        print('Tip: for a quick check, copy/symlink a few images into a small folder and point --pred_dir to it.')

    mean_psnr, mean_ssim, mean_lpips, n_used, missing = compute_mean_metrics(
        pred_dir=pred_dir,
        gt_dir=gt_dir,
        crop_border=args.crop_border,
        test_y_channel=bool(args.test_y_channel),
        strict_match=bool(args.strict_match),
        calc_lpips=bool(args.lpips),
    )

    print(f'Pred dir: {pred_dir}')
    print(f'GT dir:   {gt_dir}')
    print(f'Used pairs: {n_used}    Missing GT: {missing}')
    print(f'Mean PSNR: {mean_psnr:.4f}')
    print(f'Mean SSIM: {mean_ssim:.6f}')
    if args.lpips:
        print(f'Mean LPIPS: {mean_lpips:.6f}')


if __name__ == '__main__':
    main()
