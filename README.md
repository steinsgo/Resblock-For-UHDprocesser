# GatedResidual: Confidence-Aware Output Blending for All-in-One UHD Image Restoration

> Final Year Project, Macau University of Science and Technology, 2026
> Author: Benhuang Liu | Supervisor: Prof. Nanan Li

This repository contains the implementation of **GatedResidual**, a lightweight plug-and-play module that adds robustness to classifier-conditioned all-in-one UHD image restoration systems. It is built on top of the [UHD-Processor (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_UHD-processer_Unified_UHD_Image_Restoration_with_Progressive_Frequency_Learning_and_CVPR_2025_paper.pdf) baseline.

---

## Motivation

All-in-one restoration frameworks use an internal degradation classifier to select the appropriate restoration strategy. When the classifier misidentifies the corruption type, the network applies the wrong strategy — producing output worse than the original degraded image. We call this **catastrophic output collapse**.

GatedResidual addresses this by treating the network output and the original input as two complementary experts, and learning a per-pixel spatial gate to mix them based on confidence.

![Motivation](MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs/motivation.png)

---

## Method

### GatedResidual Module

Given the network output $x_\text{net}$ and the original input $x_\text{in}$, the module predicts a per-pixel confidence mask $\alpha \in (0,1)$ and blends:

$$\hat{y} = \alpha \odot x_\text{net} + (1 - \alpha) \odot x_\text{in}$$

The gate network is a shallow 3-layer CNN (Conv3×3 → GELU → Conv3×3 → GELU → Conv1×1 → Sigmoid) with only **11,107 parameters** (0.6% overhead). It is initialized conservatively (bias = −2, so $\alpha \approx 0.12$ at start) and learns to trust the network progressively.

A **binary entropy regularization loss** encourages decisive near-binary gate values:

$$\mathcal{L}_\text{gate} = -\frac{1}{N}\sum_i \left[\alpha_i \log \alpha_i + (1-\alpha_i)\log(1-\alpha_i)\right]$$

![Module Architecture](MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs/gated_residual_module.png)

### Integration into UHD-Processor

GatedResidual is appended after the VAE decoder output of UHD-Processor, which uses progressive frequency learning (PFL) via discrete wavelet transforms across 3 resolution stages.

![Pipeline](MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs/pipeline_overview.png)

---

## Results

### Comparison with State-of-the-Art (6-degradation UHD benchmarks)

| Method | FS (4K) | Params | FLOPs | Avg PSNR | Avg SSIM |
|--------|---------|--------|-------|----------|----------|
| PromptIR | ✗ | 33.0M | 158G | 25.74 | 0.886 |
| Histoformer | ✗ | 16.6M | 91G | 26.59 | 0.898 |
| UHD-Processor (Baseline) | ✓ | 1.6M | 4G | **28.67** | **0.915** |
| **Ours + GatedResidual** | ✓ | 1.72M | ~4G | 28.25 | 0.910 |

FS = Full-size 4K inference supported.

### Robustness Under Misclassification

| Scenario | Correct PSNR | No Gate | +GatedResidual | Recovery |
|----------|-------------|---------|----------------|----------|
| Haze → Denoise | 22.13 | 10.15 | 20.44 | +10.29 dB |
| Snow → Low-light | 31.16 | 10.39 | 31.18 | +20.79 dB |
| Derain → Deblur | 29.25 | 12.35 | 23.47 | +11.12 dB |
| **Average** | **28.26** | **15.55** | **25.68** | **+10.13 dB** |

### Gate Mask Visualization

The gate learns semantically meaningful spatial patterns without direct supervision:

![Gate Summary](MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs/gate_summary.png)
![Gate Haze](MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs/gate_vis_Haze.png)

---

## Datasets

Six UHD paired degradation benchmarks (3840×2160):

| Task | Dataset | Train | Test |
|------|---------|-------|------|
| Low-light | UHD-LL | 2,000 | 150 |
| Deblur | UHD-Blur | 2,160 | 300 |
| Dehaze | UHD-Haze | 2,519 | 231 |
| Denoise (σ=50) | UHD-Noise | 2,200 | 500 |
| Derain | UHD-Rain | 2,200 | 500 |
| Desnow | UHD-Snow | 2,200 | 200 |

Download links (from original UHD-Processor repo):
[UHD-Blur](https://drive.google.com/file/d/1-RCHHPMh95Pnm0Wj773QvKpNm9WoZV9l/view?usp=sharing) · [UHD-Haze](https://drive.google.com/file/d/10dFZZMep3k2p3r8houGkKevTw3XaVrtq/view?usp=sharing) · [UHD-LL](https://drive.google.com/file/d/1O31UC6MJ3pHOIPLzXlqHqvcIwgfy18_f/view?usp=sharing) · [UHD-Rain](https://drive.google.com/file/d/1jkBnyVKND-f5WZ4mn8c7tnKPekB2qsxJ/view?usp=sharing) · [UHD-Snow](https://drive.google.com/file/d/1rsn-S5EDKo5yw-wlxCjrudx7ih056Ro8/view?usp=sharing) · [UHD-Noise](https://drive.google.com/file/d/1Ar8QYk2SNJi30RGCN5h-P_4cEytZ4fjD/view?usp=sharing)

---

## Installation

```bash
git clone https://github.com/steinsgo/Resblock-For-UHDprocesser.git
cd Resblock-For-UHDprocesser

conda create -n uhd_gate python=3.8 -y
conda activate uhd_gate

pip install -r Requirement.txt
```

---

## Usage

### Training

Fine-tune from the UHD-Processor baseline with GatedResidual:

```bash
# 360k iterations, 3-stage progressive frequency learning
bash train_360k.sh
# or directly:
python basicsr/train_fgt.py -opt weight/six_deg/train_6d.yml
```

Training config: `weight/six_deg/train_6d.yml`
- AdamW, lr=4e-4, weight_decay=1e-3, cosine annealing to 1e-7
- Batch sizes: 16 / 8 / 4 for 256→512→1024 px stages
- Gate entropy loss weight: λ=0.01

### Inference

```bash
python inference.py \
  --input_dir /path/to/degraded \
  --output_dir /path/to/output \
  --model_path /path/to/checkpoint.pth
```

### Evaluation

```bash
# Evaluate all 6 tasks
bash eval_all.sh

# Robustness test (deliberate misclassification)
python robustness_test.py

# Gate mask visualization
python visualize_gate.py
```

---

## Repository Structure

```
├── basicsr/
│   ├── archs/
│   │   ├── dwt_aio28_arch_gated.py   # GatedResidual + main model
│   │   └── dwt_aio28_arch.py         # original baseline arch
│   ├── models/dwt_model.py           # training loop with gate entropy loss
│   └── train_fgt.py                  # training entry point
├── MUST-FYP-Thesis-Latex-Template/   # full thesis LaTeX source
├── data_list/                        # dataset file lists
├── eval_*.sh                         # evaluation scripts
├── robustness_test.py                # misclassification robustness test
├── visualize_gate.py                 # gate mask visualization
└── weight/                           # training configs (no weights included)
```

---

## Acknowledgements

This work builds upon [UHD-Processor (CVPR 2025)](https://github.com/lyd-2022/UHD-processer) by Liu et al. The baseline architecture, datasets, and pre-trained weights are from the original authors.

```bibtex
@InProceedings{Liu_2025_CVPR,
    author    = {Liu, Yidi and Li, Dong and Fu, Xueyang and Lu, Xin and Huang, Jie and Zha, Zheng-Jun},
    title     = {UHD-processer: Unified UHD Image Restoration with Progressive Frequency Learning and Degradation-aware Prompts},
    booktitle = {CVPR},
    year      = {2025},
    pages     = {23121-23130}
}
```
