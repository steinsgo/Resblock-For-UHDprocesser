#!/usr/bin/env python3
"""
Figure 1-1: Motivation for GatedResidual
(a) Without GatedResidual: classifier misidentification → catastrophic failure
(b) With GatedResidual: gate α rejects bad output, preserves input
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

fig = plt.figure(figsize=(22, 11))

def rbox(ax, xy, w, h, txt, col, ec='#2C3E50', fs=22, bold=True, sub=None, sub_col='#666', lw=2):
    x, y = xy
    b = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.15",
                        facecolor=col, edgecolor=ec, lw=lw)
    ax.add_patch(b)
    wt = 'bold' if bold else 'normal'
    if sub:
        ax.text(x, y+0.35, txt, ha='center', va='center', fontsize=fs, fontweight=wt)
        ax.text(x, y-0.35, sub, ha='center', va='center', fontsize=19, color=sub_col, style='italic')
    else:
        ax.text(x, y, txt, ha='center', va='center', fontsize=fs, fontweight=wt)

def arrow(ax, s, e, c='#34495E', lw=2.5):
    ax.annotate('', xy=e, xytext=s, arrowprops=dict(arrowstyle='->', color=c, lw=lw))

# ──────── LEFT: Problem ────────
ax1 = fig.add_axes([0.02, 0.05, 0.45, 0.88])
ax1.set_xlim(0, 12); ax1.set_ylim(0, 12); ax1.axis('off')
ax1.text(6, 11.6, '(a) Without GatedResidual', ha='center', fontsize=28, fontweight='bold', color='#C0392B')

# PSNR drop arrow on the LEFT side
ax1.annotate('', xy=(0.8, 2.6), xytext=(0.8, 10.2),
             arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=4, linestyle='--'))
ax1.text(0.8, 6.4, 'PSNR\ndrop\n-11.66 dB', ha='center', fontsize=16, fontweight='bold', color='#E74C3C',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#FDEDEC', edgecolor='#E74C3C', lw=2))

# ── 4 main boxes at x=5.5 (shifted right) ──
cx = 5.5

# Input
rbox(ax1, (cx, 10.2), 4.5, 1.5, 'Hazy Input Image', '#EBF5FB', sub='[4K degraded image]')
arrow(ax1, (cx, 9.4), (cx, 8.5))

# Classifier
rbox(ax1, (cx, 7.7), 4.0, 1.5, r'Classifier $\mathcal{C}$', '#FADBD8', ec='#E74C3C', lw=2.5)

# "Denoise" wrong label
ax1.annotate('"Denoise"', xy=(cx+2.0, 7.7), xytext=(cx+4.0, 7.7),
             ha='center', fontsize=18, fontweight='bold', color='#E74C3C',
             arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=3),
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#FDEDEC', edgecolor='#E74C3C', lw=2))
ax1.text(cx+4.0, 6.4, 'Wrong!\n'' True = Dehaze', ha='center', fontsize=21, color='#E74C3C')

arrow(ax1, (cx, 6.9), (cx, 6.0))

# Network
rbox(ax1, (cx, 5.2), 4.5, 1.5, 'Restoration Network', '#D5F5E3',
     sub='wrong prompts applied', sub_col='#E74C3C')
arrow(ax1, (cx, 4.4), (cx, 3.5))

# Catastrophic output
b_out = FancyBboxPatch((cx-2.25, 1.8), 4.5, 1.6, boxstyle="round,pad=0.15",
                        facecolor='#E74C3C', edgecolor='#922B21', lw=2.5)
ax1.add_patch(b_out)
ax1.text(cx, 2.95, 'Catastrophic Output', ha='center', fontsize=23, fontweight='bold', color='white')
ax1.text(cx, 2.25, 'PSNR = 10.15 dB', ha='center', fontsize=21, fontweight='bold', color='#FADBD8')

# ──────── Divider ────────
div = fig.add_axes([0.48, 0.08, 0.01, 0.82])
div.set_xlim(0, 1); div.set_ylim(0, 1)
div.axvline(x=0.5, color='#BDC3C7', lw=2.5, ls='--')
div.axis('off')

# ──────── RIGHT: Solution ────────
ax2 = fig.add_axes([0.52, 0.05, 0.46, 0.88])
ax2.set_xlim(0, 12); ax2.set_ylim(0, 12); ax2.axis('off')
ax2.text(6, 11.6, '(b) With GatedResidual (Ours)', ha='center', fontsize=28, fontweight='bold', color='#27AE60')

# ── Main flow at x=3.5 ──
bx = 3.5

# Input
rbox(ax2, (bx, 10.2), 4.5, 1.5, 'Hazy Input Image', '#EBF5FB', sub='[same degraded image]')
arrow(ax2, (bx, 9.4), (bx, 8.5))

# Classifier (still wrong)
rbox(ax2, (bx, 7.7), 4.0, 1.5, r'Classifier $\mathcal{C}$', '#FADBD8', ec='#E74C3C', lw=1.5,
     sub='"Denoise" (still wrong)', sub_col='#999')
arrow(ax2, (bx, 6.9), (bx, 6.0))

# Network + GatedResidual
rbox(ax2, (bx, 5.2), 4.5, 1.5, 'Restoration Network', '#D5F5E3',
     sub=r'+ GatedResidual ($\alpha$-blending)', sub_col='#27AE60')

# Bypass path (x_in → GatedResidual)
ax2.plot([5.75, 6.5, 6.5, 5.75], [10.2, 10.2, 5.2, 5.2], color='#2980B9', lw=3, ls='--')
ax2.annotate('', xy=(5.75, 5.2), xytext=(6.5, 5.2),
             arrowprops=dict(arrowstyle='->', color='#2980B9', lw=3))
ax2.text(7.2, 7.7, r'$x_{\mathrm{in}}$' + '\nbypass', ha='center', fontsize=15,
         color='#2980B9', fontweight='bold')

arrow(ax2, (bx, 4.4), (bx, 3.5))

# Protected output
b_out2 = FancyBboxPatch((bx-2.25, 1.8), 4.5, 1.6, boxstyle="round,pad=0.15",
                         facecolor='#27AE60', edgecolor='#1E8449', lw=2.5)
ax2.add_patch(b_out2)
ax2.text(bx, 2.95, 'Protected Output', ha='center', fontsize=23, fontweight='bold', color='white')
ax2.text(bx, 2.25, 'PSNR = 17.89 dB (+7.74)', ha='center', fontsize=19, fontweight='bold', color='#D5F5E3')

# ── Gate mask panel: compact, right side, top-aligned with heatmap ──
gx = 9.8  # center of gate panel

# Gate box background
gate_box = FancyBboxPatch((7.8, 1.0), 4.0, 9.5, boxstyle="round,pad=0.2",
                           facecolor='#FEF9E7', edgecolor='#F39C12', lw=2)
ax2.add_patch(gate_box)

# Title
ax2.text(gx, 10.1, r'Gate Mask $\alpha$', ha='center', fontsize=20, fontweight='bold', color='#E67E22')

# Heatmap — positioned inside gate box, upper area
gate_ax = fig.add_axes([0.825, 0.52, 0.14, 0.24])
np.random.seed(42)
x_g = np.linspace(0, 4, 80); y_g = np.linspace(0, 3, 60)
X, Y = np.meshgrid(x_g, y_g)
alpha_mask = 0.12 + 0.08*np.sin(X*0.8)*np.cos(Y*0.5) + np.random.randn(60,80)*0.02
alpha_mask = np.clip(alpha_mask, 0.02, 0.3)
gate_ax.imshow(alpha_mask, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
gate_ax.set_xticks([]); gate_ax.set_yticks([])
gate_ax.set_title(r'$\alpha \approx 0.15$', fontsize=22, color='#2980B9', fontweight='bold', pad=4)

# Text below heatmap
ax2.text(gx, 5.2, '(low confidence)', ha='center', fontsize=20, color='#2980B9', fontweight='bold')
ax2.text(gx, 4.0, r'$\alpha \to 0$:', ha='center', fontsize=20, fontweight='bold', color='#555')
ax2.text(gx, 3.0, 'reject network\noutput', ha='center', fontsize=23, color='#555')
ax2.text(gx, 1.8, r'preserve original', ha='center', fontsize=23, color='#27AE60', fontweight='bold')
ax2.text(gx, 0.1, r'$x_{\mathrm{in}}$', ha='center', fontsize=23, color='#27AE60', fontweight='bold')

# Average rescue badge — below everything
ax2.text(gx, 0.3, 'Avg. Rescue  +10.13 dB', ha='center', fontsize=18, fontweight='bold', color='#27AE60',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#EAFAF1', edgecolor='#27AE60', lw=3))

D = '/root/lbh/UHD-processer/MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs'
plt.savefig(f'{D}/motivation.png', dpi=300, bbox_inches='tight', facecolor='white')
print("Done: motivation.png")
plt.close()
