#!/usr/bin/env python3
"""
Figure 3-2: GatedResidual Module — v7  HORIZONTAL
Fixes: bigger small text, labels not blocking arrows, ŷ fully visible
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

fig, ax = plt.subplots(1, 1, figsize=(30, 12))
ax.set_xlim(-1.5, 30.5)
ax.set_ylim(-2.5, 10.5)
ax.set_aspect('equal')
ax.axis('off')

C_IN='#D6EAF8'; C_CV='#D5F5E3'; C_AC='#FDEBD0'; C_GT='#E8F8F5'
C_OP='#FADBD8'; C_CT='#FEF9E7'; C_SB='#EBF5FB'; C_OUT='#FADBD8'
BK='#2C3E50'; BL='#2980B9'; RD='#E74C3C'; TL='#1ABC9C'

def box(x,y,w,h,t1,t2=None,fc='white',ec=BK,lw=1.5,fs=18,fs2=15):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.15",
                                fc=fc,ec=ec,lw=lw,zorder=3))
    if t2:
        ax.text(x+w/2,y+h/2+0.32,t1,ha='center',va='center',fontsize=fs,fontweight='bold',zorder=4)
        ax.text(x+w/2,y+h/2-0.35,t2,ha='center',va='center',fontsize=fs2,color='#555',fontstyle='italic',zorder=4)
    else:
        ax.text(x+w/2,y+h/2,t1,ha='center',va='center',fontsize=fs,fontweight='bold',zorder=4)

def circ(x,y,r,label,fc=C_OP,fs=26):
    ax.add_patch(Circle((x,y),r,fc=fc,ec=BK,lw=2,zorder=3))
    ax.text(x,y,label,ha='center',va='center',fontsize=fs,fontweight='bold',zorder=4)

AK=dict(arrowstyle='->',color=BK,lw=2.5,mutation_scale=20,zorder=2)

# ════════════════════════════════════════
#  INPUTS
# ════════════════════════════════════════
box(0, 6.5, 3.0, 1.8, r'$x_{\mathrm{net}}$', 'Network output', fc=C_IN, fs=32, fs2=24)
box(0, 0.5, 3.0, 1.8, r'$x_{\mathrm{in}}$',  'Original input',  fc=C_IN, fs=32, fs2=24)

# ════════════════════════════════════════
#  CONCAT
# ════════════════════════════════════════
circ(4.5, 4.4, 0.85, 'C', fc=C_CT, fs=28)
ax.text(4.5, 3.05, 'Concat\n(6ch)', ha='center', fontsize=18, color='#555', fontstyle='italic')

ax.annotate('', xy=(4.0, 4.9), xytext=(3.0, 6.8), arrowprops=AK)
ax.annotate('', xy=(4.0, 3.9), xytext=(3.0, 2.0), arrowprops=AK)

# ════════════════════════════════════════
#  GATE NETWORK
# ════════════════════════════════════════
gx=6.5; gy=2.5; gw=14.3; gh=4.5
ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.4",
             fc=C_GT, ec=TL, lw=3, linestyle='dashed', zorder=1))
ax.text(gx+gw/2, gy+gh-0.55, r'Gate Network  $g(\cdot)$', ha='center', fontsize=40,
        fontweight='bold', color=TL, zorder=4)

# Conv chain
cy=3.5; ch=1.8
x0=6.5

positions = [
    (x0,       2.1, 'Conv 3×3', '6 → 32',  C_CV, 20, 18),
    (x0+2.75,  1.4, 'GELU',     None,       C_AC, 20, 0),
    (x0+4.85,  2.1, 'Conv 3×3', '32 → 32', C_CV, 20, 18),
    (x0+7.6,   1.4, 'GELU',     None,       C_AC, 20, 0),
    (x0+9.75, 2.05,'Conv 1×1', '32 → 3',  C_CV, 20, 18),
    (x0+12.55, 1.8, r'$\sigma$','Sigmoid',  C_AC, 25, 18),
]

for px, pw, t1, t2, fc, fs1, fs2_ in positions:
    if t2:
        box(px, cy, pw, ch, t1, t2, fc=fc, fs=fs1, fs2=fs2_)
    else:
        box(px, cy, pw, ch, t1, fc=fc, fs=fs1)

# init label
ax.text(x0+10.8, cy-1.0, 'init: w=0,\n'
 ' b=−2', ha='center', fontsize=20,
        color=RD, fontweight='bold', fontstyle='italic',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=RD, lw=1.2), zorder=5)

# Arrows inside gate —— 从左到右：箭尾=左box右边缘，箭头=右box左边缘
cm = cy + ch/2

# Each entry: (box_x, box_w) for the 6 blocks
box_specs = [
    (x0,       2.1),   # 0: Conv 3×3 (6→32)
    (x0+2.75,  1.4),   # 1: GELU
    (x0+4.85,  2.1),   # 2: Conv 3×3 (32→32)
    (x0+7.6,   1.4),   # 3: GELU
    (x0+9.75,  2.05),  # 4: Conv 1×1 (32→3)
    (x0+12.55, 1.8),   # 5: Sigmoid
]

for i in range(len(box_specs) - 1):
    bx_l, bw_l = box_specs[i]
    bx_r, _    = box_specs[i+1]
    tail_x = bx_l + bw_l  # right edge of left box
    head_x = bx_r          # left edge of right box
    ax.annotate('', xy=(head_x, cm), xytext=(tail_x, cm),
                arrowprops=dict(arrowstyle='->', color=BK, lw=2.8, mutation_scale=20, zorder=2))

# concat → gate
ax.annotate('', xy=(gx, 4.4), xytext=(5.2, 4.4), arrowprops=AK)

# ════════════════════════════════════════
#  α
# ════════════════════════════════════════
ax.text(x0+13.4, cy-0.7, r'$\alpha \in (0,1)$', ha='center', fontsize=20,
        fontweight='bold', color=RD,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=RD, lw=2.5), zorder=5)
ax.text(x0+13.4, cy-1.3, r'(init $\approx 0.12$)', ha='center', fontsize=20,
        color=RD, fontstyle='italic', zorder=5)

# sigmoid → α
#ax.annotate('', xy=(18.8, 4.4), xytext=(gx+gw, 4.4), arrowprops=AK)

# ════════════════════════════════════════
#  BLENDING
# ════════════════════════════════════════

# ── Top: α · x_net ──
circ(23.5, 7.4, 0.65, '×', fc=C_OP, fs=30)

# label above ×, offset right so it doesn't block the arrow from α
ax.text(25.0, 8.0, r'$\alpha \cdot x_{\mathrm{net}}$', ha='center', fontsize=30,
        color=BK, fontstyle='italic')

# α → top ×
ax.annotate('', xy=(23.0, 6.9), xytext=(21.3, 5.3), arrowprops=AK)

# x_net bypass (blue)
ax.plot([1.5, 1.5], [8.3, 9.5], color=BL, lw=4, zorder=2)
ax.plot([1.5, 23.5], [9.5, 9.5], color=BL, lw=4, zorder=2)
ax.annotate('', xy=(23.5, 8.05), xytext=(23.5, 9.5),
            arrowprops=dict(arrowstyle='->', color=BL, lw=4, mutation_scale=20, zorder=2))

# ── Bottom: (1−α) · x_in ──
circ(22.5, 2.0, 0.5, r'$1\!-$', fc=C_SB, fs=18)

circ(23.5, 0.2, 0.65, '×', fc=C_OP, fs=30)

# label below ×, offset right so it doesn't block the arrow from 1−
ax.text(25.2, -0.5, r'$(1\!-\!\alpha) \cdot x_{\mathrm{in}}$', ha='center', fontsize=30,
        color=BK, fontstyle='italic')

# α → 1−
ax.annotate('', xy=(22.4, 2.5), xytext=(21.2, 4.0), arrowprops=AK)
# 1− → bottom ×
ax.annotate('', xy=(23.0, 0.7), xytext=(22.7, 1.5),
            arrowprops=dict(arrowstyle='->', color=BK, lw=2, mutation_scale=16, zorder=2))

# x_in bypass (blue)
ax.plot([1.5, 1.5], [0.5, -1.5], color=BL, lw=4, zorder=2)
ax.plot([1.5, 23.5], [-1.5, -1.5], color=BL, lw=4, zorder=2)
ax.annotate('', xy=(23.5, -0.45), xytext=(23.5, -1.5),
            arrowprops=dict(arrowstyle='->', color=BL, lw=4, mutation_scale=20, zorder=2))

# ════════════════════════════════════════
#  ADD → ŷ  (pushed right, plenty of room)
# ════════════════════════════════════════
circ(26.5, 3.8, 0.66, '+', fc='#D5F5E3', fs=32)

ax.annotate('', xy=(26.0, 4.4), xytext=(24.0, 6.9), arrowprops=AK)
ax.annotate('', xy=(26.0, 3.2), xytext=(24.0, 0.7), arrowprops=AK)

box(28.2, 2.5, 1.85, 2.3, r'$\hat{y}$', 'Final output', fc=C_OUT, fs=28, fs2=18)
ax.annotate('', xy=(28.2, 3.75), xytext=(27.2, 3.8), arrowprops=AK)

# ════════════════════════════════════════
#  Legend
# ════════════════════════════════════════
ax.plot([-1, 1.0], [10.0, 10.0], color=BL, lw=4)
ax.text(1.3, 10.0, 'Bypass path (direct connection)', fontsize=30, color=BL, va='center')

plt.tight_layout()
D='/root/lbh/UHD-processer/MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs'
fig.savefig(f'{D}/gated_residual_module.png', dpi=250, bbox_inches='tight', facecolor='white', edgecolor='none')
fig.savefig(f'{D}/gated_residual_module.pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
print("Done: gated_residual_module")
plt.close()
