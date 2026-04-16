#!/usr/bin/env python3
"""Figure 3-1: Pipeline Overview — v4. Huge fonts, compact layout."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(1, 1, figsize=(26, 10))
ax.set_xlim(-0.5, 26)
ax.set_ylim(-1.5, 9)
ax.set_aspect('equal')
ax.axis('off')

C_IN='#D6EAF8'; C_GR='#D5F5E3'; C_YL='#FEF9E7'; C_LT='#FDEBD0'
C_GT='#FADBD8'; C_PB='#EBF5FB'; C_RC='#E8DAEF'
BK='#2C3E50'; BL='#2980B9'; PU='#8E44AD'; GN='#27AE60'; RD='#E74C3C'; OR='#E67E22'

def box(x,y,w,h,t1,t2=None,fc='white',ec=BK,lw=1.5,fs=20,fs2=16):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2",fc=fc,ec=ec,lw=lw,zorder=3))
    if t2:
        ax.text(x+w/2,y+h/2+0.3,t1,ha='center',va='center',fontsize=fs,fontweight='bold',zorder=4)
        ax.text(x+w/2,y+h/2-0.35,t2,ha='center',va='center',fontsize=fs2,color='#555',fontstyle='italic',zorder=4)
    else:
        ax.text(x+w/2,y+h/2,t1,ha='center',va='center',fontsize=fs,fontweight='bold',zorder=4)

AK=dict(arrowstyle='->',color=BK,lw=2.5,mutation_scale=20,zorder=2)
Y=3.0; H=2.2; M=Y+H/2

# ── Main row ──
box(0,Y,2.4,H,r'$x_{\mathrm{in}}$','Degraded\nUHD input',fc=C_IN,fs=25,fs2=20)
box(3.4,Y,3.2,H,'Degradation\nClassifier',r'$\mathcal{C}$',fc='white',fs=23)
box(7.4,Y,2.0,H,'rec_block','(WTConv)',fc=C_RC,fs=23,fs2=20)
box(10.2,Y,3.4,H,'VAE Encoder\n+ DWT Adapters',fc=C_GR,fs=23)
box(14.4,Y,1.8,H,'Latent\n'+r'$z$',fc=C_LT,fs=23)
box(17.0,Y,3.4,H,'VAE Decoder\n+ DWT Adapters',fc=C_GR,fs=23)
box(21.4,Y,3.0,H,'Gated\nResidual',r'$\alpha$-blending',fc=C_GT,ec=RD,lw=3,fs=25,fs2=20
)

# Proposed tag
ax.text(22.9,Y+H+0.35,'Proposed',ha='center',va='bottom',fontsize=16,fontweight='bold',color=RD,
        bbox=dict(boxstyle='round,pad=0.25',fc='white',ec=RD,lw=2),zorder=5)

# ŷ — right side of Gate (not below)
box(21.7,-0.5,2.2,1.6,r'$\hat{y}$','Restored output',fc=C_IN,fs=25,fs2=20)

# ── Arrows main flow ──
for a,b in [(2.4,3.4),(6.6,7.4),(9.4,10.2),(13.6,14.4),(16.2,17.0),(20.4,21.4)]:
    ax.annotate('',xy=(b,M),xytext=(a,M),arrowprops=AK)
ax.text(20.9,M+0.45,r'$x_{\mathrm{net}}$',ha='center',fontsize=16,color=BK,zorder=4)
ax.annotate('',xy=(22.8,1.1),xytext=(22.8,Y),arrowprops=AK)

# ── Top row: probs + prompts ──
box(3.4,7.0,2.6,1.6,r'$p \in \mathbb{R}^{K\!+\!1}$','softmax probs',fc=C_PB,fs=25,fs2=20)
box(7.2,7.0,3.4,1.6,'Task-Specific\nPrompts',fc=C_YL,fs=19)
ax.annotate('',xy=(4.7,7.0),xytext=(4.7,Y+H),arrowprops=AK)
ax.annotate('',xy=(7.2,7.8),xytext=(6.0,7.8),arrowprops=AK)

# Prompt → modulate (purple dashed, bold)
MK=dict(arrowstyle='->',color=PU,lw=3,linestyle='dashed',mutation_scale=20,zorder=2)
ax.annotate('',xy=(11.9,Y+H),xytext=(9.2,7.0),arrowprops=MK)
ax.text(10.5,6.0,'modulate',ha='center',fontsize=15,color=PU,fontstyle='italic',rotation=-30,zorder=4)
ax.annotate('',xy=(18.7,Y+H),xytext=(10.0,7.0),
            arrowprops=dict(arrowstyle='->',color=PU,lw=3,linestyle='dashed',mutation_scale=20,
                           connectionstyle='arc3,rad=-0.1',zorder=2))
ax.text(15.2,6.6,'modulate',ha='center',fontsize=15,color=PU,fontstyle='italic',rotation=-3,zorder=4)

# ── Skip connections (Encoder→Decoder) ──
for rad in (-0.3,-0.45):
    ax.annotate('',xy=(17.0,Y+H-0.15),xytext=(13.6,Y+H-0.15),
                arrowprops=dict(arrowstyle='->',color=OR,lw=2.2,linestyle=(0,(5,3)),
                               mutation_scale=14,connectionstyle=f'arc3,rad={rad}',zorder=2))
ax.text(13.3,Y+H+0.75,'skip connections\n(high-freq subbands)',ha='center',fontsize=14,
        color=OR,fontstyle='italic',
        bbox=dict(boxstyle='round,pad=0.2',fc='white',ec=OR,lw=1),zorder=5)

# ── Bypass path (blue) ──
by=1.6
ax.plot([8.4,8.4],[Y,by],color=BL,lw=3.5,zorder=2)
ax.plot([8.4,22.8],[by,by],color=BL,lw=3.5,zorder=2)
ax.annotate('',xy=(22.8,Y),xytext=(22.8,by),
            arrowprops=dict(arrowstyle='->',color=BL,lw=3.5,mutation_scale=20,zorder=2))
ax.text(15.5,by+0.4,r'Bypass: preprocessed input ($x_{\mathrm{in}}$ after ResBlock)',
        ha='center',fontsize=20,color=BL,
        bbox=dict(boxstyle='round,pad=0.3',fc='#EBF5FB',ec=BL,lw=1.2),zorder=5)

# ── PFL — compact, one line at bottom ──
ax.text(15.3,0.5,'Progressive Frequency Learning (DWT):  \n'
'Stage 1: 256px → Stage 2: 512px → Stage 3: 1024px',
        ha='center',fontsize=24,color=GN,fontstyle='italic',
        bbox=dict(boxstyle='round,pad=0.25',fc='white',ec=GN,lw=1.2),zorder=5)

# ── Formula ──
ax.text(22.8,-1.0,r'$\hat{y} = \alpha \cdot x_{\mathrm{net}} + (1\!-\!\alpha) \cdot x_{\mathrm{in}}$',
        ha='center',fontsize=18,color=RD,zorder=4)

plt.tight_layout()
D='/root/lbh/UHD-processer/MUST-FYP-Thesis-Latex-Template/MUST-FYP-Thesis-Latex-Template-main/figs'
fig.savefig(f'{D}/pipeline_overview.png',dpi=250,bbox_inches='tight',facecolor='white',edgecolor='none')
fig.savefig(f'{D}/pipeline_overview.pdf',bbox_inches='tight',facecolor='white',edgecolor='none')
print("Done: pipeline_overview")
plt.close()
