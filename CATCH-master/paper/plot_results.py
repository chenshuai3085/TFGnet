"""
Generate paper-ready plots for TFGNet.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Set paper-quality style
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})

# ===== Figure 1: Scalability Analysis =====
# Improvement vs number of variables at pred_len=96

datasets_96 = {
    'ETTh1\n(7)': 1.35,
    'ETTh2\n(7)': -4.07,
    'ETTm1\n(7)': 3.63,
    'ETTm2\n(7)': 0.91,
    'Weather\n(21)': 0.85,
    'ECL\n(321)': 4.41,
    'Traffic\n(862)': 3.83,
}

fig, ax = plt.subplots(figsize=(8, 4))
names = list(datasets_96.keys())
values = list(datasets_96.values())
colors = ['#2196F3' if v > 0 else '#F44336' for v in values]

bars = ax.bar(names, values, color=colors, width=0.6, edgecolor='black', linewidth=0.5)
ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
ax.set_ylabel('MSE Improvement (%)')
ax.set_title('TFGNet vs iTransformer: Improvement at pred_len=96')

# Add value labels on bars
for bar, val in zip(bars, values):
    ypos = bar.get_height() + 0.1 if val >= 0 else bar.get_height() - 0.3
    ax.text(bar.get_x() + bar.get_width()/2., ypos, f'{val:+.2f}%',
            ha='center', va='bottom' if val >= 0 else 'top', fontsize=10)

ax.set_ylim(-5.5, 6)
plt.tight_layout()
plt.savefig('paper/fig_scalability.pdf')
plt.savefig('paper/fig_scalability.png')
print('Saved fig_scalability')

# ===== Figure 2: Multi-Horizon Analysis =====
# Improvement vs prediction horizon for each dataset

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

horizon_data = {
    'ETTh1': [1.35, 1.43, 2.91, 2.72],
    'ETTh2': [-4.07, -0.18, -0.05, 7.71],
    'ETTm1': [3.63, 4.33, 7.59, 2.44],
    'ETTm2': [0.91, 1.96, 2.51, 2.92],
    'Weather': [0.85, 3.14, 1.91, 1.04],
    'ECL': [4.41, 3.30, 3.39, 3.66],
    'Traffic': [3.83, 4.11, 4.69, 4.83],
}
horizons = [96, 192, 336, 720]

for idx, (name, improvements) in enumerate(horizon_data.items()):
    ax = axes[idx]
    color = '#2196F3'
    ax.plot(horizons, improvements, 'o-', color=color, linewidth=2, markersize=8)
    ax.axhline(y=0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Prediction Horizon')
    ax.set_ylabel('MSE Improvement (%)')
    ax.set_title(name)
    ax.set_xticks(horizons)
    ax.grid(True, alpha=0.3)

    # Highlight best point
    best_idx = np.argmax(improvements)
    ax.plot(horizons[best_idx], improvements[best_idx], 'o', color='red', markersize=12, zorder=5)
    ax.annotate(f'{improvements[best_idx]:+.2f}%',
                (horizons[best_idx], improvements[best_idx]),
                textcoords="offset points", xytext=(0, 12),
                ha='center', fontsize=10, fontweight='bold', color='red')

# Remove unused subplot(s)
for j in range(len(horizon_data), len(axes)):
    axes[j].set_visible(False)

plt.suptitle('TFGNet vs iTransformer: Improvement across Prediction Horizons', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('paper/fig_horizons.pdf')
plt.savefig('paper/fig_horizons.png')
print('Saved fig_horizons')

# ===== Figure 3: Ablation Study Bar Chart =====

fig, ax = plt.subplots(figsize=(8, 4))

ablation_data = {
    'Full\nTFGNet': 0.3266,
    'w/o Global\nLibrary': 0.3247,
    'w/o Gated\nFusion': 0.3292,
    'w/o Freq\nBranch': 0.3322,
    'w/o Series\nDecomp': 0.3357,
}

names = list(ablation_data.keys())
values = list(ablation_data.values())
colors_abl = ['#4CAF50'] + ['#FF9800'] * 4

bars = ax.bar(names, values, color=colors_abl, width=0.6, edgecolor='black', linewidth=0.5)

# Add value labels
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.0005,
            f'{val:.4f}', ha='center', va='bottom', fontsize=10)

# Draw baseline line
ax.axhline(y=0.3266, color='green', linewidth=1, linestyle='--', alpha=0.5)
ax.set_ylabel('MSE')
ax.set_title('Ablation Study on ETTm1 (pred_len=96)')
ax.set_ylim(0.32, 0.34)
plt.tight_layout()
plt.savefig('paper/fig_ablation.pdf')
plt.savefig('paper/fig_ablation.png')
print('Saved fig_ablation')

# ===== Figure 4: ETTh2 Deep Dive =====

fig, ax = plt.subplots(figsize=(7, 4))

etth2_iT = [0.3001, 0.3782, 0.4200, 0.4610]
etth2_TFG = [0.3123, 0.3789, 0.4202, 0.4255]

x = np.arange(len(horizons))
width = 0.35

bars1 = ax.bar(x - width/2, etth2_iT, width, label='iTransformer', color='#2196F3', edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x + width/2, etth2_TFG, width, label='TFGNet', color='#F44336', edgecolor='black', linewidth=0.5)

ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('MSE')
ax.set_title('ETTh2: TFGNet Reverses at Long Horizons')
ax.set_xticks(x)
ax.set_xticklabels(horizons)
ax.legend()

# Add improvement annotations
for i, (it, tfg) in enumerate(zip(etth2_iT, etth2_TFG)):
    improv = (it - tfg) / it * 100
    color = 'green' if improv > 0 else 'red'
    ax.annotate(f'{improv:+.1f}%', (i, max(it, tfg) + 0.005),
                ha='center', fontsize=10, fontweight='bold', color=color)

plt.tight_layout()
plt.savefig('paper/fig_etth2.pdf')
plt.savefig('paper/fig_etth2.png')
print('Saved fig_etth2')

print('\nAll figures saved to paper/ directory.')
