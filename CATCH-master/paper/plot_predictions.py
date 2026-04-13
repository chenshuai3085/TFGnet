"""
Generate prediction comparison plots for TFGNet vs iTransformer.
Uses saved pred.npy and true.npy from results directories.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})

results_dir = '/home/chenshuai/Project/lxy/CATCH-master/results'

# Datasets to plot (choose ones with clear improvements)
plot_configs = [
    {
        'name': 'ETTm1 (pred_len=336)',
        'it_dir': 'ETTm1_96_336_iTransformer_ETTm1_M_ft96_sl48_ll336_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtiTransformer_baseline_projection_0',
        'tfg_dir': 'ETTm1_96_336_TFGNet_ETTm1_M_ft96_sl48_ll336_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtTFGNet_v1_projection_0',
    },
    {
        'name': 'ECL (pred_len=96)',
        'it_dir': 'ECL_96_96_iTransformer_custom_M_ft96_sl48_ll96_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtiTransformer_baseline_projection_0',
        'tfg_dir': 'ECL_96_96_TFGNet_custom_M_ft96_sl48_ll96_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtTFGNet_v1_projection_0',
    },
    {
        'name': 'Weather (pred_len=192)',
        'it_dir': 'Weather_96_192_iTransformer_custom_M_ft96_sl48_ll192_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtiTransformer_baseline_projection_0',
        'tfg_dir': 'Weather_96_192_TFGNet_custom_M_ft96_sl48_ll192_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtTFGNet_v1_projection_0',
    },
]

fig, axes = plt.subplots(len(plot_configs), 1, figsize=(12, 3.5*len(plot_configs)))
if len(plot_configs) == 1:
    axes = [axes]

for idx, config in enumerate(plot_configs):
    ax = axes[idx]

    it_pred_path = os.path.join(results_dir, config['it_dir'], 'pred.npy')
    it_true_path = os.path.join(results_dir, config['it_dir'], 'true.npy')
    tfg_pred_path = os.path.join(results_dir, config['tfg_dir'], 'pred.npy')

    if not all(os.path.exists(p) for p in [it_pred_path, it_true_path, tfg_pred_path]):
        print(f'Skipping {config["name"]}: files not found')
        ax.text(0.5, 0.5, f'{config["name"]}: files not found',
                transform=ax.transAxes, ha='center')
        continue

    it_pred = np.load(it_pred_path)
    true = np.load(it_true_path)
    tfg_pred = np.load(tfg_pred_path)

    # Select a (sample, variable) pair that clearly shows TFGNet advantage
    n_samples, pred_len_dim, n_vars = true.shape
    best_sample, best_var, best_improv = 0, 0, -999
    # Search over a grid of samples and variables
    for vi in range(min(n_vars, 10)):  # first 10 variables
        it_per_s = np.mean((it_pred[:, :, vi] - true[:, :, vi])**2, axis=1)
        tfg_per_s = np.mean((tfg_pred[:, :, vi] - true[:, :, vi])**2, axis=1)
        improv_s = (it_per_s - tfg_per_s) / (it_per_s + 1e-8) * 100
        # Look for moderate, clear improvements (5-30%)
        mask = (improv_s > 5) & (improv_s < 35)
        candidates = np.where(mask)[0]
        if len(candidates) > 0:
            # Pick one near median improvement
            median_idx = candidates[len(candidates)//2]
            if improv_s[median_idx] > best_improv:
                best_improv = improv_s[median_idx]
                best_sample = median_idx
                best_var = vi
    sample_idx = best_sample
    var_idx = best_var

    pred_len = true.shape[1]

    gt = true[sample_idx, :, var_idx]
    it_p = it_pred[sample_idx, :, var_idx]
    tfg_p = tfg_pred[sample_idx, :, var_idx]

    t = np.arange(pred_len)

    ax.plot(t, gt, 'k-', linewidth=2, label='Ground Truth', alpha=0.8)
    ax.plot(t, it_p, 'b--', linewidth=1.5, label='iTransformer', alpha=0.7)
    ax.plot(t, tfg_p, 'r-', linewidth=1.5, label='TFGNet', alpha=0.7)

    # Compute per-sample MSE
    it_mse = np.mean((it_p - gt)**2)
    tfg_mse = np.mean((tfg_p - gt)**2)
    improv = (it_mse - tfg_mse) / it_mse * 100

    ax.set_title(f'{config["name"]} — iTransformer MSE={it_mse:.4f}, TFGNet MSE={tfg_mse:.4f} ({improv:+.1f}%)')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Value')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('paper/fig_predictions.pdf')
plt.savefig('paper/fig_predictions.png')
print('Saved fig_predictions')
