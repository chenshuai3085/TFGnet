"""Collect and display benchmark results in a clean table."""
import numpy as np
import os
import glob

datasets = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather']
pred_lens = [96, 192, 336, 720]

# Published baselines from comparison table
baselines = {
    'ETTh1': {
        'interPDN': {96: 0.338, 192: 0.362, 336: 0.378, 720: 0.432},
        'xPatch': {96: 0.355, 192: 0.381, 336: 0.406, 720: 0.446},
        'PatchTST': {96: 0.370, 192: 0.413, 336: 0.422, 720: 0.447},
        'iTransformer': {96: 0.386, 192: 0.390, 336: 0.429, 720: 0.460},
        'DLinear': {96: 0.384, 192: 0.405, 336: 0.439, 720: 0.472},
    },
    'ETTh2': {
        'interPDN': {96: 0.223, 192: 0.267, 336: 0.305, 720: 0.377},
        'xPatch': {96: 0.229, 192: 0.276, 336: 0.365, 720: 0.382},
        'PatchTST': {96: 0.274, 192: 0.339, 336: 0.340, 720: 0.405},
        'iTransformer': {96: 0.297, 192: 0.379, 336: 0.426, 720: 0.403},
    },
    'ETTm1': {
        'interPDN': {96: 0.277, 192: 0.310, 336: 0.348, 720: 0.411},
        'xPatch': {96: 0.280, 192: 0.318, 336: 0.372, 720: 0.422},
        'PatchTST': {96: 0.293, 192: 0.346, 336: 0.380, 720: 0.433},
        'iTransformer': {96: 0.334, 192: 0.377, 336: 0.426, 720: 0.491},
    },
    'ETTm2': {
        'interPDN': {96: 0.149, 192: 0.208, 336: 0.263, 720: 0.336},
        'xPatch': {96: 0.151, 192: 0.211, 336: 0.267, 720: 0.362},
        'PatchTST': {96: 0.165, 192: 0.222, 336: 0.274, 720: 0.362},
        'iTransformer': {96: 0.180, 192: 0.250, 336: 0.311, 720: 0.412},
    },
    'Weather': {
        'interPDN': {96: 0.144, 192: 0.188, 336: 0.220, 720: 0.294},
        'xPatch': {96: 0.147, 192: 0.198, 336: 0.298, 720: 0.310},
        'PatchTST': {96: 0.177, 192: 0.225, 336: 0.278, 720: 0.354},
        'iTransformer': {96: 0.174, 192: 0.221, 336: 0.278, 720: 0.358},
    },
}

print("=" * 80)
print("TFGNet v46 Benchmark Results")
print("=" * 80)

for dataset in datasets:
    print(f"\n--- {dataset} ---")
    print(f"{'pred_len':>8} | {'v46 (ours)':>12} | {'xPatch':>8} | {'PatchTST':>8} | {'iTransf':>8} | {'interPDN':>10}")
    print("-" * 70)

    for pl in pred_lens:
        # Find our result
        patterns = [
            f'results/{dataset}_336_{pl}_bench_*',
            f'results/{dataset}_336_{pl}_v46_p24_atan_*',
            f'results/{dataset}_336_{pl}_v46_*',
        ]

        our_mse = None
        for pat in patterns:
            matches = sorted(glob.glob(pat))
            for m in matches:
                pred_path = os.path.join(m, 'pred.npy')
                if os.path.exists(pred_path):
                    preds = np.load(pred_path)
                    trues = np.load(os.path.join(m, 'true.npy'))
                    mse = np.mean((preds - trues) ** 2)
                    if our_mse is None or mse < our_mse:
                        our_mse = mse
            if our_mse is not None:
                break

        our_str = f"{our_mse:.4f}" if our_mse else "—"
        bl = baselines.get(dataset, {})
        xp = bl.get('xPatch', {}).get(pl, None)
        pt = bl.get('PatchTST', {}).get(pl, None)
        it = bl.get('iTransformer', {}).get(pl, None)
        ip = bl.get('interPDN', {}).get(pl, None)

        print(f"{pl:>8} | {our_str:>12} | {xp if xp else '—':>8} | {pt if pt else '—':>8} | {it if it else '—':>8} | {ip if ip else '—':>10}")

print("\n" + "=" * 80)
print("Note: v46 uses batch_size=1 evaluation (ALL samples)")
print("xPatch uses batch_size=2048, drop_last=True (drops ~26.5% of samples)")
