"""
Evaluate Traffic 720 checkpoints (both iTransformer and TFGNet) using incremental metrics.
Use this when the full test concatenation causes OOM.
"""
import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_provider.data_factory import data_provider
from utils.metrics import metric


def evaluate_model(model_name, setting, checkpoint_dir, args_override=None):
    """Load checkpoint and evaluate with incremental metrics."""
    import argparse

    # Build args
    args = argparse.Namespace(
        model=model_name,
        data='custom',
        root_path='/home/chenshuai/Project/lxy/dataset/traffic/',
        data_path='traffic.csv',
        seq_len=96,
        label_len=48,
        pred_len=720,
        features='M',
        target='OT',
        freq='h',
        enc_in=862, dec_in=862, c_out=862, c_in=862,
        d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=512,
        dropout=0.05,
        embed='timeF',
        activation='gelu',
        output_attention=False,
        distil=True,
        factor=1,
        use_norm=True,
        class_strategy='projection',
        n_prototypes=32,
        num_workers=4,
        batch_size=16,
        inverse=False,
        use_amp=True,
        gpu=0,
        auxi_lambda=0.0,
        regular_lambda=0.0,
    )
    if args_override:
        for k, v in args_override.items():
            setattr(args, k, v)

    device = torch.device(f'cuda:{args.gpu}')

    # Build model
    if model_name == 'iTransformer':
        from model.iTransformer import Model
    elif model_name == 'TFGNet':
        from model.TFGNet import Model
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = Model(args).to(device)

    # Load checkpoint
    ckpt_path = os.path.join(checkpoint_dir, 'checkpoint.pth')
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return None, None
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Get test data
    test_data, test_loader = data_provider(args, 'test')

    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)

            if args.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if model_name.startswith('TFGNet'):
                        outputs = outputs[0]
                    elif args.output_attention:
                        outputs = outputs[0]
            else:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if model_name.startswith('TFGNet'):
                    outputs = outputs[0]
                elif args.output_attention:
                    outputs = outputs[0]

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            pred = outputs.detach().cpu().numpy()
            true = batch_y.detach().cpu().numpy()

            n = pred.shape[0]
            total_mse += np.mean((pred - true) ** 2) * n
            total_mae += np.mean(np.abs(pred - true)) * n
            total_samples += n

            if i % 50 == 0:
                print(f"  Batch {i}/{len(test_loader)}, running MSE={total_mse/total_samples:.6f}")

    mse = total_mse / total_samples
    mae = total_mae / total_samples
    print(f"\n{model_name} Traffic 720 - MSE: {mse:.6f}, MAE: {mae:.6f}")

    # Write to result file
    f = open("result_long_term_forecast.txt", 'a')
    f.write(setting + "  \n")
    f.write(f'mse:{mse}, mae:{mae}')
    f.write('\n\n')
    f.close()

    return mse, mae


if __name__ == '__main__':
    print("=" * 60)
    print("Evaluating Traffic 720 checkpoints (incremental metrics)")
    print("=" * 60)

    ckpt_base = './checkpoints/'

    # iTransformer Traffic 720
    it_setting = 'Traffic_96_720_iTransformer_custom_M_ft96_sl48_ll720_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtiTransformer_baseline_projection_0'
    it_ckpt = os.path.join(ckpt_base, it_setting)
    if os.path.exists(os.path.join(it_ckpt, 'checkpoint.pth')):
        print("\n--- iTransformer Traffic 720 ---")
        it_mse, it_mae = evaluate_model('iTransformer', it_setting, it_ckpt)
    else:
        print(f"No checkpoint for iTransformer Traffic 720")
        it_mse, it_mae = None, None

    # TFGNet Traffic 720
    tfg_setting = 'Traffic_96_720_TFGNet_custom_M_ft96_sl48_ll720_pl512_dm8_nh2_el1_dl512_df1_fctimeF_ebTrue_dtTFGNet_v1_projection_0'
    tfg_ckpt = os.path.join(ckpt_base, tfg_setting)
    if os.path.exists(os.path.join(tfg_ckpt, 'checkpoint.pth')):
        print("\n--- TFGNet Traffic 720 ---")
        tfg_mse, tfg_mae = evaluate_model('TFGNet', tfg_setting, tfg_ckpt)
    else:
        print(f"No checkpoint for TFGNet Traffic 720")
        tfg_mse, tfg_mae = None, None

    # Summary
    if it_mse and tfg_mse:
        improv = (it_mse - tfg_mse) / it_mse * 100
        print(f"\nImprovement: {improv:+.2f}% MSE")
