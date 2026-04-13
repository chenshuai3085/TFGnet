"""
Stage 2 training for TFGNet v5: Train diffusion module on backbone residuals.

Usage:
  python train_diffusion_stage2.py \
    --backbone_ckpt <path_to_v1_checkpoint> \
    --data ETTh1 --root_path ./data/ --data_path ETTh1.csv \
    --pred_len 96 --enc_in 7 --seq_len 96 --label_len 48 \
    --d_model 512 --n_heads 8 --e_layers 2 --d_ff 512 \
    --batch_size 32 --gpu 0 --diffusion_epochs 30

Steps:
1. Load pretrained TFGNet v1 backbone into TFGNet v5
2. Freeze all backbone parameters
3. Train only diffusion module on prediction residuals
4. Test with backbone prediction + DDIM correction
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import numpy as np
import time

from data_provider.data_factory import data_provider
from model import TFGNet_v5
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric


def parse_args():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument('--data', type=str, default='ETTh1')
    parser.add_argument('--root_path', type=str, default='./data/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')

    # Model
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--n_prototypes', type=int, default=32)
    parser.add_argument('--affine', type=int, default=0)

    # Diffusion
    parser.add_argument('--diffusion_steps', type=int, default=50)
    parser.add_argument('--diffusion_hidden', type=int, default=256)
    parser.add_argument('--n_inference_steps', type=int, default=10)
    parser.add_argument('--diffusion_lr', type=float, default=0.001)
    parser.add_argument('--diffusion_epochs', type=int, default=30)
    parser.add_argument('--backbone_ckpt', type=str, required=True)

    # Training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=10)

    # Compat args for data_provider
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--c_in', type=int, default=7)
    parser.add_argument('--inverse', action='store_true', default=False)

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 1. Build TFGNet v5 model
    model = TFGNet_v5.Model(args).float().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total model params: {total_params:,}')

    # 2. Load pretrained backbone weights from v1 checkpoint
    print(f'Loading backbone from: {args.backbone_ckpt}')
    backbone_state = torch.load(args.backbone_ckpt, map_location=device)

    # Map v1 state dict to v5 (same backbone structure)
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    print(f'Loaded backbone. Missing keys (diffusion module): {len(missing)}')
    print(f'Unexpected keys (should be 0): {len(unexpected)}')

    # 3. Freeze backbone parameters
    backbone_params = set()
    for name, param in model.named_parameters():
        if not name.startswith('diffusion') and name != 'correction_weight':
            param.requires_grad = False
            backbone_params.add(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params (diffusion only): {trainable:,}')

    # 4. Verify backbone works
    model.eval()
    model.apply_diffusion = False  # Test backbone only first

    # 5. Get data
    train_set, train_loader = data_provider(args, 'train')
    val_set, val_loader = data_provider(args, 'val')
    test_set, test_loader = data_provider(args, 'test')
    print(f'Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}')

    # 6. First test backbone alone (should match v1 results)
    print('\n=== Testing backbone alone (no diffusion) ===')
    backbone_mse = evaluate(model, test_loader, device, args, apply_diff=False)
    print(f'Backbone MSE: {backbone_mse:.6f}')

    # 7. Train diffusion module
    print('\n=== Training diffusion module ===')
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.diffusion_lr
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.diffusion_epochs)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(args.diffusion_epochs):
        model.train()
        train_losses = []
        t0 = time.time()

        for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            f_dim = -1 if args.features == 'MS' else 0
            target = batch_y[:, -args.pred_len:, f_dim:].to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                pred, _, diff_loss = model(batch_x, None, None, None, target=target)

            # Only diffusion loss (backbone is frozen)
            diff_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(diff_loss.item())

        scheduler.step()
        avg_train_loss = np.mean(train_losses)

        # Validate: test with diffusion correction
        val_mse = evaluate(model, val_loader, device, args, apply_diff=True)

        print(f'Epoch {epoch+1}/{args.diffusion_epochs} | '
              f'Diff Loss: {avg_train_loss:.6f} | Val MSE (with diff): {val_mse:.6f} | '
              f'Time: {time.time()-t0:.1f}s')

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # 8. Final test
    print('\n=== Final Test Results ===')
    backbone_mse = evaluate(model, test_loader, device, args, apply_diff=False)
    diffusion_mse = evaluate(model, test_loader, device, args, apply_diff=True)
    print(f'Backbone only MSE:        {backbone_mse:.6f}')
    print(f'Backbone + Diffusion MSE: {diffusion_mse:.6f}')
    improvement = (backbone_mse - diffusion_mse) / backbone_mse * 100
    print(f'Diffusion improvement:    {improvement:+.2f}%')

    # Also try different numbers of inference steps
    for n_steps in [3, 5, 10, 20]:
        model_base = model
        model_base.n_inference_steps = n_steps
        mse = evaluate(model, test_loader, device, args, apply_diff=True)
        print(f'  n_inference_steps={n_steps}: MSE={mse:.6f}')


def evaluate(model, loader, device, args, apply_diff=False):
    """Evaluate model on a dataloader, return MSE."""
    model.eval()
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    base_model.apply_diffusion = apply_diff

    preds, trues = [], []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            with torch.cuda.amp.autocast():
                outputs, _, _ = model(batch_x, None, None, None)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            preds.append(outputs.cpu().numpy())
            trues.append(batch_y.cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    mse = np.mean((preds - trues) ** 2)
    return mse


if __name__ == '__main__':
    main()
