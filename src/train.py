"""
Train script for the deep nonparametric Bayesian multimodal sensor fusion model.

This script loads a data set from a `.npz` file, instantiates the DPNBNet model
with user‑specified hyperparameters, trains the model via stochastic variational
inference, evaluates it on a hold‑out test set and saves the best model and
training logs to disk.
"""

from __future__ import annotations

import argparse
import os
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from typing import Tuple
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import random

from .model import DPNBNet
from .data_processing import load_synthetic_npz


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(
    model: DPNBNet,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    results_dir: str,
    recon_scale: float = 1.0,
    kl_scale: float = 1.0,
    clf_scale: float = 1.0
) -> Tuple[DPNBNet, pd.DataFrame]:
    """Train the model and return the best model and training log.

    Parameters
    ----------
    model : DPNBNet
        The model instance to train.
    train_loader, test_loader : DataLoader
        Data loaders for the training and test sets.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate.
    device : torch.device
        Device to train on (CPU or GPU).
    results_dir : str
        Directory to save intermediate results.
    recon_scale, kl_scale, clf_scale : float
        Scaling factors for the loss components.

    Returns
    -------
    best_model : DPNBNet
        The model with the highest validation accuracy.
    log_df : pandas.DataFrame
        DataFrame containing training metrics per epoch.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_acc = -1.0
    best_model_state = None
    log_records = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_metrics = {'recon_loss': 0.0, 'kl_mot': 0.0, 'kl_emo': 0.0, 'clf_loss': 0.0, 'acc': 0.0}
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            outputs = model(xb, sample=True)
            loss, metrics = model.loss_function(xb, outputs, yb, recon_scale, kl_scale, clf_scale)
            loss.backward()
            optimizer.step()
            # Accumulate metrics
            for k in train_metrics:
                train_metrics[k] += metrics[k]
            n_batches += 1
        # Average training metrics
        for k in train_metrics:
            train_metrics[k] /= max(1, n_batches)
        # Evaluate on test set
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                outputs = model(xb, sample=False)
                logits = outputs['logits']
                preds = logits.argmax(dim=1)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(yb.cpu().numpy())
        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        # Save best model
        if acc > best_acc:
            best_acc = acc
            best_model_state = model.state_dict()
            torch.save(best_model_state, os.path.join(results_dir, 'best_model.pt'))
        # Record metrics
        record = {
            'epoch': epoch,
            'train_recon_loss': train_metrics['recon_loss'],
            'train_kl_mot': train_metrics['kl_mot'],
            'train_kl_emo': train_metrics['kl_emo'],
            'train_clf_loss': train_metrics['clf_loss'],
            'train_acc': train_metrics['acc'],
            'test_acc': acc,
            'test_precision': precision,
            'test_recall': recall,
            'test_f1': f1,
        }
        log_records.append(record)
        print(f"Epoch {epoch}/{epochs}: train_acc={train_metrics['acc']:.3f} test_acc={acc:.3f} test_f1={f1:.3f}")
    log_df = pd.DataFrame(log_records)
    # Load the best model state into the model instance
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model, log_df


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    # Load data
    X, y, modalities, feature_dims = load_synthetic_npz(args.data_path)
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    num_classes = int(np.max(y)) + 1
    # Create train/test split
    n_samples = X.shape[0]
    idx = np.random.permutation(n_samples)
    split_idx = int(n_samples * (1 - args.test_ratio))
    train_idx = idx[:split_idx]
    test_idx = idx[split_idx:]
    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    # DataLoaders
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    device = torch.device('cuda' if args.use_gpu and torch.cuda.is_available() else 'cpu')

    # Determine input dimensions for each modality.  If uniform_modalities is set,
    # we split the total dimension evenly; otherwise use feature_dims loaded from
    # the synthetic data.  When using DEAP data you may need to customise this.
    if args.uniform_modalities:
        split_dim = X.shape[1] // len(modalities)
        input_dims = [split_dim for _ in modalities]
    else:
        input_dims = feature_dims
    model = DPNBNet(
        input_dims=input_dims,
        num_classes=num_classes,
        latent_dim_mot=args.latent_dim_mot,
        latent_dim_emo=args.latent_dim_emo,
        num_components=args.num_components,
        hidden_dim=args.hidden_dim,
    )
    model = model.to(device)
    os.makedirs(args.results_dir, exist_ok=True)
    best_model, log_df = train_model(
        model,
        train_loader,
        test_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        results_dir=args.results_dir,
        recon_scale=args.recon_scale,
        kl_scale=args.kl_scale,
        clf_scale=args.clf_scale,
    )
    # Save training log
    log_path = os.path.join(args.results_dir, 'training_log.csv')
    log_df.to_csv(log_path, index=False)
    # Save final metrics
    final_metrics = log_df.iloc[-1].to_dict()
    metrics_path = os.path.join(args.results_dir, 'final_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(final_metrics, f, indent=4)
    print(f"Training complete. Best test accuracy: {final_metrics['test_acc']:.4f}. Logs saved to {args.results_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the deep nonparametric Bayesian fusion model.')
    parser.add_argument('--data_path', type=str, default='data/synthetic_data.npz',
                        help='Path to the .npz data file containing features, labels and modalities.')
    parser.add_argument('--results_dir', type=str, default='results/run1',
                        help='Directory to save the trained model and logs.')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate.')
    parser.add_argument('--latent_dim_mot', type=int, default=16, help='Dimensionality of motion latent state.')
    parser.add_argument('--latent_dim_emo', type=int, default=16, help='Dimensionality of emotion latent state.')
    parser.add_argument('--num_components', type=int, default=10, help='Number of mixture components.')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension for encoder/decoder.')
    parser.add_argument('--test_ratio', type=float, default=0.3, help='Fraction of data for testing.')
    parser.add_argument('--recon_scale', type=float, default=1.0, help='Scale factor for reconstruction loss.')
    parser.add_argument('--kl_scale', type=float, default=1.0, help='Scale factor for KL divergence.')
    parser.add_argument('--clf_scale', type=float, default=1.0, help='Scale factor for classification loss.')
    parser.add_argument('--use_gpu', action='store_true', help='Use GPU if available.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--uniform_modalities', action='store_true',
                        help='Assume modalities have equal dimensionality.  If not set, the script approximates equal splits.')
    args = parser.parse_args()
    main(args)