"""
Evaluation script for the deep nonparametric Bayesian fusion model.

This script loads a trained model checkpoint, a data set from a `.npz` file and
computes classification metrics on the specified portion of the data.  It can
also plot the confusion matrix and save it to a file.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support

from .model import DPNBNet
from .data_processing import load_synthetic_npz


def load_model(model_path: str, input_dims: list, num_classes: int, latent_dim_mot: int, latent_dim_emo: int,
               num_components: int, hidden_dim: int, device: torch.device) -> DPNBNet:
    model = DPNBNet(
        input_dims=input_dims,
        num_classes=num_classes,
        latent_dim_mot=latent_dim_mot,
        latent_dim_emo=latent_dim_emo,
        num_components=num_components,
        hidden_dim=hidden_dim,
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def evaluate_model(
    model: DPNBNet,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    device: torch.device = torch.device('cpu')
) -> dict:
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    loader = DataLoader(dataset, batch_size=batch_size)
    preds = []
    targets = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            outputs = model(xb, sample=False)
            logits = outputs['logits']
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(yb.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_pred': y_pred,
    }


def main(args: argparse.Namespace) -> None:
    # Load data
    X, y, modalities, feature_dims = load_synthetic_npz(args.data_path)
    num_classes = int(np.max(y)) + 1
    # Determine input dims (similar logic to training script)
    if args.uniform_modalities:
        split_dim = X.shape[1] // len(modalities)
        input_dims = [split_dim for _ in modalities]
    else:
        input_dims = feature_dims
    device = torch.device('cuda' if args.use_gpu and torch.cuda.is_available() else 'cpu')
    model = load_model(
        args.model_path, input_dims, num_classes,
        latent_dim_mot=args.latent_dim_mot,
        latent_dim_emo=args.latent_dim_emo,
        num_components=args.num_components,
        hidden_dim=args.hidden_dim,
        device=device
    )
    results = evaluate_model(model, X, y, batch_size=args.batch_size, device=device)
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall   : {results['recall']:.4f}")
    print(f"F1 score : {results['f1']:.4f}")
    # Plot confusion matrix
    if args.plot_cm:
        cm = results['confusion_matrix']
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, colorbar=False)
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        cm_path = args.cm_path
        plt.savefig(cm_path)
        print(f"Confusion matrix saved to {cm_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a trained DPNB model.')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the saved model (.pt file).')
    parser.add_argument('--data_path', type=str, default='data/synthetic_data.npz',
                        help='Path to the .npz data file.')
    parser.add_argument('--latent_dim_mot', type=int, default=16)
    parser.add_argument('--latent_dim_emo', type=int, default=16)
    parser.add_argument('--num_components', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--use_gpu', action='store_true', help='Use GPU if available.')
    parser.add_argument('--uniform_modalities', action='store_true',
                        help='Assume modalities have equal dimensionality.')
    parser.add_argument('--plot_cm', action='store_true', help='Plot and save confusion matrix.')
    parser.add_argument('--cm_path', type=str, default='confusion_matrix.png', help='Path to save confusion matrix plot.')
    args = parser.parse_args()
    main(args)