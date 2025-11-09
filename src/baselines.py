"""
Baseline models for multimodal emotion recognition.

This script provides implementations of several baseline algorithms described in
the paper, including classical machine‑learning methods (SVM, Random Forest,
K‑Nearest Neighbour, XGBoost) and simplified deep models (CNN–LSTM, ResNet,
BiGRU, Transformer and Multi‑Head Attention).  Each model can be trained and
evaluated on the synthetic data set provided in this repository or on a
user‑supplied data set loaded from a NumPy `.npz` file.
"""

from __future__ import annotations

import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import warnings

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

import math


def load_npz_data(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    X = data['features'].astype(np.float32)
    y = data['labels'].astype(np.int64)
    return X, y


# -------------- Deep baseline models ----------------

class CNNLSTM(nn.Module):
    """A simple 1D CNN followed by an LSTM for classification."""
    def __init__(self, input_dim: int, num_classes: int, conv_channels: int = 64, lstm_hidden: int = 64):
        super().__init__()
        # Convolution interprets the feature vector as a 1‑D sequence of length input_dim
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=conv_channels, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(in_channels=conv_channels, out_channels=conv_channels, kernel_size=5, padding=2)
        self.lstm = nn.LSTM(input_size=conv_channels, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape (B, D)
        x = x.unsqueeze(1)  # (B, 1, D)
        x = self.pool(F.relu(self.conv1(x)))  # (B, C, D/2)
        x = self.pool(F.relu(self.conv2(x)))  # (B, C, D/4)
        # Transpose for LSTM: (B, L, C)
        x = x.transpose(1, 2)
        # LSTM returns output for each time step and hidden state
        output, (h_n, _) = self.lstm(x)
        # Use final hidden state for classification
        logits = self.fc(h_n[-1])
        return logits


class SimpleResNet(nn.Module):
    """A shallow residual network for classification."""
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        # Residual connection
        h2 = F.relu(self.fc2(h))
        h = h + h2
        logits = self.fc3(h)
        return logits


class BiGRUModel(nn.Module):
    """Bidirectional GRU model treating the feature vector as a sequence."""
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Linear(1, hidden_dim)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hidden_dim, num_classes)
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape (B, D); we treat each scalar as a token
        x = x.unsqueeze(-1)  # (B, D, 1)
        x = self.embedding(x)  # (B, D, H)
        output, h_n = self.gru(x)  # output shape (B, D, 2H)
        # Use mean pooling across sequence dimension
        h_mean = output.mean(dim=1)  # (B, 2H)
        logits = self.fc(h_mean)
        return logits


class TransformerModel(nn.Module):
    """Simplified Transformer encoder for classification."""
    def __init__(self, input_dim: int, num_classes: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.embedding = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape (B, D)
        x = x.unsqueeze(-1)  # (B, D, 1)
        x = self.embedding(x)  # (B, D, d_model)
        # Add positional encoding: simple sinusoidal encoding
        pos = torch.arange(0, self.input_dim, dtype=torch.float32, device=x.device)
        pos = pos.unsqueeze(0).unsqueeze(-1)
        # Sinusoidal encoding with period 10000
        div_term = torch.exp(torch.arange(0, self.embedding.out_features, 2, dtype=torch.float32, device=x.device) * -(math.log(10000.0) / self.embedding.out_features))
        pe = torch.zeros_like(x)
        pe[..., 0::2] = torch.sin(pos * div_term)
        pe[..., 1::2] = torch.cos(pos * div_term)
        x = x + pe
        x = self.encoder(x)  # (B, D, d_model)
        # Mean pool over sequence
        h = x.mean(dim=1)  # (B, d_model)
        logits = self.fc(h)
        return logits


class MultiHeadAttentionModel(nn.Module):
    """Multi‑head attention classifier."""
    def __init__(self, input_dim: int, num_classes: int, d_model: int = 64, num_heads: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.q_proj = nn.Linear(input_dim, d_model)
        self.k_proj = nn.Linear(input_dim, d_model)
        self.v_proj = nn.Linear(input_dim, d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape (B, D); we treat it as a sequence of length 1 with D features
        # Project to queries, keys and values (single token)
        # For multihead attention we need sequence length >1; here we create a trivial sequence of length 1
        q = self.q_proj(x).unsqueeze(1)  # (B, 1, d_model)
        k = self.k_proj(x).unsqueeze(1)
        v = self.v_proj(x).unsqueeze(1)
        out, _ = self.attn(q, k, v)  # (B, 1, d_model)
        logits = self.fc(out.squeeze(1))
        return logits


def train_torch_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray, epochs: int = 30,
                      batch_size: int = 64, lr: float = 1e-3, use_gpu: bool = False) -> dict:
    """Train a PyTorch model on the provided data and return performance metrics."""
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    model.to(device)
    # Create data loaders
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
    # Evaluate
    model.eval()
    y_pred = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            y_pred.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(y_pred)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def run_baseline(model_name: str, X: np.ndarray, y: np.ndarray, test_ratio: float = 0.3,
                 epochs: int = 30, batch_size: int = 64, lr: float = 1e-3,
                 use_gpu: bool = False) -> dict:
    """Dispatch function to train and evaluate a baseline model."""
    # Train/test split
    n = X.shape[0]
    idx = np.random.permutation(n)
    split = int(n * (1 - test_ratio))
    train_idx, test_idx = idx[:split], idx[split:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model_name = model_name.lower()
    if model_name == 'svm':
        clf = SVC(kernel='rbf', gamma='scale', C=1.0)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        return {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    elif model_name == 'rf':
        clf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        return {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    elif model_name == 'knn':
        clf = KNeighborsClassifier(n_neighbors=5)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        return {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    elif model_name == 'xgboost':
        if XGBClassifier is None:
            warnings.warn('xgboost is not installed; skipping XGBoost baseline.')
            return {'accuracy': float('nan'), 'precision': float('nan'), 'recall': float('nan'), 'f1': float('nan')}
        # Use a small number of trees for demonstration
        clf = XGBClassifier(max_depth=4, n_estimators=100, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, use_label_encoder=False, eval_metric='mlogloss')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        return {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    elif model_name == 'cnn_lstm':
        model = CNNLSTM(input_dim=X.shape[1], num_classes=len(np.unique(y)))
        return train_torch_model(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size, lr=lr, use_gpu=use_gpu)
    elif model_name == 'resnet':
        model = SimpleResNet(input_dim=X.shape[1], num_classes=len(np.unique(y)))
        return train_torch_model(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size, lr=lr, use_gpu=use_gpu)
    elif model_name == 'bigrunet' or model_name == 'bigru':
        model = BiGRUModel(input_dim=X.shape[1], num_classes=len(np.unique(y)))
        return train_torch_model(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size, lr=lr, use_gpu=use_gpu)
    elif model_name == 'transformer':
        # To use math functions: import math locally to avoid NameError
        import math
        model = TransformerModel(input_dim=X.shape[1], num_classes=len(np.unique(y)))
        return train_torch_model(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size, lr=lr, use_gpu=use_gpu)
    elif model_name == 'multihead':
        model = MultiHeadAttentionModel(input_dim=X.shape[1], num_classes=len(np.unique(y)))
        return train_torch_model(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size, lr=lr, use_gpu=use_gpu)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def main(args: argparse.Namespace) -> None:
    X, y = load_npz_data(args.data_path)
    # Normalise features using z‑scores for classical baselines
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    print(f"Loaded data: {X.shape[0]} samples, {X.shape[1]} features")
    for model_name in args.models:
        print(f"\nTraining baseline: {model_name}")
        metrics = run_baseline(model_name, X_std, y, test_ratio=args.test_ratio,
                               epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                               use_gpu=args.use_gpu)
        print(f"Results for {model_name}:")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1 score : {metrics['f1']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run baseline models for multimodal emotion recognition.')
    parser.add_argument('--data_path', type=str, default='data/synthetic_data.npz',
                        help='Path to the .npz data file containing features and labels.')
    parser.add_argument('--models', type=str, nargs='+', default=['svm', 'rf', 'knn', 'xgboost'],
                        help='List of models to run.  Options: svm, rf, knn, xgboost, cnn_lstm, resnet, bigru, transformer, multihead.')
    parser.add_argument('--test_ratio', type=float, default=0.3, help='Fraction of data for testing.')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs for deep baselines.')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for deep baselines.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate for deep baselines.')
    parser.add_argument('--use_gpu', action='store_true', help='Use GPU for deep baselines if available.')
    args = parser.parse_args()
    main(args)