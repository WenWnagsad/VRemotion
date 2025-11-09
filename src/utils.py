"""
General utility functions for the VR emotion fusion project.

This module provides helper functions for computing classification metrics and
plotting confusion matrices.  It avoids importing seaborn and uses matplotlib
directly, in accordance with the project guidelines.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute accuracy, precision, recall and F1 score (weighted)."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                          title: str = 'Confusion Matrix', save_path: str | None = None) -> None:
    """Plot and optionally save a confusion matrix using matplotlib."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap=None)  # avoid specifying colour maps explicitly
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)