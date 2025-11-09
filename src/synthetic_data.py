"""
Synthetic data generator for the multimodal VR emotion project.

This script produces a self‑contained multimodal data set emulating the
characteristics described in the paper: six modalities (EEG, EMG, EDA, HR,
Respiration and fNIRS), a latent motion state and a latent emotion state,
nonlinear mappings to modality-specific feature vectors, and multiple emotion
classes.  The resulting data set is saved in NumPy's `.npz` format and can be
used to train and evaluate the models in this repository.
"""

from __future__ import annotations

import argparse
import numpy as np
from typing import List


def generate_synthetic_data(
    num_samples: int = 1000,
    latent_dim_mot: int = 8,
    latent_dim_emo: int = 8,
    num_components_mot: int = 5,
    num_components_emo: int = 5,
    feature_dims: List[int] | None = None,
    noise_std: float = 0.1,
    random_seed: int = 42
    ) -> tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Generate a synthetic multimodal data set.

    Parameters
    ----------
    num_samples : int
        Number of samples to generate.
    latent_dim_mot : int
        Dimensionality of the motion latent state.
    latent_dim_emo : int
        Dimensionality of the emotion latent state.
    num_components_mot : int
        Number of Dirichlet‑process components used to approximate the motion
        latent distribution.
    num_components_emo : int
        Number of components for the emotion latent distribution.
    feature_dims : list of int, optional
        Feature dimensionality of each modality; if None, defaults to
        [128, 20, 26, 23, 23, 12] as reported in the paper【3†L82-L92】.
    noise_std : float
        Standard deviation of Gaussian noise added to each modality.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    features : np.ndarray
        Concatenated feature vectors across modalities.
    labels : np.ndarray
        Integer emotion class labels.
    modalities : list of str
        Names of modalities in the same order as the feature concatenation.
    feature_dims : list of int
        Dimensionality of each modality’s feature vector.
    """
    rng = np.random.default_rng(random_seed)
    if feature_dims is None:
        feature_dims = [128, 20, 26, 23, 23, 12]
    modalities = ['EEG', 'EMG', 'EDA', 'HR', 'RESP', 'fNIRS']
    assert len(feature_dims) == len(modalities), (
        "feature_dims must have length equal to the number of modalities"
    )
    num_modalities = len(feature_dims)

    # Sample mixture weights for motion and emotion using a symmetric Dirichlet
    # distribution (Dirichlet process approximation).  Concentration is 1.0 for
    # simplicity.
    alpha_mot = np.ones(num_components_mot)
    alpha_emo = np.ones(num_components_emo)
    weights_mot = rng.dirichlet(alpha_mot)
    weights_emo = rng.dirichlet(alpha_emo)

    # Sample component means and covariances for motion and emotion latent spaces
    mu_mot = rng.normal(size=(num_components_mot, latent_dim_mot)) * 0.5
    mu_emo = rng.normal(size=(num_components_emo, latent_dim_emo)) * 0.5
    # Use diagonal covariance with random scales in [0.5, 1.5]
    sigma_mot = rng.uniform(0.5, 1.5, size=(num_components_mot, latent_dim_mot))
    sigma_emo = rng.uniform(0.5, 1.5, size=(num_components_emo, latent_dim_emo))

    # Generate modality‑specific projection matrices to map latents to features
    A_mot = [rng.normal(scale=1.0 / np.sqrt(latent_dim_mot), size=(d, latent_dim_mot))
             for d in feature_dims]
    B_emo = [rng.normal(scale=1.0 / np.sqrt(latent_dim_emo), size=(d, latent_dim_emo))
             for d in feature_dims]
    # Nonlinear activation functions: apply tanh after linear combination

    features = np.zeros((num_samples, sum(feature_dims)), dtype=np.float32)
    labels = np.zeros(num_samples, dtype=np.int64)

    start_indices = np.cumsum([0] + feature_dims[:-1])
    for i in range(num_samples):
        # Draw motion latent component and sample latent vector
        k_mot = rng.choice(num_components_mot, p=weights_mot)
        z_mot = rng.normal(mu_mot[k_mot], sigma_mot[k_mot])
        # Draw emotion latent component and sample latent vector
        k_emo = rng.choice(num_components_emo, p=weights_emo)
        z_emo = rng.normal(mu_emo[k_emo], sigma_emo[k_emo])
        # Assign label equal to the emotion component index (wrap around)
        label = k_emo % num_components_emo
        labels[i] = label
        # Generate modality features
        for m in range(num_modalities):
            d = feature_dims[m]
            idx = start_indices[m]
            # Linear mapping
            x_mot = A_mot[m] @ z_mot
            x_emo = B_emo[m] @ z_emo
            x = np.tanh(x_mot + x_emo)  # nonlinearity
            x = x + rng.normal(scale=noise_std, size=d)
            features[i, idx:idx + d] = x.astype(np.float32)
    return features, labels, modalities, feature_dims


def main(args: argparse.Namespace) -> None:
    features, labels, modalities, feature_dims = generate_synthetic_data(
        num_samples=args.num_samples,
        latent_dim_mot=args.latent_dim_mot,
        latent_dim_emo=args.latent_dim_emo,
        num_components_mot=args.num_components_mot,
        num_components_emo=args.num_components_emo,
        noise_std=args.noise_std,
        random_seed=args.random_seed
    )
    # Save to .npz
    np.savez(
        args.out_path,
        features=features,
        labels=labels,
        modalities=np.array(modalities, dtype=object),
        feature_dims=np.array(feature_dims, dtype=np.int64)
    )
    print(f"Saved synthetic data set with {features.shape[0]} samples to {args.out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic multimodal data.')
    parser.add_argument('--out_path', type=str, default='data/synthetic_data.npz',
                        help='Path to save the generated data set.')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples to generate.')
    parser.add_argument('--latent_dim_mot', type=int, default=8,
                        help='Dimensionality of the motion latent state.')
    parser.add_argument('--latent_dim_emo', type=int, default=8,
                        help='Dimensionality of the emotion latent state.')
    parser.add_argument('--num_components_mot', type=int, default=5,
                        help='Number of mixture components for the motion latent.')
    parser.add_argument('--num_components_emo', type=int, default=5,
                        help='Number of mixture components for the emotion latent.')
    parser.add_argument('--noise_std', type=float, default=0.1,
                        help='Standard deviation of Gaussian noise added to features.')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility.')
    args = parser.parse_args()
    main(args)