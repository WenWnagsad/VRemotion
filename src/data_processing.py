"""
Data loading and preprocessing utilities for the multimodal VR emotion project.

This module contains helper functions to load the synthetic data set included in the
repository and to parse the DEAP data set when available.  It also provides basic
feature extraction routines for raw physiological signals.  For the synthetic data
set, the features are already pre‑computed.  For DEAP or other data sources,
`extract_features_from_signals` can be used to compute simple time and frequency
features.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional


def load_synthetic_npz(path: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Load the synthetic data set from a .npz file.

    The .npz file is expected to contain the arrays `features` and `labels`, and a
    list of modality names under the key `modalities`.  Features should be
    concatenated across modalities along axis 1.

    Parameters
    ----------
    path : str
        Path to the .npz file.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Integer labels (0‑based indices for emotion classes).
    modalities : list of str
        Names of the modalities in the order they appear in the feature matrix.
    """
    data = np.load(path, allow_pickle=True)
    X = data['features'].astype(np.float32)
    y = data['labels'].astype(np.int64)
    modalities = data.get('modalities', None)
    feature_dims = data.get('feature_dims', None)
    if modalities is not None:
        modalities = modalities.tolist()
    else:
        modalities = ['EEG', 'EMG', 'EDA', 'HR', 'RESP', 'fNIRS']
    if feature_dims is not None:
        dims = feature_dims.tolist()
    else:
        # Default dimensions from Table 1 of the paper
        dims = [128, 20, 26, 23, 23, 12]
    return X, y, modalities, dims


def load_deap_data(directory: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load DEAP features from a directory of preprocessed files.

    This function assumes that each trial has been preprocessed into a feature
    vector and stored as a .npy file.  The file names should contain the
    participant ID and trial index.  A separate CSV file named `labels.csv`
    should provide the emotion labels for each trial.  You will need to
    adapt this function to match your own data storage convention.

    Parameters
    ----------
    directory : str
        Path to the directory containing `.npy` feature files and a
        `labels.csv` file.

    Returns
    -------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    modalities : list of str
        Names of modalities.
    """
    feature_files = [f for f in os.listdir(directory) if f.endswith('.npy')]
    feature_files.sort()
    features = []
    # Assume label file has columns: filename,label
    label_path = os.path.join(directory, 'labels.csv')
    labels_df = pd.read_csv(label_path)
    label_map = dict(zip(labels_df['filename'], labels_df['label']))
    for fname in feature_files:
        data = np.load(os.path.join(directory, fname)).astype(np.float32)
        features.append(data)
    X = np.stack(features)
    y = np.array([label_map[fname] for fname in feature_files], dtype=np.int64)
    # Attempt to load modality names from a metadata file if present
    modality_file = os.path.join(directory, 'modalities.txt')
    if os.path.exists(modality_file):
        with open(modality_file, 'r', encoding='utf-8') as f:
            modalities = [line.strip() for line in f if line.strip()]
    else:
        # Use default names
        modalities = ['EEG', 'EMG', 'EDA', 'HR', 'RESP', 'fNIRS']
    return X, y, modalities


def extract_features_from_signals(
    signals: Dict[str, np.ndarray],
    sampling_rates: Dict[str, int],
    window_length: float = 2.0
) -> Tuple[np.ndarray, List[str]]:
    """Compute simple time and frequency features from raw physiological signals.

    This function divides the signal into non‑overlapping windows and computes
    summary statistics such as mean, standard deviation and root‑mean‑square
    amplitude in the time domain, and band powers in the frequency domain.
    The output features are concatenated across modalities.

    Parameters
    ----------
    signals : dict
        Dictionary mapping modality names to 1‑D numpy arrays of shape
        (n_samples,).
    sampling_rates : dict
        Sampling rates in Hz for each modality.
    window_length : float
        Window length in seconds for feature extraction.

    Returns
    -------
    features : np.ndarray
        1‑D feature vector comprising all extracted features.
    feature_names : list of str
        Names corresponding to each feature in the output vector.
    """
    all_features: List[float] = []
    feature_names: List[str] = []
    for modality, signal in signals.items():
        fs = sampling_rates.get(modality, None)
        if fs is None:
            raise ValueError(f"Missing sampling rate for modality {modality}")
        # Ensure the signal is a 1‑D array
        signal = np.asarray(signal).flatten()
        window_size = int(window_length * fs)
        n_windows = max(1, len(signal) // window_size)
        # Compute features for each window and average them
        t_means = []
        t_stds = []
        t_rms = []
        f_powers = []
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            segment = signal[start:end]
            if segment.size == 0:
                continue
            # Time‑domain features
            t_means.append(np.mean(segment))
            t_stds.append(np.std(segment))
            t_rms.append(np.sqrt(np.mean(segment ** 2)))
            # Frequency‑domain features: compute FFT and power in bands
            # Avoid using seaborn; compute manually
            freqs = np.fft.rfftfreq(len(segment), d=1.0 / fs)
            spectrum = np.abs(np.fft.rfft(segment)) ** 2
            # Define arbitrary bands: 0–4 Hz, 4–8 Hz, 8–13 Hz, 13–30 Hz, 30–45 Hz
            bands = [(0, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
            band_powers = []
            for low, high in bands:
                idx = np.logical_and(freqs >= low, freqs < high)
                band_powers.append(np.sum(spectrum[idx]))
            f_powers.append(band_powers)
        # Aggregate features over windows
        t_mean = float(np.mean(t_means))
        t_std = float(np.mean(t_stds))
        t_rms_mean = float(np.mean(t_rms))
        band_means = np.mean(f_powers, axis=0) if f_powers else [0] * 5
        modality_features = [t_mean, t_std, t_rms_mean] + band_means.tolist()
        modality_names = [
            f"{modality}_time_mean",
            f"{modality}_time_std",
            f"{modality}_time_rms",
            f"{modality}_band0_4Hz",
            f"{modality}_band4_8Hz",
            f"{modality}_band8_13Hz",
            f"{modality}_band13_30Hz",
            f"{modality}_band30_45Hz",
        ]
        all_features.extend(modality_features)
        feature_names.extend(modality_names)
    features = np.asarray(all_features, dtype=np.float32)
    return features, feature_names