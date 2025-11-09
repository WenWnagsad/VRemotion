"""
Model definitions for the deep nonparametric Bayesian multimodal sensor fusion project.

This module implements a neural network that jointly models motion and emotion
latent states using a truncated Dirichlet‑process mixture of Gaussians and
reconstructs modality‑specific features via separate decoders.  A classifier
head maps the emotion latent to a categorical emotion label.  Training is
performed via stochastic variational inference, approximating the KL divergence
between the variational posterior and the mixture prior using Monte‑Carlo
sampling.
"""

from __future__ import annotations

import math
from typing import List, Tuple, Dict
import torch
from torch import nn
import torch.nn.functional as F


class DPNBNet(nn.Module):
    """Deep nonparametric Bayesian fusion model.

    Parameters
    ----------
    input_dims : list of int
        List of feature dimensionalities for each modality.  The order should
        correspond to the order in which features are concatenated in the
        training data.
    num_classes : int
        Number of emotion classes.
    latent_dim_mot : int
        Dimensionality of the motion latent variable.
    latent_dim_emo : int
        Dimensionality of the emotion latent variable.
    num_components : int
        Number of mixture components used to approximate the Dirichlet process.
    hidden_dim : int
        Hidden dimension for the encoder and decoder networks.
    """

    def __init__(
        self,
        input_dims: List[int],
        num_classes: int = 5,
        latent_dim_mot: int = 16,
        latent_dim_emo: int = 16,
        num_components: int = 10,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.total_dim = sum(input_dims)
        self.num_classes = num_classes
        self.latent_dim_mot = latent_dim_mot
        self.latent_dim_emo = latent_dim_emo
        self.num_components = num_components
        self.hidden_dim = hidden_dim

        # Encoder: maps input features to parameters of q(z_mot) and q(z_emo)
        # Use a simple two‑layer feedforward network
        enc_hidden = hidden_dim
        self.encoder = nn.Sequential(
            nn.Linear(self.total_dim, enc_hidden),
            nn.ReLU(),
            nn.Linear(enc_hidden, enc_hidden),
            nn.ReLU(),
        )
        # Output layers for motion latent
        self.fc_mu_mot = nn.Linear(enc_hidden, latent_dim_mot)
        self.fc_logvar_mot = nn.Linear(enc_hidden, latent_dim_mot)
        # Output layers for emotion latent
        self.fc_mu_emo = nn.Linear(enc_hidden, latent_dim_emo)
        self.fc_logvar_emo = nn.Linear(enc_hidden, latent_dim_emo)

        # Decoders: one per modality.  Each takes concatenated latent vectors
        # (z_mot, z_emo) and outputs modality‑specific reconstruction.
        self.decoders = nn.ModuleList()
        for d in input_dims:
            self.decoders.append(
                nn.Sequential(
                    nn.Linear(latent_dim_mot + latent_dim_emo, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, d),
                )
            )

        # Classification head: maps z_emo to logits over emotion classes
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim_emo, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

        # Mixture parameters for motion latent
        self.logits_mot = nn.Parameter(torch.zeros(num_components))  # unnormalised weights
        self.mu_mot = nn.Parameter(torch.randn(num_components, latent_dim_mot) * 0.05)
        self.log_sigma_mot = nn.Parameter(torch.zeros(num_components, latent_dim_mot))
        # Mixture parameters for emotion latent
        self.logits_emo = nn.Parameter(torch.zeros(num_components))
        self.mu_emo = nn.Parameter(torch.randn(num_components, latent_dim_emo) * 0.05)
        self.log_sigma_emo = nn.Parameter(torch.zeros(num_components, latent_dim_emo))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode input features into parameters of the variational distributions.

        Returns
        -------
        mu_mot, logvar_mot, mu_emo, logvar_emo : torch.Tensor
            Means and log variances for the motion and emotion latent variables.
        """
        h = self.encoder(x)
        mu_mot = self.fc_mu_mot(h)
        logvar_mot = self.fc_logvar_mot(h)
        mu_emo = self.fc_mu_emo(h)
        logvar_emo = self.fc_logvar_emo(h)
        return mu_mot, logvar_mot, mu_emo, logvar_emo

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: sample from N(mu, exp(logvar))."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z_mot: torch.Tensor, z_emo: torch.Tensor) -> List[torch.Tensor]:
        """Reconstruct modality features from latent variables."""
        z = torch.cat([z_mot, z_emo], dim=-1)
        recons = []
        for decoder in self.decoders:
            recons.append(decoder(z))
        return recons

    def classify(self, z_emo: torch.Tensor) -> torch.Tensor:
        """Compute class logits from the emotion latent."""
        return self.classifier(z_emo)

    def mixture_log_prob(self, z: torch.Tensor, logits: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
        """Compute log probability of samples under a mixture of diagonal Gaussians.

        Parameters
        ----------
        z : torch.Tensor, shape (batch_size, latent_dim)
            Latent samples.
        logits : torch.Tensor, shape (num_components,)
            Unnormalised log weights of the mixture.
        mu : torch.Tensor, shape (num_components, latent_dim)
            Means of the mixture components.
        log_sigma : torch.Tensor, shape (num_components, latent_dim)
            Log standard deviations (elementwise) of the mixture components.

        Returns
        -------
        log_prob : torch.Tensor, shape (batch_size,)
            Log probability log p(z) for each sample.
        """
        # Normalised mixture weights via softmax
        weights = F.softmax(logits, dim=0)  # shape (num_components,)
        # Expand to match batch
        # z shape (B, D)
        B, D = z.shape
        K = mu.shape[0]
        # Compute log probability of z under each component
        # For each component, compute log N(z | mu_k, sigma_k)
        # We'll compute broadcast: z -> (B, 1, D), mu -> (1, K, D)
        z_expand = z.unsqueeze(1)  # (B, 1, D)
        mu_expand = mu.unsqueeze(0)  # (1, K, D)
        log_sigma_expand = log_sigma.unsqueeze(0)  # (1, K, D)
        sigma_expand = torch.exp(log_sigma_expand)
        # Compute log N: -0.5 * [ ((z - mu)/sigma)^2 + log(2*pi*sigma^2) ] sum over D
        diff = (z_expand - mu_expand) / (sigma_expand + 1e-8)
        # Quadratic term
        quad = -0.5 * torch.sum(diff ** 2, dim=-1)  # (B, K)
        # Normalisation term
        log_norm = -0.5 * torch.sum(2.0 * log_sigma_expand + math.log(2.0 * math.pi), dim=-1)  # (1, K)
        log_comp = quad + log_norm  # (B, K)
        # Add log weights and logsumexp over components
        log_weight = torch.log(weights + 1e-12)  # (K,)
        log_prob_components = log_comp + log_weight.unsqueeze(0)  # (B, K)
        # log p(z) = logsumexp_k p_k
        log_prob = torch.logsumexp(log_prob_components, dim=1)  # (B,)
        return log_prob

    def gaussian_log_prob(self, z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Compute log probability of z under a diagonal Gaussian q(z|x)."""
        # z, mu, logvar are shape (B, D)
        return -0.5 * torch.sum(((z - mu) ** 2) / torch.exp(logvar) + logvar + math.log(2.0 * math.pi), dim=-1)

    def forward(self, x: torch.Tensor, sample: bool = True) -> Dict[str, torch.Tensor]:
        """Perform a forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor, shape (batch_size, total_dim)
            Input feature vectors.
        sample : bool
            Whether to sample from q(z|x) or use the mean.

        Returns
        -------
        dict with keys:
        - 'mu_mot', 'logvar_mot', 'mu_emo', 'logvar_emo': parameters of q
        - 'z_mot', 'z_emo': latent samples
        - 'recons': list of reconstructed modality features
        - 'logits': class logits
        """
        mu_mot, logvar_mot, mu_emo, logvar_emo = self.encode(x)
        if sample:
            z_mot = self.reparameterize(mu_mot, logvar_mot)
            z_emo = self.reparameterize(mu_emo, logvar_emo)
        else:
            z_mot = mu_mot
            z_emo = mu_emo
        recons = self.decode(z_mot, z_emo)
        logits = self.classify(z_emo)
        return {
            'mu_mot': mu_mot,
            'logvar_mot': logvar_mot,
            'mu_emo': mu_emo,
            'logvar_emo': logvar_emo,
            'z_mot': z_mot,
            'z_emo': z_emo,
            'recons': recons,
            'logits': logits,
        }

    def loss_function(
        self,
        x: torch.Tensor,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        recon_scale: float = 1.0,
        kl_scale: float = 1.0,
        clf_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the ELBO loss for a batch.

        The loss comprises three terms: reconstruction error, KL divergence for
        the motion and emotion latents, and classification loss.

        Parameters
        ----------
        x : torch.Tensor
            Input data of shape (batch_size, total_dim).
        outputs : dict
            Dictionary returned by the forward method.
        targets : torch.Tensor
            Ground‑truth labels for emotion classes.
        recon_scale, kl_scale, clf_scale : float
            Scaling factors for the reconstruction, KL and classification
            components of the loss.

        Returns
        -------
        loss : torch.Tensor
            Scalar loss value.
        metrics : dict
            Dictionary of individual loss terms and accuracy.
        """
        mu_mot = outputs['mu_mot']
        logvar_mot = outputs['logvar_mot']
        mu_emo = outputs['mu_emo']
        logvar_emo = outputs['logvar_emo']
        z_mot = outputs['z_mot']
        z_emo = outputs['z_emo']
        recons = outputs['recons']
        logits = outputs['logits']

        # Reconstruction loss: mean squared error per modality
        # x is concatenated; we split according to input_dims
        recon_loss = 0.0
        start = 0
        for idx, d in enumerate(self.input_dims):
            recon = recons[idx]
            target = x[:, start:start + d]
            recon_loss += F.mse_loss(recon, target, reduction='mean')
            start += d
        # KL divergences for motion and emotion latents
        # KL = E_q[log q(z) - log p(z)]
        # Monte‑Carlo estimate: sample z from q and evaluate log densities
        # Compute log q for each sample
        log_q_mot = self.gaussian_log_prob(z_mot, mu_mot, logvar_mot)  # (B,)
        log_q_emo = self.gaussian_log_prob(z_emo, mu_emo, logvar_emo)  # (B,)
        # Compute log p under mixture prior
        log_p_mot = self.mixture_log_prob(z_mot, self.logits_mot, self.mu_mot, self.log_sigma_mot)
        log_p_emo = self.mixture_log_prob(z_emo, self.logits_emo, self.mu_emo, self.log_sigma_emo)
        # KL losses
        kl_mot = torch.mean(log_q_mot - log_p_mot)
        kl_emo = torch.mean(log_q_emo - log_p_emo)
        kl_loss = kl_mot + kl_emo
        # Classification loss
        clf_loss = F.cross_entropy(logits, targets, reduction='mean')
        # Total loss
        loss = recon_scale * recon_loss + kl_scale * kl_loss + clf_scale * clf_loss
        # Compute accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == targets).float().mean().item()
        metrics = {
            'recon_loss': recon_loss.item(),
            'kl_mot': kl_mot.item(),
            'kl_emo': kl_emo.item(),
            'clf_loss': clf_loss.item(),
            'acc': acc,
        }
        return loss, metrics