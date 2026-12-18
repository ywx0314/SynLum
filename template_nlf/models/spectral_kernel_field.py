# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Fixed Laplace–Beltrami encoding and per-vertex dynamic kernels."""
import torch
from torch import nn


def spectral_embedding(eigenvalues, eigenvectors, *, modes=1024):
    """Encode sorted eigenpairs, skipping the constant first mode."""
    if modes < 1 or eigenvalues.ndim != 1 or eigenvalues.numel() < modes + 1:
        raise ValueError("Expected the constant mode and the requested nontrivial eigenvalues.")
    if eigenvectors.ndim != 2 or eigenvectors.shape[1] != eigenvalues.numel():
        raise ValueError("Expected one eigenvector column per eigenvalue.")
    if not eigenvectors.shape[0]:
        raise ValueError("Expected a nonempty template.")
    values = eigenvalues[1:modes + 1].to(eigenvectors.device)
    vectors = eigenvectors[:, 1:modes + 1]
    if not torch.isfinite(values).all() or not (values > 0).all() or not torch.isfinite(vectors).all():
        raise ValueError("Nontrivial modes must be finite with positive eigenvalues.")
    return (0.1 * vectors * values.rsqrt()).float()


class SpectralKernelField(nn.Module):
    def __init__(self, encoding, feature_channels=512, depth_bins=16, hidden_dim=384):
        super().__init__()
        self.register_buffer("fixed_posenc", encoding.detach().clone())
        self.pred_mlp = nn.Sequential(
            nn.Linear(encoding.shape[1], hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, (feature_channels + 1) * depth_bins),
        )

    def forward(self):
        """Return packed kernel and bias coefficients in template vertex order."""
        return self.pred_mlp(self.fixed_posenc)
