# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Single-level template neural localization field."""
import torch
from torch import nn

from .biplanar_encoder import BiplanarImageEncoder
from .cone_beam_geometry import triangulate_from_two_views
from .localization_head import DynamicLocalizationHead
from .spectral_kernel_field import SpectralKernelField, spectral_embedding


class TemplateNeuralLocalizationField(nn.Module):
    """Decode absolute coordinates for all vertices of one fixed template."""

    def __init__(self, eigenvalues, eigenvectors, *, image_side=512, spectral_modes=1024):
        super().__init__()
        if image_side < 64 or image_side % 32:
            raise ValueError("Expected an image side of at least 64 divisible by 32.")
        self.image_side = image_side
        self.backbone = BiplanarImageEncoder(image_side=image_side)
        encoding = spectral_embedding(eigenvalues, eigenvectors, modes=spectral_modes)
        self.num_vertices = encoding.shape[0]
        channels = self.backbone.out_channels
        depth_bins = 16
        weight_field = SpectralKernelField(encoding, channels, depth_bins)
        self.heatmap_head = DynamicLocalizationHead(
            weight_field, channels, depth_bins, image_side
        )

    def forward(self, image, image_plane_vertices, light_source):
        """Map [B, 2, H, H] images and calibrated detector geometry to [B, N, 3]."""
        if image.ndim != 4 or image.shape[1:] != (2, self.image_side, self.image_side):
            raise ValueError(f"Expected [B, 2, {self.image_side}, {self.image_side}] images.")
        batch_size = image.shape[0]
        if image_plane_vertices.shape != (batch_size, 2, 4, 3):
            raise ValueError("Expected detector corners of shape [B, 2, 4, 3].")
        if light_source.shape != (batch_size, 2, 3):
            raise ValueError("Expected source positions of shape [B, 2, 3].")

        view_features, fused_features = self.backbone(image)
        pixels, offsets = self.heatmap_head(view_features, fused_features)
        corners = image_plane_vertices.to(pixels)
        sources = light_source.to(pixels)
        triangulated = triangulate_from_two_views(
            pixels[:, 0], pixels[:, 1],
            corners[:, 0], corners[:, 1],
            sources[:, 0], sources[:, 1],
            (self.image_side, self.image_side),
        )
        compensated = triangulated.mean(dim=1, keepdim=True) + offsets
        alpha = (
            torch.rand(batch_size, 1, 1, device=offsets.device, dtype=offsets.dtype)
            if self.training else 0.5
        )
        return torch.lerp(triangulated, compensated, alpha)
