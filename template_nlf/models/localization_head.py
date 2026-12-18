# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Decode 2D locations and relative 3D offsets using shared vertex kernels."""
from torch import nn
from torch.nn import functional as F

from . import coordinate_decoding, tensor_ops


class DynamicLocalizationHead(nn.Module):
    def __init__(self, weight_field, feature_channels, depth_bins, image_side, stride=32):
        super().__init__()
        self.weight_field = weight_field
        self.feature_channels = feature_channels
        self.depth_bins = depth_bins
        self.image_side = image_side
        self.stride = stride

    def forward(self, features_2d, features_3d):
        """Return AP/LAT pixels [B, 2, N, 2] and offsets [B, N, 3] in mm."""
        packed = self.weight_field().to(features_3d.dtype)
        packed = packed.reshape(-1, self.feature_channels + 1, self.depth_bins)
        kernels = packed[:, :-1].transpose(1, 2).reshape(-1, self.feature_channels, 1, 1)
        bias = packed[:, -1].reshape(-1)

        logits_3d = F.conv2d(features_3d, kernels, bias).float().unflatten(1, (-1, self.depth_bins))
        relative_3d = tensor_ops.decode_heatmap(
            tensor_ops.softmax(logits_3d, dim=[4, 3, 2]), dim=[4, 3, 2]
        )

        # Aggregate depth logits before applying the per-view spatial softmax.
        logits_2d = F.conv2d(features_2d.flatten(0, 1), kernels, bias).float()
        logits_2d = logits_2d.unflatten(1, (-1, self.depth_bins)).sum(dim=2)
        coords_2d = tensor_ops.decode_heatmap2d(tensor_ops.softmax(logits_2d, dim=[3, 2]))
        pixels = coordinate_decoding.heatmap_to_image(
            coords_2d, self.image_side, self.stride, centered_stride=True
        )
        return pixels, coordinate_decoding.heatmap_to_metric(relative_3d)
