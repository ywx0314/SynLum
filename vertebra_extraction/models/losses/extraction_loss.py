# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Supervised extraction objective for five grayscale vertebra images."""
from torch.nn import functional as F

from .ncc_loss import NCCLoss


def compute_extraction_loss(prediction, target):
    """Average NCC, MSE and grayscale soft Dice over the L1–L5 channels."""
    if prediction.ndim != 4 or prediction.shape != target.shape or prediction.shape[1] != 5:
        raise ValueError("Expected matching [B, 5, H, W] predictions and targets.")
    prediction = prediction.float().clamp(0.0, 1.0)
    target = target.float()

    ncc_loss = NCCLoss()(prediction, target)
    mse = F.mse_loss(prediction, target)
    dims = (0, 2, 3)
    intersection = (prediction * target).sum(dim=dims)
    squared_mass = prediction.square().sum(dim=dims) + target.square().sum(dim=dims)
    eps = 1e-8
    dice = ((2 * intersection + eps) / (squared_mass + eps)).mean()
    return 60 * ncc_loss + 15000 * mse + 20 * (1 - dice)
