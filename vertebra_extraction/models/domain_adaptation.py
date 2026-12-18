# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Feature-domain classifier and the DANN gradient-reversal schedule.

The coefficient follows Ganin et al., JMLR 2016, 17(59):1-35.
The manuscript uses this schedule; the schedule is not original to it.
See THIRD_PARTY_NOTICES.md.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None

def gradient_reversal_coefficient(progress):
    return 2 / (1 + math.exp(-10 * progress)) - 1

class FeatureDomainDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(256, 256, 3, 2, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(256, 128, 3, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = spectral_norm(nn.Linear(128, 2))

    def forward(self, features):
        return self.classifier(self.features(features).flatten(1))


def domain_ce_loss(source_logits, target_logits):
    """Average binary domain classification losses with equal domain weight."""
    source_labels = source_logits.new_zeros(source_logits.shape[0], dtype=torch.long)
    target_labels = target_logits.new_ones(target_logits.shape[0], dtype=torch.long)
    return 0.5 * (
        F.cross_entropy(source_logits, source_labels)
        + F.cross_entropy(target_logits, target_labels)
    )
