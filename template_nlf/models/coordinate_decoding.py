# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Map normalized heatmap expectations to the reference coordinate systems."""


def heatmap_to_image(coords, image_side, stride, centered_stride):
    """Map normalized (x, y) to the pixel coordinates used for calibration."""
    grid_extent = ((image_side - 1) // stride + 1) * stride
    offset = stride // 2 if centered_stride else 0
    return coords * grid_extent + offset


def heatmap_to_metric(coords):
    """Map normalized (x, y, z) to offsets spanning ±50 mm per axis."""
    return (coords - 0.5) * 100
