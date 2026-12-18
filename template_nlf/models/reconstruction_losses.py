# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

from . import tensor_ops, cone_beam_geometry

LAPLACIAN_LOSS_WEIGHT = 0.18


def compute_spatial_vertex_loss(
    verts_gt: torch.Tensor, verts_pred: torch.Tensor, *, epsilon: float = 2e-2
) -> torch.Tensor:
    """
    Absolute 3D loss from the manuscript:
    mean(charbonnier(diff, epsilon=2e-2, dim=-1))
    """

    diff = verts_gt - verts_pred
    return torch.mean(tensor_ops.charbonnier(diff, epsilon=epsilon, dim=-1))


def compute_projection_loss(
    verts_pred: torch.Tensor,
    verts_gt: torch.Tensor,
    image_plane_vertices: torch.Tensor,
    light_source: torch.Tensor,
    *,
    image_side: int,
    projection_box_size_mm: float,
    epsilon: float = 2e-2,
) -> torch.Tensor:
    """
    Dual-view projected surface loss:
    - 两个视角投影到像素坐标
    - mean(charbonnier((coords2d_true - coords2d_pred) * scale_2d, epsilon=2e-2, dim=-1))
    - 两视角平均
    """

    # scale_2d 同 nlf_trainer：将像素差映射到毫米
    scale_2d = 1.0 / float(image_side) * float(projection_box_size_mm)

    loss2d_list = []
    image_size: Tuple[int, int] = (image_side, image_side)

    for cam_idx in range(2):
        vertices_cam = image_plane_vertices[:, cam_idx, :, :]  # [B, 4, 3]
        light_cam = light_source[:, cam_idx, :]  # [B, 3]

        coords2d_pred_cam = cone_beam_geometry.project_cone_beam_vectorized(
            coords3d=verts_pred,
            image_plane_vertices=vertices_cam,
            light_source=light_cam,
            image_size=image_size,
        )  # [B, N, 2]
        coords2d_true_cam = cone_beam_geometry.project_cone_beam_vectorized(
            coords3d=verts_gt,
            image_plane_vertices=vertices_cam,
            light_source=light_cam,
            image_size=image_size,
        )  # [B, N, 2]

        loss2d_cam = torch.mean(
            tensor_ops.charbonnier(
                (coords2d_true_cam - coords2d_pred_cam) * scale_2d,
                epsilon=epsilon,
                dim=-1,
            )
        )
        loss2d_list.append(loss2d_cam)

    return torch.stack(loss2d_list, dim=0).mean(dim=0)


def compute_kernel_weight_regularization(weight_field):
    """Mean of the squared column norms of the first MLP weight matrix."""
    return weight_field.pred_mlp[0].weight.square().sum(dim=0).mean()


@dataclass
class MeshTopology:
    """Fixed triangular mesh topology for uniform Laplacian regularization."""

    faces: torch.Tensor     # [F, 3] long
    edge_src: torch.Tensor  # [E] long, directed edge source vertices
    edge_dst: torch.Tensor  # [E] long, directed edge target vertices
    degree: torch.Tensor    # [N] float
    num_vertices: int

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "MeshTopology":
        deg = self.degree.to(device=device)
        if dtype is not None:
            deg = deg.to(dtype=dtype)
        return MeshTopology(
            faces=self.faces.to(device=device),
            edge_src=self.edge_src.to(device=device),
            edge_dst=self.edge_dst.to(device=device),
            degree=deg,
            num_vertices=int(self.num_vertices),
        )


def build_mesh_topology_from_faces(faces: np.ndarray | torch.Tensor) -> MeshTopology:
    """Build directed adjacency and vertex degrees from template faces [F, 3]."""
    if isinstance(faces, torch.Tensor):
        faces_np = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        faces_np = np.asarray(faces, dtype=np.int64)
    if faces_np.ndim != 2 or faces_np.shape[1] != 3 or faces_np.shape[0] == 0:
        raise ValueError(f"Expected non-empty triangular faces of shape [F, 3], got {faces_np.shape}.")
    num_vertices = int(faces_np.max()) + 1

    undirected = np.concatenate(
        [faces_np[:, [0, 1]], faces_np[:, [1, 2]], faces_np[:, [2, 0]]], axis=0
    )
    undirected = np.sort(undirected, axis=1)
    undirected = np.unique(undirected, axis=0)
    src = np.concatenate([undirected[:, 0], undirected[:, 1]], axis=0)
    dst = np.concatenate([undirected[:, 1], undirected[:, 0]], axis=0)
    degree = np.bincount(src, minlength=num_vertices).astype(np.float32)
    if np.any(degree <= 0):
        raise ValueError("Mesh topology contains isolated vertices with zero degree.")

    return MeshTopology(
        faces=torch.from_numpy(faces_np),
        edge_src=torch.from_numpy(src.astype(np.int64)),
        edge_dst=torch.from_numpy(dst.astype(np.int64)),
        degree=torch.from_numpy(degree),
        num_vertices=num_vertices,
    )


def compute_laplacian_coords(verts: torch.Tensor, topo: MeshTopology) -> torch.Tensor:
    """Uniform Laplacian coordinates δ_p = p - mean_{k∈N(p)} k for verts [B, N, 3]."""
    if verts.ndim != 3 or verts.shape[2] != 3 or verts.shape[1] != topo.num_vertices:
        raise ValueError(
            f"Expected vertices of shape [B, {topo.num_vertices}, 3], got {tuple(verts.shape)}."
        )
    src = topo.edge_src.to(device=verts.device)
    dst = topo.edge_dst.to(device=verts.device)
    neigh_sum = torch.zeros_like(verts)
    neigh_sum.index_add_(1, src, verts[:, dst, :])
    degree = topo.degree.to(device=verts.device, dtype=verts.dtype).view(1, -1, 1)
    return verts - neigh_sum / degree.clamp_min(1.0)


def compute_laplacian_loss(
    verts_pred: torch.Tensor, verts_gt: torch.Tensor, topo: MeshTopology
) -> torch.Tensor:
    """Mean squared Euclidean discrepancy between predicted and ground-truth Laplacian coordinates."""
    if verts_pred.shape != verts_gt.shape:
        raise ValueError(
            f"Expected matching vertex shapes, got {tuple(verts_pred.shape)} and {tuple(verts_gt.shape)}."
        )
    delta_pred = compute_laplacian_coords(verts_pred.float(), topo)
    delta_gt = compute_laplacian_coords(verts_gt.float(), topo)
    return torch.mean(torch.sum((delta_pred - delta_gt) ** 2, dim=-1))


def compute_reconstruction_loss(
    verts_pred,
    verts_gt,
    image_plane_vertices,
    light_source,
    weight_field,
    mesh_topology: MeshTopology,
    *,
    image_side: int = 512,
    projection_box_size_mm: float = 427.0,
    laplacian_weight: float = LAPLACIAN_LOSS_WEIGHT,
):
    """Combine dual-view reprojection, direct 3D supervision, kernel L2 and mesh Laplacian regularization."""
    loss_2d = compute_projection_loss(
        verts_pred, verts_gt, image_plane_vertices, light_source,
        image_side=image_side, projection_box_size_mm=projection_box_size_mm,
    )
    loss_3d = compute_spatial_vertex_loss(verts_gt, verts_pred)
    vertex_loss = loss_2d + loss_3d
    if not torch.isfinite(vertex_loss):
        # Discard the invalid graph as well as its scalar value.
        vertex_loss = vertex_loss.new_zeros(())
    laplacian_loss = float(laplacian_weight) * compute_laplacian_loss(
        verts_pred, verts_gt, mesh_topology
    )
    if not torch.isfinite(laplacian_loss):
        laplacian_loss = laplacian_loss.new_zeros(())
    return vertex_loss + 0.01 * compute_kernel_weight_regularization(weight_field) + laplacian_loss
