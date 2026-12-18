# Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn)
# SPDX-License-Identifier: LicenseRef-Research-Only-Noncommercial
"""Compute cotangent stiffness / lumped mass generalized LBO eigenpairs.

Input vertices and faces must use the exact template correspondence order.
Output includes the constant mode at column/index zero.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

def cotangent_matrices(vertices, faces):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    n = len(vertices)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Expected triangular faces [F, 3].')
    triangles = vertices[faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if np.any(area2 <= 1e-12):
        raise ValueError('Degenerate triangles are not supported.')
    rows, cols, weights = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        cot = np.sum((triangles[:, j] - triangles[:, i]) * (triangles[:, k] - triangles[:, i]), axis=1) / area2
        rows.extend((faces[:, j], faces[:, k]))
        cols.extend((faces[:, k], faces[:, j]))
        weights.extend((0.5 * cot, 0.5 * cot))
    adjacency = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    stiffness = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
    mass = np.zeros(n)
    for corner in range(3):
        np.add.at(mass, faces[:, corner], area2 / 6)
    if np.any(mass <= 0):
        raise ValueError('Isolated vertices are not supported.')
    return stiffness, sparse.diags(mass).tocsr()

def compute_spectral_eigenpairs(vertices, faces, *, modes=1024):
    """Return sorted eigenpairs with the constant mode in column zero."""
    if modes < 1 or len(vertices) <= modes + 1:
        raise ValueError('Expected at least one nonconstant mode and more vertices than eigenpairs.')
    stiffness, mass = cotangent_matrices(vertices, faces)
    values, vectors = eigsh(stiffness, k=modes + 1, M=mass, sigma=-1e-8, which='LM', v0=np.ones(len(vertices)))
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    if abs(values[0]) > 1e-6 or values[1] <= 1e-10:
        raise ValueError('Expected a connected mesh with exactly one constant mode.')
    # Resolve eigenvector signs deterministically; retain these assets with checkpoints.
    for k in range(vectors.shape[1]):
        if vectors[np.argmax(np.abs(vectors[:, k])), k] < 0:
            vectors[:, k] *= -1
    return values, vectors
