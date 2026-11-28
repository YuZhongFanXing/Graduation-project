"""Torsion-space volume element for a batch of fixed local geometries."""

import numpy as np


def log_volume(coordinates, edges, masks, *, strict=True):
    coordinates = np.asarray(coordinates, dtype=float)
    centered = coordinates - coordinates.mean(axis=1, keepdims=True)
    batch_size, atom_count, _ = centered.shape
    dimension = len(edges)
    jacobian = np.zeros((batch_size, dimension + 3, atom_count, 3))
    for rotor, ((u, v), mask) in enumerate(zip(edges, masks)):
        axis = centered[:, u] - centered[:, v]
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        relative = centered[:, mask] - centered[:, v:v + 1]
        jacobian[:, rotor, mask] = np.cross(axis[:, None], relative)
    jacobian[:, :dimension] -= jacobian[:, :dimension].mean(axis=2, keepdims=True)
    jacobian[:, dimension:] = np.cross(centered[:, None], np.eye(3)[None, :, None])
    jacobian = jacobian.reshape(batch_size, dimension + 3, -1)
    sign, determinant = np.linalg.slogdet(jacobian @ jacobian.transpose(0, 2, 1))
    valid = (sign == 1) & np.isfinite(determinant)
    if strict and not np.all(valid):
        raise ValueError("Singular torsion-space volume element")
    return np.where(valid, 0.5 * determinant, -np.inf)
