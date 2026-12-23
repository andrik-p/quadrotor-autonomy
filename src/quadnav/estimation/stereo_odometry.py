"""Relative pose from stereo correspondences: linearised least squares + RANSAC.

Correspondences are (3, n) arrays of ``[u, v, d]``: normalised image coordinates
and inverse depth. ``R, t`` map points from frame 2 into frame 1.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _homogeneous(uvd):
    return np.vstack([uvd[:2], np.ones(uvd.shape[1])])


def solve_w_t(uvd1, uvd2, R0):
    """Least-squares rotation increment ``w`` and translation ``t`` about ``R0``."""
    n = uvd1.shape[1]
    y = (R0.as_matrix() @ _homogeneous(uvd2)).T
    d2 = uvd2[2]

    # Each point gives S @ ((I + [w]x) y + d2 t) = 0, with S = [I2 | -uv1].
    S = np.zeros((n, 2, 3))
    S[:, 0, 0] = S[:, 1, 1] = 1.0
    S[:, :, 2] = -uvd1[:2].T

    M = np.zeros((n, 3, 6))  # [-[y]x | d2 I]
    M[:, 0, 1], M[:, 0, 2] = y[:, 2], -y[:, 1]
    M[:, 1, 0], M[:, 1, 2] = -y[:, 2], y[:, 0]
    M[:, 2, 0], M[:, 2, 1] = y[:, 1], -y[:, 0]
    M[:, [0, 1, 2], [3, 4, 5]] = d2[:, None]

    A = (S @ M).reshape(2 * n, 6)
    b = -np.einsum("nij,nj->ni", S, y).reshape(2 * n)
    solution = np.linalg.lstsq(A, b, rcond=None)[0]
    return solution[:3], solution[3:]


def find_inliers(w, t, uvd1, uvd2, R0, threshold):
    """Mask of correspondences whose reprojection residual is below ``threshold``."""
    R = (np.eye(3) + skew(w)) @ R0.as_matrix()
    p = R @ _homogeneous(uvd2) + uvd2[2] * np.asarray(t).reshape(3, 1)
    residual = p[:2] - uvd1[:2] * p[2]
    return np.linalg.norm(residual, axis=0) < threshold


def ransac_pose(uvd1, uvd2, R0, iterations, threshold, rng=None):
    """Robust ``(w, t, inliers)``; zero iterations means a plain fit to every point."""
    n = uvd1.shape[1]
    if iterations == 0:
        w, t = solve_w_t(uvd1, uvd2, R0)
        return w, t, np.ones(n, dtype=bool)

    rng = np.random.default_rng() if rng is None else rng
    best = np.zeros(n, dtype=bool)
    for _ in range(iterations):
        sample = rng.choice(n, size=3, replace=False)
        w, t = solve_w_t(uvd1[:, sample], uvd2[:, sample], R0)
        inliers = find_inliers(w, t, uvd1, uvd2, R0, threshold)
        if inliers.sum() > best.sum():
            best = inliers

    if not best.any():
        best[:] = True
    w, t = solve_w_t(uvd1[:, best], uvd2[:, best], R0)
    return w, t, find_inliers(w, t, uvd1, uvd2, R0, threshold)


def estimate_pose(uvd1, uvd2, pose_iterations, ransac_iterations, threshold, rng=None):
    """Relinearise ``pose_iterations`` times. Returns ``(R, t, inliers)``."""
    if pose_iterations < 1:
        raise ValueError("pose_iterations must be at least 1")
    R = Rotation.identity()
    for _ in range(pose_iterations):
        w, t, inliers = ransac_pose(uvd1, uvd2, R, ransac_iterations, threshold, rng)
        R = Rotation.from_rotvec(w) * R
    return R, t.reshape(3, 1), inliers
