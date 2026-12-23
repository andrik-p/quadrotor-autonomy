"""Piecewise polynomial trajectories: local quintic and global minimum-snap fits.

Coefficients are stored in ascending powers with shape (segments, 3, order + 1).
"""

import numpy as np


def basis(t, n, derivative=0):
    """Row(s) ``r`` such that ``r @ c`` is the derivative of the polynomial at ``t``."""
    t = np.asarray(t, dtype=float)
    out = np.zeros(t.shape + (n,))
    for k in range(derivative, n):
        factor = np.prod(np.arange(k, k - derivative, -1)) if derivative else 1.0
        out[..., k] = factor * t ** (k - derivative)
    return out


def waypoint_velocities(points, durations, speed_caps):
    """Centred-difference velocities, zero at the ends and capped by adjacent segments."""
    v = np.zeros_like(points)
    if len(points) > 2:
        v[1:-1] = (points[2:] - points[:-2]) / (durations[:-1] + durations[1:])[:, None]
        caps = np.minimum(speed_caps[:-1], speed_caps[1:])
        speed = np.linalg.norm(v[1:-1], axis=1)
        v[1:-1] *= np.minimum(1.0, caps / np.maximum(speed, 1e-9))[:, None]
    return v


def fit_quintic(points, durations, speed_caps):
    """Independent quintics matching position, velocity and zero acceleration at waypoints."""
    v = waypoint_velocities(points, durations, speed_caps)
    zero = np.zeros(3)
    coeffs = np.empty((len(durations), 3, 6))
    for i, T in enumerate(durations):
        M = np.vstack([basis(t, 6, d) for t in (0.0, T) for d in range(3)])
        y = np.vstack([points[i], v[i], zero, points[i + 1], v[i + 1], zero])
        coeffs[i] = np.linalg.solve(M, y).T
    return coeffs


def snap_cost(T):
    """Hessian of the integral of squared snap for one 7th-order segment."""
    k = np.arange(8)
    a = k * (k - 1) * (k - 2) * (k - 3)
    power = np.maximum(k[:, None] + k[None, :] - 7, 1)
    return np.outer(a, a) * T**power / power


def fit_minimum_snap(points, durations):
    """Jointly optimal 7th-order trajectory through all waypoints.

    Solves the equality-constrained QP through its KKT system. Velocity,
    acceleration and jerk are continuous at the knots and zero at both ends.
    """
    m, n = len(durations), 8 * len(durations)
    H = np.zeros((n, n))
    rows, rhs = [], []

    def constrain(value, *terms):
        row = np.zeros(n)
        for segment, coefficients in terms:
            row[8 * segment : 8 * segment + 8] = coefficients
        rows.append(row)
        rhs.append(value)

    zero = np.zeros(3)
    for i, T in enumerate(durations):
        H[8 * i : 8 * i + 8, 8 * i : 8 * i + 8] = snap_cost(T)
        constrain(points[i], (i, basis(0.0, 8)))
        constrain(points[i + 1], (i, basis(T, 8)))
    for d in (1, 2, 3):
        constrain(zero, (0, basis(0.0, 8, d)))
        constrain(zero, (m - 1, basis(durations[-1], 8, d)))
        for i in range(1, m):
            constrain(zero, (i - 1, basis(durations[i - 1], 8, d)), (i, -basis(0.0, 8, d)))

    A = np.array(rows)
    kkt = np.block([[2.0 * H, A.T], [A, np.zeros((len(A), len(A)))]])
    solution = np.linalg.solve(kkt, np.vstack([np.zeros((n, 3)), rhs]))[:n]
    return solution.reshape(m, 8, 3).transpose(0, 2, 1)
