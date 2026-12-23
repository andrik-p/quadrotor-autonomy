"""Error-state Kalman filter for visual-inertial odometry.

The nominal state is the tuple ``(p, v, q, a_b, w_b, g)``: position, velocity,
attitude (a scipy ``Rotation``), accelerometer bias, gyroscope bias and gravity,
with every vector shaped (3, 1). The 18-dimensional error state follows the same
order, with attitude error expressed in the body frame.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .stereo_odometry import skew

P, V, TH, AB, WB, G = (slice(i, i + 3) for i in range(0, 18, 3))


def nominal_state_update(nominal_state, w_m, a_m, dt):
    """Propagate the nominal state through one IMU sample."""
    p, v, q, a_b, w_b, g = nominal_state
    accel = q.as_matrix() @ (a_m - a_b) + g
    return (
        p + v * dt + 0.5 * accel * dt**2,
        v + accel * dt,
        q * Rotation.from_rotvec(((w_m - w_b) * dt).ravel()),
        a_b,
        w_b,
        g,
    )


def error_covariance_update(
    nominal_state,
    error_state_covariance,
    w_m,
    a_m,
    dt,
    accelerometer_noise_density,
    gyroscope_noise_density,
    accelerometer_random_walk,
    gyroscope_random_walk,
):
    """Propagate the 18x18 error covariance through one IMU sample."""
    _, _, q, a_b, w_b, _ = nominal_state
    R = q.as_matrix()
    eye = np.eye(3)

    F = np.eye(18)
    F[P, V] = eye * dt
    F[V, TH] = -R @ skew((a_m - a_b).ravel()) * dt
    F[V, AB] = -R * dt
    F[V, G] = eye * dt
    F[TH, TH] = Rotation.from_rotvec(((w_m - w_b) * dt).ravel()).as_matrix().T
    F[TH, WB] = -eye * dt

    noise = np.zeros(18)
    noise[V] = (accelerometer_noise_density * dt) ** 2
    noise[TH] = (gyroscope_noise_density * dt) ** 2
    noise[AB] = accelerometer_random_walk**2 * dt
    noise[WB] = gyroscope_random_walk**2 * dt
    return F @ error_state_covariance @ F.T + np.diag(noise)


def measurement_update_step(nominal_state, error_state_covariance, uv, Pw, error_threshold, Q):
    """Correct the filter with one feature at world point ``Pw`` observed at ``uv``.

    Observations whose innovation exceeds ``error_threshold`` are rejected.
    Returns ``(nominal_state, covariance, innovation)``.
    """
    p, v, q, a_b, w_b, g = nominal_state
    R = q.as_matrix()
    Pc = (R.T @ (Pw - p)).ravel()
    x, y, z = Pc

    innovation = uv - np.array([[x / z], [y / z]])
    if np.linalg.norm(innovation) > error_threshold:
        return nominal_state, error_state_covariance, innovation

    projection = np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]]) / z
    H = np.zeros((2, 18))
    H[:, P] = -projection @ R.T
    H[:, TH] = projection @ skew(Pc)

    S = H @ error_state_covariance @ H.T + Q
    K = np.linalg.solve(S, H @ error_state_covariance).T
    dx = K @ innovation

    corrected = (
        p + dx[P],
        v + dx[V],
        q * Rotation.from_rotvec(dx[TH].ravel()),
        a_b + dx[AB],
        w_b + dx[WB],
        g + dx[G],
    )
    # Joseph form keeps the covariance symmetric positive semidefinite.
    A = np.eye(18) - K @ H
    return corrected, A @ error_state_covariance @ A.T + K @ Q @ K.T, innovation
