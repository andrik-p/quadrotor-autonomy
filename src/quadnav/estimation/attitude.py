"""Complementary filter fusing gyroscope and accelerometer into an attitude."""

import numpy as np
from scipy.spatial.transform import Rotation


def complementary_filter_update(
    rotation, angular_velocity, linear_acceleration, dt, gravity=9.81, gain_band=(0.1, 0.2)
):
    """One filter step. The world x axis is taken to point along measured gravity.

    The gyro is integrated for the prediction, then the accelerometer pulls the
    prediction's tilt toward gravity. That correction fades to zero as the
    accelerometer magnitude departs from 1 g by more than ``gain_band``, since
    the vehicle is then accelerating and the reading is no longer gravity.
    """
    omega = np.asarray(angular_velocity, dtype=float).ravel()
    accel = np.asarray(linear_acceleration, dtype=float).ravel()
    predicted = rotation * Rotation.from_rotvec(omega * dt)

    magnitude = np.linalg.norm(accel)
    if magnitude < 1e-9:
        return predicted

    error = abs(magnitude / gravity - 1.0)
    alpha = np.interp(error, gain_band, [1.0, 0.0])
    gx, gy, gz = predicted.apply(accel / magnitude)
    if alpha == 0.0 or gx < -1.0 + 1e-9:
        # Not trustworthy, or exactly antiparallel where the correction axis is undefined.
        return predicted

    # Shortest rotation taking the predicted gravity direction onto +x.
    gamma = np.sqrt(2.0 * (gx + 1.0))
    correction = np.array([0.0, gz / gamma, -gy / gamma, gamma / 2.0])
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    blended = (1.0 - alpha) * identity + alpha * correction
    return Rotation.from_quat(blended / np.linalg.norm(blended)) * predicted
