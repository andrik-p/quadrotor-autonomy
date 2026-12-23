import numpy as np
from scipy.spatial.transform import Rotation

from quadnav.estimation import eskf
from quadnav.estimation.attitude import complementary_filter_update
from quadnav.estimation.stereo_odometry import estimate_pose


def nominal(p=(0, 0, 0)):
    zero = np.zeros((3, 1))
    gravity = np.array([[0], [0], [-9.81]])
    return np.array(p, float).reshape(3, 1), zero, Rotation.identity(), zero, zero, gravity


def test_attitude_filter_removes_tilt_error():
    rotation = Rotation.from_euler("yz", [10, -15], degrees=True)
    for _ in range(5):
        rotation = complementary_filter_update(rotation, np.zeros(3), np.array([9.81, 0, 0]), 0.01)
    np.testing.assert_allclose(rotation.apply([1, 0, 0]), [1, 0, 0], atol=1e-6)


def test_attitude_filter_ignores_accelerometer_during_manoeuvres():
    rotation = complementary_filter_update(Rotation.identity(), np.zeros(3), np.array([9.81, 9.81, 0]), 0.01)
    assert rotation.magnitude() < 1e-12


def test_ransac_recovers_pose_with_outliers():
    rng = np.random.default_rng(0)
    R, t = Rotation.from_rotvec([0.05, -0.1, 0.08]), np.array([0.2, -0.1, 0.3])
    p2 = rng.uniform([-2, -2, 3], [2, 2, 8], size=(100, 3))
    p1 = R.apply(p2) + t
    uvd1, uvd2 = (np.vstack([p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], 1 / p[:, 2]]) for p in (p1, p2))
    uvd1[:2, :30] += rng.uniform(0.2, 0.5, size=(2, 30))
    R_est, t_est, inliers = estimate_pose(uvd1, uvd2, 10, 50, 0.01, rng)
    assert (R_est * R.inv()).magnitude() < 1e-6
    np.testing.assert_allclose(t_est.ravel(), t, atol=1e-6)
    assert not inliers[:30].any() and inliers[30:].all()


def test_stationary_propagation_grows_uncertainty():
    state, P0 = nominal(), np.eye(18) * 1e-3
    a_m = np.array([[0], [0], [9.81]])
    P = eskf.error_covariance_update(state, P0, np.zeros((3, 1)), a_m, 0.01, 0.1, 0.01, 0.01, 0.001)
    propagated = eskf.nominal_state_update(state, np.zeros((3, 1)), a_m, 0.01)
    for before, after in zip(state[:2], propagated[:2], strict=True):
        np.testing.assert_allclose(before, after, atol=1e-12)
    assert np.trace(P) > np.trace(P0)


def test_measurements_correct_position_and_gate_outliers():
    truth = np.array([[0.05], [-0.04], [0.03]])
    state, P = nominal(), np.eye(18) * 1e-2
    P[6:, 6:] = 0  # attitude, biases and gravity known
    features = np.random.default_rng(0).uniform([-2, -2, 3], [2, 2, 6], size=(40, 3))
    for f in features:
        c = f.reshape(3, 1) - truth
        state, P, _ = eskf.measurement_update_step(
            state, P, c[:2] / c[2], f.reshape(3, 1), 0.1, np.eye(2) * 1e-6
        )
    np.testing.assert_allclose(state[0], truth, atol=1e-3)
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    outlier, Pw = np.full((2, 1), 5.0), np.array([[0], [0], [4.0]])
    rejected = eskf.measurement_update_step(state, P, outlier, Pw, 0.1, np.eye(2))
    assert rejected[1] is P
