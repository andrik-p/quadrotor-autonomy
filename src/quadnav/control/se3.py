"""Geometric tracking controller on SE(3)."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

GRAVITY = 9.81


@dataclass(frozen=True)
class SE3Gains:
    """Diagonal gains, as (x, y, z) tuples.

    The defaults are softer than a controller fed with ground truth would use:
    high gains amplify estimator noise into oscillation.
    """

    position: Tuple[float, float, float] = (3.5, 3.5, 8.0)
    velocity: Tuple[float, float, float] = (2.8, 2.8, 4.0)
    rotation: Tuple[float, float, float] = (750.0, 750.0, 24.0)
    angular_velocity: Tuple[float, float, float] = (70.0, 70.0, 13.7)


def vee(m):
    """Vector of a skew-symmetric matrix."""
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


def desired_attitude(force, yaw):
    """Rotation whose z axis follows ``force`` and whose heading follows ``yaw``."""
    norm = np.linalg.norm(force)
    b3 = force / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    b2 = np.cross(b3, [np.cos(yaw), np.sin(yaw), 0.0])
    if np.linalg.norm(b2) < 1e-6:
        # Thrust is parallel to the heading, so any perpendicular axis will do.
        b2 = np.cross(b3, [-np.sin(yaw), np.cos(yaw), 0.0])
    b2 /= np.linalg.norm(b2)
    return np.column_stack((np.cross(b2, b3), b2, b3))


class SE3Controller:
    """Cascaded position / attitude controller producing rotor speeds."""

    def __init__(self, quad_params, gains=SE3Gains()):
        self.mass = quad_params["mass"]
        self.inertia = np.diag([quad_params[k] for k in ("Ixx", "Iyy", "Izz")])
        self.k_thrust = quad_params["k_thrust"]
        self.speed_limits = (quad_params["rotor_speed_min"], quad_params["rotor_speed_max"])
        self.gains = gains

        arm = quad_params["arm_length"]
        gamma = quad_params["k_drag"] / quad_params["k_thrust"]
        # [thrust, Mx, My, Mz] = mixer @ rotor_forces, for a "+" configuration.
        mixer = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [0.0, arm, 0.0, -arm],
                [-arm, 0.0, arm, 0.0],
                [gamma, -gamma, gamma, -gamma],
            ]
        )
        self.unmix = np.linalg.inv(mixer)

    def update(self, t, state, flat_output):
        """Map the current state and desired flat outputs to actuator commands."""
        kp, kd = np.array(self.gains.position), np.array(self.gains.velocity)
        kr, kw = np.array(self.gains.rotation), np.array(self.gains.angular_velocity)

        # Outer loop: PD on position plus acceleration feedforward.
        accel = (
            flat_output["x_ddot"]
            + kd * (flat_output["x_dot"] - state["v"])
            + kp * (flat_output["x"] - state["x"])
        )
        force = self.mass * (accel + np.array([0.0, 0.0, GRAVITY]))

        R = Rotation.from_quat(state["q"]).as_matrix()
        thrust = float(R[:, 2] @ force)

        # Inner loop: PD on the SO(3) attitude error, regulating body rates to zero.
        R_des = desired_attitude(force, flat_output["yaw"])
        e_R = 0.5 * vee(R_des.T @ R - R.T @ R_des)
        w = state["w"]
        moment = self.inertia @ (-kr * e_R - kw * w) + np.cross(w, self.inertia @ w)

        rotor_forces = self.unmix @ np.concatenate(([thrust], moment))
        speeds = np.sqrt(np.maximum(rotor_forces, 0.0) / self.k_thrust)
        return {
            "cmd_motor_speeds": np.clip(speeds, *self.speed_limits),
            "cmd_thrust": thrust,
            "cmd_moment": moment,
            "cmd_q": Rotation.from_matrix(R_des).as_quat(),
        }
