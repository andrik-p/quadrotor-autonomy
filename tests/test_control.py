import numpy as np
from flightsim.crazyflie_params import quad_params
from flightsim.simulate import Quadrotor
from scipy.spatial.transform import Rotation

from quadnav.control import SE3Controller


def hold(x):
    zero = np.zeros(3)
    return {"x": np.array(x, dtype=float), "x_dot": zero, "x_ddot": zero, "yaw": 0.0}


def at(x=(0, 0, 0), q=(0, 0, 0, 1)):
    return {"x": np.array(x, float), "v": np.zeros(3), "q": np.array(q, float), "w": np.zeros(3)}


def test_hover_thrust_balances_weight():
    out = SE3Controller(quad_params).update(0, at(), hold([0, 0, 0]))
    assert np.isclose(out["cmd_thrust"], quad_params["mass"] * 9.81)
    np.testing.assert_allclose(out["cmd_moment"], 0, atol=1e-12)
    total = quad_params["k_thrust"] * np.sum(out["cmd_motor_speeds"] ** 2)
    assert np.isclose(total, out["cmd_thrust"])


def test_recovers_from_offset_and_tilt():
    controller, quad = SE3Controller(quad_params), Quadrotor(quad_params)
    state = at((0.5, -0.4, 0.3), Rotation.from_euler("xyz", [40, -30, 0], degrees=True).as_quat())
    for _ in range(2500):
        state = quad.step(state, controller.update(0, state, hold([0, 0, 0]))["cmd_motor_speeds"], 0.002)
    assert np.linalg.norm(state["x"]) < 0.02
    assert np.linalg.norm(state["w"]) < 0.02
