"""Closed-loop missions: plan, fly in simulation, and measure the result."""

import time
from dataclasses import asdict, dataclass

import numpy as np
from flightsim.crazyflie_params import quad_params
from flightsim.sensors.stereo_utils import StereoUtils
from flightsim.sensors.vio_utils import Vio
from flightsim.simulate import ExitStatus, Quadrotor, simulate

from .control import SE3Controller, SE3Gains
from .planning import PlannerConfig, TrajectoryPlanner

ROBOT_RADIUS = 0.25


@dataclass
class Metrics:
    success: bool
    collision_free: bool
    goal_error: float
    flight_time: float
    distance: float
    planning_time: float
    estimate_rmse: float
    exit: str

    as_dict = asdict


@dataclass
class Flight:
    planner: TrajectoryPlanner
    time: np.ndarray
    state: dict
    estimate: dict
    reference: dict
    metrics: Metrics


def fly(world, use_vio=True, seed=0, config=PlannerConfig(), gains=SE3Gains(), settle_time=10.0):
    """Fly ``world`` from its start to its goal and return the recorded flight.

    With ``use_vio`` the controller only sees the filter's estimate; otherwise
    it is given the true state.
    """
    np.random.seed(seed)  # the simulated sensors draw from the global generator
    start, goal = world.world["start"], world.world["goal"]

    began = time.perf_counter()
    planner = TrajectoryPlanner(world, start, goal, config)
    planning_time = time.perf_counter() - began

    initial = {"x": start, "v": np.zeros(3), "q": np.array([0, 0, 0, 1.0]), "w": np.zeros(3)}
    args = (initial, Quadrotor(quad_params), SE3Controller(quad_params, gains), planner)
    limit = planner.duration + settle_time
    if use_vio:
        vio = Vio()
        stereo = StereoUtils(world, vio.camera_matrix, sample_resolution=0.75, max_num_features=150)
        t, state, estimate, _, flat, status, _ = simulate(*args, limit, vio=vio, stereo=stereo)
    else:
        t, state, _, flat, status = simulate(*args, limit)
        estimate = state

    x = state["x"]
    goal_error = float(np.linalg.norm(x[-1] - goal))
    collision_free = world.path_collisions(x, ROBOT_RADIUS).size == 0
    metrics = Metrics(
        success=collision_free and status is ExitStatus.COMPLETE and goal_error <= 1.0,
        collision_free=collision_free,
        goal_error=goal_error,
        flight_time=float(t[-1]),
        distance=float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()),
        planning_time=planning_time,
        estimate_rmse=float(np.sqrt(np.mean(np.sum((estimate["x"] - x) ** 2, axis=1)))),
        exit=status.name,
    )
    return Flight(planner, t, state, estimate, flat, metrics)
