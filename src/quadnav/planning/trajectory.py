"""World, start and goal in; smooth, collision-checked trajectory out."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .astar import graph_search
from .occupancy import OccupancyGrid
from .polynomials import basis, fit_minimum_snap, fit_quintic
from .waypoints import allocate_times, brace_corners, segment_speeds, simplify


class PlanningError(RuntimeError):
    """No path exists between start and goal at any allowed margin."""


@dataclass(frozen=True)
class PlannerConfig:
    """Tuning parameters, in metres and seconds."""

    resolution: float = 0.15
    # Tried in order: keep the most clearance that still leaves a path.
    margins: Tuple[float, ...] = (0.55, 0.45, 0.35, 0.30)
    simplify_tolerance: float = 0.045
    v_fast: float = 2.5
    v_slow: float = 0.5
    t_min_fast: float = 0.30
    t_min_slow: float = 0.55
    method: str = "quintic"  # or "minsnap"
    repair_passes: int = 10
    # Send velocity and acceleration references to the controller, not just position.
    feedforward: bool = False


class TrajectoryPlanner:
    """A* -> simplification -> corner bracing -> timing -> polynomial fit -> repair."""

    def __init__(self, world, start, goal, config=PlannerConfig()):
        if config.method not in ("quintic", "minsnap"):
            raise ValueError(f"unknown method: {config.method!r}")
        self.config = config
        for margin in config.margins:
            grid = OccupancyGrid(world, config.resolution, margin)
            path, self.nodes_expanded = graph_search(grid, start, goal)
            if path is not None:
                break
        else:
            raise PlanningError(f"no path from {start} to {goal}")
        self.grid, self.margin, self.path = grid, margin, path

        step = config.resolution / 20
        sparse = simplify(path, config.simplify_tolerance, lambda a, b: grid.segment_free(a, b, step))
        self._fit(brace_corners(sparse))
        self.collision_free = self._repair()

    def _fit(self, points):
        c = self.config
        self.points = points
        speeds, t_min = segment_speeds(points, c.v_fast, c.v_slow, c.t_min_fast, c.t_min_slow)
        self.durations = allocate_times(points, speeds, t_min)
        self.breaks = np.concatenate(([0.0], np.cumsum(self.durations)))
        if c.method == "minsnap":
            self.coeffs = fit_minimum_snap(points, self.durations)
        else:
            self.coeffs = fit_quintic(points, self.durations, speeds)

    def _colliding_segments(self, dt=0.025):
        """Segments whose fitted curve, unlike its chord, enters an inflated obstacle."""
        bad = []
        for i, T in enumerate(self.durations):
            tau = np.linspace(0.0, T, max(int(T / dt), 4) + 1)[1:-1]
            curve = basis(tau, self.coeffs.shape[2]) @ self.coeffs[i].T
            if self.grid.is_occupied(curve).any():
                bad.append(i)
        return bad

    def _repair(self):
        """Split offending segments at their midpoint and refit until the curve is clear."""
        for _ in range(self.config.repair_passes):
            bad = self._colliding_segments()
            if not bad:
                return True
            midpoints = [(self.points[i] + self.points[i + 1]) / 2 for i in bad]
            self._fit(np.insert(self.points, np.array(bad) + 1, midpoints, axis=0))
        return not self._colliding_segments()

    @property
    def duration(self):
        return float(self.breaks[-1])

    def derivatives(self, t):
        """Position through snap at time ``t``, as a (5, 3) array."""
        t = float(np.clip(t, 0.0, self.duration))
        i = min(int(np.searchsorted(self.breaks, t, side="right")) - 1, len(self.durations) - 1)
        n = self.coeffs.shape[2]
        rows = np.vstack([basis(t - self.breaks[i], n, d) for d in range(5)])
        return rows @ self.coeffs[i].T

    def update(self, t):
        """Desired flat outputs at time ``t``; yaw is held at zero."""
        d = self.derivatives(t)
        if not self.config.feedforward:
            d[1:] = 0.0
        names = ("x", "x_dot", "x_ddot", "x_dddot", "x_ddddot")
        return {**dict(zip(names, d, strict=True)), "yaw": 0.0, "yaw_dot": 0.0}
