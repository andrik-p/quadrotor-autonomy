import numpy as np
import pytest
from flightsim.world import World

from quadnav.planning import OccupancyGrid, PlannerConfig, PlanningError, TrajectoryPlanner, graph_search
from quadnav.planning.polynomials import basis, fit_minimum_snap, fit_quintic
from quadnav.planning.waypoints import brace_corners, simplify
from quadnav.scenarios import SCENARIOS


def make_world(*blocks):
    return World(
        {
            "bounds": {"extents": np.array([0, 4, 0, 4, 0, 2.0])},
            "blocks": [{"extents": np.array(b, dtype=float)} for b in blocks],
        }
    )


def path_length(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def test_free_voxels_keep_the_margin():
    world, margin = make_world((1.5, 2.5, 1.5, 2.5, 0, 1)), 0.3
    grid = OccupancyGrid(world, 0.2, margin)
    free = grid.center(np.argwhere(~grid.map))
    corners = np.array(np.meshgrid(*[[-0.1, 0.1]] * 3)).reshape(3, -1).T
    points = (free[:, None] + corners).reshape(-1, 3)
    assert world.closest_points(points)[1].min() >= margin - 1e-9
    assert grid.is_occupied([2, 2, 0.5]) and grid.is_occupied([-1, 0, 0])


def test_astar_matches_dijkstra_with_fewer_expansions():
    grid = OccupancyGrid(make_world((1.8, 2.2, 0, 3, 0, 2)), 0.2, 0.2)
    start, goal = np.array([0.5, 0.5, 1]), np.array([3.5, 0.5, 1])
    path, expanded = graph_search(grid, start, goal)
    reference, reference_expanded = graph_search(grid, start, goal, astar=False)
    assert path_length(path) == pytest.approx(path_length(reference), abs=0.2)
    assert expanded < reference_expanded
    np.testing.assert_allclose(path[[0, -1]], [start, goal])
    assert not grid.is_occupied(path).any()


def test_unreachable_goal():
    world = make_world((1.8, 2.2, 0, 4, 0, 2))
    start, goal = np.array([0.5, 0.5, 1]), np.array([3.5, 0.5, 1])
    assert graph_search(OccupancyGrid(world, 0.2, 0.2), start, goal)[0] is None
    with pytest.raises(PlanningError):
        TrajectoryPlanner(world, start, goal)


def test_simplify_and_brace():
    leg = np.linspace([0, 0, 0], [2, 0, 0], 9)
    path = np.vstack([leg, np.linspace([2, 0, 0], [2, 2, 0], 9)[1:]])
    corner = simplify(path, 0.01)
    np.testing.assert_allclose(corner, [[0, 0, 0], [2, 0, 0], [2, 2, 0]])
    np.testing.assert_allclose(brace_corners(corner)[1:4], [[1.6, 0, 0], [2, 0, 0], [2, 0.4, 0]])


def test_simplify_splits_blocked_chords():
    path = np.linspace([0, 0, 0], [4, 0, 0], 9)
    sparse = simplify(path, 0.1, lambda a, b: np.linalg.norm(b - a) <= 1.0)
    assert np.linalg.norm(np.diff(sparse, axis=0), axis=1).max() <= 1.0
    assert 2 < len(sparse) < len(path)


@pytest.mark.parametrize("method,continuous", [("quintic", 2), ("minsnap", 3)])
def test_polynomials_interpolate_and_are_continuous(method, continuous):
    points = np.random.default_rng(0).normal(size=(5, 3))
    T = np.array([1.0, 0.7, 1.4, 0.9])
    coeffs = fit_minimum_snap(points, T) if method == "minsnap" else fit_quintic(points, T, np.ones(4))
    n = coeffs.shape[2]
    for i in range(4):
        np.testing.assert_allclose(coeffs[i] @ basis(0.0, n), points[i], atol=1e-7)
        np.testing.assert_allclose(coeffs[i] @ basis(T[i], n), points[i + 1], atol=1e-7)
    for i in range(3):
        for d in range(1, continuous + 1):
            end, begin = coeffs[i] @ basis(T[i], n, d), coeffs[i + 1] @ basis(0.0, n, d)
            np.testing.assert_allclose(end, begin, atol=1e-6)


@pytest.mark.parametrize("name", SCENARIOS)
def test_planned_trajectory_is_clear(name):
    world = SCENARIOS[name]()
    planner = TrajectoryPlanner(world, world.world["start"], world.world["goal"])
    curve = np.array([planner.update(t)["x"] for t in np.linspace(0, planner.duration, 1500)])
    assert planner.collision_free
    assert world.path_collisions(curve, 0.25).size == 0
    np.testing.assert_allclose(curve[[0, -1]], [world.world["start"], world.world["goal"]], atol=1e-6)


def test_feedforward_flag():
    world = make_world()
    ends = np.array([0.5, 0.5, 1]), np.array([3.5, 3.5, 1])
    on = TrajectoryPlanner(world, *ends, PlannerConfig(feedforward=True))
    off = TrajectoryPlanner(world, *ends)
    t = on.duration / 2
    assert np.linalg.norm(on.update(t)["x_dot"]) > 0.1
    assert not off.update(t)["x_dot"].any()
