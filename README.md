# quadrotor-autonomy

[![tests](https://github.com/andrik-p/quadrotor-autonomy/actions/workflows/tests.yml/badge.svg)](https://github.com/andrik-p/quadrotor-autonomy/actions/workflows/tests.yml)

An autonomy stack that flies a simulated Crazyflie through cluttered 3D environments
using only its own state estimate. Given a map, a start and a goal, it plans a path, fits
a smooth trajectory, and tracks it with a geometric controller fed by a visual-inertial
Kalman filter.

![Quadrotor climbing a tower through openings in each floor](docs/tower.gif)

*Shown at 2x speed, with the vehicle enlarged.*

Originally developed in spring 2026, later refactored into this package.

## Flights

The dashed line is the planned path and the solid line is the path actually flown.

![Planned and flown paths in four obstacle courses](docs/flights.png)

## How it works

```
map ─► occupancy grid ─► A* ─► simplify ─► time ─► polynomial fit ─► SE(3) control ─► motors
                                                                          ▲              │
                                              error-state Kalman filter ──┘◄─ IMU, stereo┘
```

| Module | Contents |
|---|---|
| `planning/occupancy.py` | Voxel grid with obstacles inflated by a safety margin |
| `planning/astar.py` | A* and Dijkstra on a 26-connected grid |
| `planning/waypoints.py` | Collision-aware path simplification, corner bracing, turn-dependent speeds |
| `planning/polynomials.py` | Piecewise quintic fit, and minimum snap solved as a QP |
| `planning/trajectory.py` | The full pipeline, with repair of curves that bow into obstacles |
| `control/se3.py` | Geometric tracking controller and motor mixing |
| `estimation/eskf.py` | 18-state error-state Kalman filter |
| `estimation/stereo_odometry.py` | Relative pose from stereo matches, with RANSAC |
| `estimation/attitude.py` | Complementary filter for gyroscope and accelerometer |

The last two are standalone estimators and are not part of the flight loop.

## Run it

```
pip install -e ".[dev]"
python scripts/benchmark.py          # results table
python scripts/plot_flight.py tower  # writes flights.png
python scripts/animate_flight.py     # writes tower.gif
pytest
```

## Results

Five noise seeds per course. A flight succeeds if it never touches an obstacle and comes
to rest within 1 m of the goal.

| Scenario | Success | Flight time (s) | Distance (m) | Planning (s) | Estimate RMSE (m) |
|---|---|---|---|---|---|
| pillars | 5/5 | 12.8 | 19.2 | 0.7 | 0.05 |
| gates | 5/5 | 15.2 | 20.2 | 0.9 | 0.03 |
| serpentine | 5/5 | 25.8 | 47.6 | 0.5 | 0.06 |
| tower | 5/5 | 17.7 | 23.1 | 0.5 | 0.05 |

**Position-only references are more robust.** Sending the trajectory's velocity and
acceleration to the controller is the textbook choice, but here it drops the success rate
from 20/20 to 5/20 (`--feedforward`), with far larger estimation error on the failed
courses. With ground-truth state both modes work, so the problem lies in the loop between
controller and estimator. Position-only tracking lags slightly but stays stable, so it is
the default.

## Limitations

- The map is known in advance; there is no online mapping or replanning.
- The stereo camera is simulated as noisy point features and ignores occlusion.
- Estimator drift is the limiting factor. Long climbs in tight shafts can fail on the
  estimate even when the same plan succeeds with ground-truth state.

## License

MIT. The simulator in `third_party/flightsim` is by the Flightsim Authors, also MIT; see
[`third_party/README.md`](third_party/README.md).
