"""Fly every scenario over several noise seeds and print a summary table."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")  # one core per flight

import numpy as np  # noqa: E402

from quadnav.mission import fly  # noqa: E402
from quadnav.planning import PlannerConfig  # noqa: E402
from quadnav.scenarios import SCENARIOS  # noqa: E402


def run(job):
    name, seed, use_vio, config = job
    return name, fly(SCENARIOS[name](), use_vio, seed, config).metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--ground-truth", action="store_true", help="bypass the estimator")
    parser.add_argument("--feedforward", action="store_true", help="send derivative references")
    parser.add_argument("--method", choices=("quintic", "minsnap"), default="quintic")
    args = parser.parse_args()

    config = PlannerConfig(method=args.method, feedforward=args.feedforward)
    jobs = [(n, s, not args.ground_truth, config) for n, s in product(SCENARIOS, range(args.seeds))]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))

    print("| Scenario | Success | Flight time (s) | Distance (m) | Planning (s) | Estimate RMSE (m) |")
    print("|---|---|---|---|---|---|")
    for name in SCENARIOS:
        rows = [m for n, m in results if n == name]
        time, dist, plan, rmse = np.mean(
            [(m.flight_time, m.distance, m.planning_time, m.estimate_rmse) for m in rows], axis=0
        )
        wins = sum(m.success for m in rows)
        print(f"| {name} | {wins}/{len(rows)} | {time:.1f} | {dist:.1f} | {plan:.1f} | {rmse:.2f} |")


if __name__ == "__main__":
    main()
