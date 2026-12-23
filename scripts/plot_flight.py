"""Fly scenarios and render the planned path and flown trajectory to an image."""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from quadnav.mission import fly  # noqa: E402
from quadnav.scenarios import SCENARIOS  # noqa: E402


def box_faces(extents):
    limits = np.reshape(extents, (3, 2))
    for axis, side in itertools.product(range(3), range(2)):
        u, v = [a for a in range(3) if a != axis]
        face = np.empty((4, 3))
        face[:, axis] = limits[axis, side]
        face[:, u] = limits[u][[0, 1, 1, 0]]
        face[:, v] = limits[v][[0, 0, 1, 1]]
        yield face


def draw_world(ax, world):
    for block in world.world["blocks"]:
        faces = Poly3DCollection(list(box_faces(block["extents"])), alpha=0.12)
        faces.set(facecolor="#64748b", edgecolor="#475569", linewidth=0.4)
        ax.add_collection3d(faces)
    ax.scatter(*world.world["start"], color="#16a34a", s=45, label="start")
    ax.scatter(*world.world["goal"], color="#dc2626", s=45, label="goal")
    limits = np.reshape(world.world["bounds"]["extents"], (3, 2))
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax.set_box_aspect(limits[:, 1] - limits[:, 0])


def draw_path(ax, path):
    ax.plot(*path.T, color="#d97706", lw=1.2, ls="--", label="A* path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", metavar="scenario", help=", ".join(SCENARIOS))
    parser.add_argument("-o", "--output", default="flights.png")
    args = parser.parse_args()
    names = args.scenarios or list(SCENARIOS)
    if unknown := set(names) - set(SCENARIOS):
        parser.error(f"unknown scenario: {', '.join(sorted(unknown))}")

    columns = min(len(names), 2)
    rows = -(-len(names) // columns)
    fig = plt.figure(figsize=(7 * columns, 5.5 * rows), layout="constrained")
    for i, name in enumerate(names, 1):
        world = SCENARIOS[name]()
        ax = fig.add_subplot(rows, columns, i, projection="3d")
        flight = fly(world)
        draw_world(ax, world)
        draw_path(ax, flight.planner.path)
        ax.plot(*flight.state["x"].T, color="#2563eb", lw=2.0, label="flown")
        ax.set_title(name)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(args.output, dpi=130)


if __name__ == "__main__":
    main()
