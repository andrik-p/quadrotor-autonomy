"""A* and Dijkstra over a 26-connected voxel grid."""

import itertools
import math
from heapq import heappop, heappush

import numpy as np


def graph_search(grid, start, goal, astar=True):
    """Shortest voxel path from ``start`` to ``goal``.

    Returns ``(path, nodes_expanded)`` where ``path`` is an (N, 3) array that
    begins and ends exactly at the requested points, or None if there is none.
    """
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if grid.is_occupied(start) or grid.is_occupied(goal):
        return None, 0
    source = tuple(int(i) for i in grid.index(start))
    target = tuple(int(i) for i in grid.index(goal))
    if source == target:
        return np.array([start, goal]), 0

    rx, ry, rz = (float(r) for r in grid.resolution)
    moves = [
        (dx, dy, dz, math.sqrt((dx * rx) ** 2 + (dy * ry) ** 2 + (dz * rz) ** 2))
        for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    def heuristic(i, j, k):
        if not astar:
            return 0.0
        return math.sqrt(
            ((i - target[0]) * rx) ** 2 + ((j - target[1]) * ry) ** 2 + ((k - target[2]) * rz) ** 2
        )

    # Dense arrays instead of dicts: every voxel is touched up to 26 times.
    nx, ny, nz = grid.map.shape
    closed = grid.map.copy()  # occupied voxels never need expanding either
    cost = np.full(grid.map.shape, np.inf)
    cost[source] = 0.0
    parent = {source: None}
    queue = [(heuristic(*source), 0.0, source)]
    expanded = 0

    while queue:
        _, g, node = heappop(queue)
        if closed[node]:
            continue  # stale entry, already expanded at a lower cost
        closed[node] = True
        expanded += 1

        if node == target:
            indices = []
            while node is not None:
                indices.append(node)
                node = parent[node]
            path = grid.center(indices[::-1])
            path[0], path[-1] = start, goal
            return path, expanded

        x, y, z = node
        for dx, dy, dz, step in moves:
            i, j, k = x + dx, y + dy, z + dz
            if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz) or closed[i, j, k]:
                continue
            candidate = g + step
            if candidate < cost[i, j, k]:
                cost[i, j, k] = candidate
                parent[i, j, k] = node
                heappush(queue, (candidate + heuristic(i, j, k), candidate, (i, j, k)))

    return None, expanded
