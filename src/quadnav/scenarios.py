"""Procedurally defined obstacle courses."""

import numpy as np
from flightsim.world import World


def _world(bounds, blocks, start, goal):
    return World(
        {
            "bounds": {"extents": np.array(bounds, dtype=float)},
            "blocks": [{"extents": np.array(b, dtype=float)} for b in blocks],
            "start": np.array(start, dtype=float),
            "goal": np.array(goal, dtype=float),
        }
    )


def pillars():
    """Staggered full-height columns."""
    blocks = []
    for row in range(5):
        offset = 1.5 if row % 2 else 0.0
        for column in range(3):
            x, y = 3.0 + 3.0 * row, 1.0 + offset + 3.0 * column
            blocks.append((x, x + 0.6, y, y + 0.6, 0, 4))
    return _world((0, 19, 0, 9, 0, 4), blocks, (1, 1, 1), (18, 8, 3))


def gates():
    """Walls pierced by square openings that move sideways and vertically."""
    blocks = []
    for i, (y, z) in enumerate([(2.0, 1.5), (5.5, 3.5), (2.5, 3.5), (5.0, 1.5)]):
        x0, x1, half = 3.0 + 4.0 * i, 3.3 + 4.0 * i, 0.9
        blocks += [
            (x0, x1, 0, y - half, 0, 5),
            (x0, x1, y + half, 8, 0, 5),
            (x0, x1, y - half, y + half, 0, z - half),
            (x0, x1, y - half, y + half, z + half, 5),
        ]
    return _world((0, 18.5, 0, 8, 0, 5), blocks, (1, 4, 1), (17.5, 4, 2.5))


def serpentine():
    """Long parallel corridors joined by hairpin turns."""
    blocks = []
    for i in range(4):
        x = 2.4 + 2.4 * i
        low, high = (0, 9.6) if i % 2 == 0 else (2.4, 12)
        blocks.append((x, x + 0.2, low, high, 0, 3))
    return _world((0, 12, 0, 12, 0, 3), blocks, (1.2, 1, 1), (11, 11, 2))


def tower():
    """Vertical shaft whose floors have openings in alternating corners."""
    blocks = []
    for i in range(3):
        z0, z1 = 2.8 + 3.0 * i, 3.0 + 3.0 * i
        if i % 2 == 0:
            blocks += [(0, 4, 0, 6, z0, z1), (4, 6, 0, 4, z0, z1)]
        else:
            blocks += [(2, 6, 0, 6, z0, z1), (0, 2, 2, 6, z0, z1)]
    return _world((0, 6, 0, 6, 0, 12), blocks, (1, 1, 1), (1, 1, 11))


SCENARIOS = {f.__name__: f for f in (pillars, gates, serpentine, tower)}
