"""Voxel occupancy grid with obstacles inflated by a safety margin."""

import numpy as np


class OccupancyGrid:
    """Boolean voxel grid built from axis-aligned boxes.

    A voxel is occupied when any part of it lies within ``margin`` of an
    obstacle, so a path through free voxels keeps at least that clearance.
    The world boundary is not inflated; points outside it count as occupied.
    """

    def __init__(self, world, resolution, margin):
        self.resolution = np.broadcast_to(np.asarray(resolution, dtype=float), (3,)).copy()
        self.margin = float(margin)
        bounds = np.asarray(world.world["bounds"]["extents"], dtype=float)
        self.origin = bounds[0::2]
        self.upper = bounds[1::2]
        shape = np.ceil((self.upper - self.origin) / self.resolution - 1e-9).astype(int)
        self.map = np.zeros(shape, dtype=bool)
        for block in world.world.get("blocks", []):
            self._mark(np.asarray(block["extents"], dtype=float))

    def _mark(self, extents):
        # Squared box-to-voxel gap separates by axis, so it can be summed by broadcasting.
        gaps = []
        for axis in range(3):
            low = self.origin[axis] + np.arange(self.map.shape[axis]) * self.resolution[axis]
            high = low + self.resolution[axis]
            gap = np.maximum(extents[2 * axis] - high, low - extents[2 * axis + 1])
            gaps.append(np.maximum(gap, 0.0) ** 2)
        x, y, z = gaps
        squared = x[:, None, None] + y[None, :, None] + z[None, None, :]
        self.map |= squared <= (self.margin + 1e-9) ** 2

    def index(self, points):
        """Voxel index containing each metric point."""
        return np.floor((np.asarray(points, dtype=float) - self.origin) / self.resolution).astype(int)

    def center(self, indices):
        """Metric centre of each voxel."""
        return self.origin + (np.asarray(indices) + 0.5) * self.resolution

    def is_occupied(self, points):
        """Occupancy of a (3,) point or (N, 3) points; outside the grid is occupied."""
        points = np.asarray(points, dtype=float)
        idx = np.atleast_2d(self.index(points))
        inside = np.all((idx >= 0) & (idx < self.map.shape), axis=1)
        occupied = np.ones(len(idx), dtype=bool)
        occupied[inside] = self.map[tuple(idx[inside].T)]
        return bool(occupied[0]) if points.ndim == 1 else occupied

    def segment_free(self, p0, p1, step):
        """True when every sample along p0-p1, spaced at most ``step``, is free."""
        n = max(int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / step)), 1)
        return not self.is_occupied(np.linspace(p0, p1, n + 1)).any()
