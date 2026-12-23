"""Turning a dense voxel path into sparse, well-timed waypoints."""

import numpy as np


def simplify(points, tolerance, is_free=None):
    """Ramer-Douglas-Peucker simplification using point-to-segment distance.

    With ``is_free(a, b)``, a chord that would hit an obstacle is split further
    even when it is within tolerance.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return points
    a, ab = points[0], points[-1] - points[0]
    middle = points[1:-1]
    length2 = float(ab @ ab)
    s = np.clip((middle - a) @ ab / length2, 0.0, 1.0) if length2 > 1e-12 else np.zeros(len(middle))
    distance = np.linalg.norm(middle - (a + np.outer(s, ab)), axis=1)
    k = int(np.argmax(distance))
    if distance[k] <= tolerance:
        if is_free is None or is_free(points[0], points[-1]):
            return points[[0, -1]]
        k = len(middle) // 2
    left = simplify(points[: k + 2], tolerance, is_free)
    return np.vstack([left[:-1], simplify(points[k + 1 :], tolerance, is_free)])


def _turn_cosines(points):
    """Cosine of the turn at each interior waypoint (1 = straight, -1 = U-turn)."""
    d = np.diff(points, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    scale = lengths[:-1] * lengths[1:]
    dots = np.einsum("ij,ij->i", d[:-1], d[1:])
    return np.where(scale > 1e-12, np.clip(dots / np.maximum(scale, 1e-12), -1, 1), 1.0)


def brace_corners(points, cos_threshold=0.3, inset=0.2, min_segment=0.3):
    """Add a waypoint either side of each sharp turn so the fit cannot bow wide.

    The turn is also measured in the horizontal plane, because a sharp corner
    taken while climbing looks gentle in 3D.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return points
    d = np.diff(points, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    horizontal = np.linalg.norm(d[:, :2], axis=1)
    cosines = _turn_cosines(points)
    flat = np.where(np.minimum(horizontal[:-1], horizontal[1:]) > 0.1, _turn_cosines(points[:, :2]), 1.0)
    cosines = np.minimum(cosines, flat)

    result = [points[0]]
    for i in range(1, len(points) - 1):
        if cosines[i - 1] < cos_threshold and min(lengths[i - 1], lengths[i]) >= min_segment:
            result += [points[i] - inset * d[i - 1], points[i], points[i] + inset * d[i]]
        else:
            result.append(points[i])
    result.append(points[-1])
    return np.array(result)


def segment_speeds(points, v_fast, v_slow, t_min_fast, t_min_slow):
    """Speed and minimum duration per segment, set by its sharper end turn."""
    cosines = np.concatenate(([1.0], _turn_cosines(points), [1.0]))
    alpha = (np.minimum(cosines[:-1], cosines[1:]) + 1.0) / 2.0
    return v_slow + alpha * (v_fast - v_slow), t_min_slow + alpha * (t_min_fast - t_min_slow)


def allocate_times(points, speeds, t_min):
    """Segment durations from length and speed, bounded below by ``t_min``."""
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.maximum(lengths / speeds, t_min)
