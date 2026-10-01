"""Planar geometry of the support region: convex hull, margins, clamping.

Polygons are (N, 2) arrays of vertices in counter-clockwise order.
"""

from __future__ import annotations

import numpy as np

from humanoid_teleop.common.math import FloatArray

_EPS = 1e-12


def _cross(o: FloatArray, a: FloatArray, b: FloatArray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def convex_hull(points: FloatArray) -> FloatArray:
    """Counter-clockwise convex hull (Andrew's monotone chain); collinear points dropped."""
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
    if len(xy) > 1:
        keep = np.ones(len(xy), dtype=bool)
        keep[1:] = np.any(np.diff(xy, axis=0) != 0.0, axis=1)
        xy = xy[keep]
    if len(xy) < 3:
        return xy
    lower: list[FloatArray] = []
    for p in xy:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= _EPS:
            lower.pop()
        lower.append(p)
    upper: list[FloatArray] = []
    for p in xy[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= _EPS:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def polygon_centroid(polygon: FloatArray) -> FloatArray:
    """Area centroid; falls back to the vertex mean for degenerate polygons."""
    x, y = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < _EPS:
        return np.asarray(polygon.mean(axis=0), dtype=np.float64)
    return np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6.0 * area)


def _closest_boundary_points(point: FloatArray, polygon: FloatArray) -> FloatArray:
    """For every edge, the point on it closest to ``point`` (vectorized)."""
    a = polygon
    ab = np.roll(polygon, -1, axis=0) - a
    t = np.einsum("ij,ij->i", point - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), _EPS)
    return np.asarray(a + np.clip(t, 0.0, 1.0)[:, None] * ab, dtype=np.float64)


def _inside(point: FloatArray, polygon: FloatArray) -> bool:
    if len(polygon) < 3:
        return False
    ab = np.roll(polygon, -1, axis=0) - polygon
    ap = point - polygon
    return bool(np.all(ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0] >= 0.0))


def signed_distance(point: FloatArray, polygon: FloatArray) -> float:
    """Distance from ``point`` to the polygon boundary: positive inside, negative outside."""
    p = np.asarray(point, dtype=np.float64)
    boundary = float(np.min(np.linalg.norm(_closest_boundary_points(p, polygon) - p, axis=1)))
    return boundary if _inside(p, polygon) else -boundary


def shrink(polygon: FloatArray, margin: float) -> FloatArray:
    """Move every edge of a convex polygon inward by ``margin``.

    Collapses to the centroid if the polygon is too small for the margin.
    """
    if margin <= 0.0 or len(polygon) < 3:
        return polygon
    centroid = polygon_centroid(polygon)
    if signed_distance(centroid, polygon) <= margin:
        return centroid[None, :]
    edge = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack([-edge[:, 1], edge[:, 0]], axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPS)
    offsets = np.einsum("ij,ij->i", normals, polygon) + margin
    # Vertex i+1 lies on edges i and i+1: intersect their shifted lines (Cramer).
    n1, n2 = normals, np.roll(normals, -1, axis=0)
    o1, o2 = offsets, np.roll(offsets, -1)
    det = n1[:, 0] * n2[:, 1] - n1[:, 1] * n2[:, 0]
    valid = np.abs(det) > _EPS
    x = (o1 * n2[:, 1] - o2 * n1[:, 1])[valid] / det[valid]
    y = (n1[:, 0] * o2 - n2[:, 0] * o1)[valid] / det[valid]
    return np.roll(np.stack([x, y], axis=1), 1, axis=0)


def clamp_to_polygon(point: FloatArray, polygon: FloatArray) -> FloatArray:
    """The point itself if inside the polygon, else the nearest boundary point."""
    p = np.asarray(point, dtype=np.float64)
    if len(polygon) == 1:
        return np.asarray(polygon[0], dtype=np.float64)
    if _inside(p, polygon):
        return p
    candidates = _closest_boundary_points(p, polygon)
    return np.asarray(candidates[np.argmin(np.linalg.norm(candidates - p, axis=1))])
