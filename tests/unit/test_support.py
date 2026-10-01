from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.control.support import (
    clamp_to_polygon,
    convex_hull,
    polygon_centroid,
    shrink,
    signed_distance,
)

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def test_hull_drops_interior_and_collinear_points() -> None:
    points = np.vstack([SQUARE, [[0.5, 0.5], [0.5, 0.0], [0.2, 0.7]]])
    hull = convex_hull(points)
    assert len(hull) == 4
    assert {tuple(p) for p in hull} == {tuple(p) for p in SQUARE}


def test_hull_is_counter_clockwise() -> None:
    hull = convex_hull(np.random.default_rng(3).normal(size=(30, 2)))
    x, y = hull[:, 0], hull[:, 1]
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0.0


def test_hull_accepts_3d_points() -> None:
    points = np.hstack([SQUARE, np.full((4, 1), 7.0)])
    assert convex_hull(points).shape == (4, 2)


def test_centroid() -> None:
    np.testing.assert_allclose(polygon_centroid(SQUARE), [0.5, 0.5])
    triangle = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    np.testing.assert_allclose(polygon_centroid(triangle), [1.0, 1.0])


@pytest.mark.parametrize(
    ("point", "expected"),
    [((0.5, 0.5), 0.5), ((0.1, 0.5), 0.1), ((1.5, 0.5), -0.5), ((2.0, 2.0), -np.sqrt(2))],
)
def test_signed_distance(point: tuple[float, float], expected: float) -> None:
    assert signed_distance(np.array(point), SQUARE) == pytest.approx(expected)


def test_shrink_moves_every_edge_inward() -> None:
    np.testing.assert_allclose(
        sorted(map(tuple, shrink(SQUARE, 0.1))),
        sorted(map(tuple, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])),
        atol=1e-12,
    )


def test_shrink_beyond_size_collapses_to_centroid() -> None:
    np.testing.assert_allclose(shrink(SQUARE, 0.6), [[0.5, 0.5]])


def test_clamp_keeps_inside_points_and_projects_outside_ones() -> None:
    np.testing.assert_allclose(clamp_to_polygon(np.array([0.3, 0.4]), SQUARE), [0.3, 0.4])
    np.testing.assert_allclose(clamp_to_polygon(np.array([2.0, 0.4]), SQUARE), [1.0, 0.4])
    np.testing.assert_allclose(clamp_to_polygon(np.array([-1.0, -2.0]), SQUARE), [0.0, 0.0])
    np.testing.assert_allclose(clamp_to_polygon(np.array([5.0, 5.0]), SQUARE[:1]), [0.0, 0.0])
