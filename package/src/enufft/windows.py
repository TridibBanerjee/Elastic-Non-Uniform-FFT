"""Square analysis windows, their supports and quadrature weights.

A window is the square [0, L]^2 in local coordinates, which are the physical
coordinates rotated by -theta and shifted by the corner (x0, y0). Its support
is the whole square, a convex polygon (e.g. the mesh cell) or the inscribed
circle, and ``region`` is that support clipped to the square and to the data
domain, with the area ``area``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Voronoi

SUPPORTS = ("square", "polygon", "circle")


@dataclass(frozen=True)
class Window:
    x0: float
    y0: float
    L: float
    theta: float = 0.0
    support: str = "square"
    polygon: np.ndarray = None
    region: np.ndarray = None
    area: float = 0.0

    def local(self, points):
        """Local coordinates (x, y) of physical points of shape (Q, 2)."""
        rotated = _rotate(points, -self.theta)
        return rotated[:, 0] - self.x0, rotated[:, 1] - self.y0

    def contains(self, points):
        """Whether each physical point lies in the square and in the support."""
        x, y = self.local(points)
        inside = (x >= 0.0) & (x <= self.L) & (y >= 0.0) & (y <= self.L)
        if self.support == "polygon":
            inside &= in_convex_polygon(np.column_stack([x, y]), self.polygon)
        elif self.support == "circle":
            inside &= np.sqrt((x - 0.5 * self.L) ** 2 + (y - 0.5 * self.L) ** 2) <= 0.5 * self.L
        return inside

    @classmethod
    def box(cls, x0, y0, L, support="square", polygon=None, domain=None):
        """The window [x0, x0 + L] x [y0, y0 + L] without rotation, e.g. a whole test domain."""
        local_polygon = None if polygon is None else np.asarray(polygon, dtype=float) - [x0, y0]
        local_domain = None if domain is None else np.asarray(domain, dtype=float) - [x0, y0]
        return cls._build(x0, y0, L, 0.0, support, local_polygon, local_domain)

    @classmethod
    def around(cls, polygon, alignment="centroid", support="square", expansion=1.0, domain=None):
        """The window centred on a convex polygon, of side ``expansion`` times its larger extent.

        ``alignment="edge"`` first rotates the polygon so that its longest edge lies along x.
        """
        polygon = np.asarray(polygon, dtype=float)
        if alignment not in ("centroid", "edge"):
            raise ValueError("alignment must be 'centroid' or 'edge'")
        theta = 0.0
        if alignment == "edge":
            edges = np.roll(polygon, -1, axis=0) - polygon
            longest = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
            theta = float(np.arctan2(longest[1], longest[0]))
        rotated = _rotate(polygon, -theta)
        centre = np.mean(rotated, axis=0)
        half = 0.5 * expansion * max(float(np.max(np.ptp(rotated, axis=0))), 1e-8)
        corner = centre - half
        local_domain = None if domain is None else _rotate(domain, -theta) - corner
        return cls._build(corner[0], corner[1], 2.0 * half, theta, support, rotated - corner, local_domain)

    @classmethod
    def _build(cls, x0, y0, L, theta, support, polygon, domain):
        if support not in SUPPORTS:
            raise ValueError(f"support must be one of {SUPPORTS}")
        if support == "polygon" and polygon is None:
            raise ValueError("a polygon support needs the polygon")
        square = np.array([[0.0, 0.0], [L, 0.0], [L, L], [0.0, L]])
        if support == "square":
            region = square
        elif support == "polygon":
            region = clip_to_convex(polygon, square)
        else:
            region = circle_polygon([0.5 * L, 0.5 * L], 0.5 * L)
        if domain is not None:
            region = clip_to_convex(region, domain)
        area = np.pi * (0.5 * L) ** 2 if support == "circle" and domain is None else polygon_area(region)
        return cls(float(x0), float(y0), float(L), float(theta), support, polygon, region, float(area))


def voronoi_weights(x, y, window):
    """Areas of the Voronoi cells of the local sample points, clipped to the window region and scaled to sum to its area."""
    x = np.asarray(x, dtype=float)
    if x.size < 4:
        return np.full(x.size, window.area / max(x.size, 1))
    points = np.column_stack([x, np.asarray(y, dtype=float)])
    region = window.region
    planes = _planes(region)
    span = float(np.max(np.ptp(np.vstack([points, region]), axis=0)))
    frame = np.mean(region, axis=0) + 10.0 * span * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    diagram = Voronoi(np.vstack([points, frame]))
    areas = np.zeros(len(points))
    for index in range(len(points)):
        cell = diagram.vertices[diagram.regions[diagram.point_region[index]]]
        crossed = np.any(cell @ planes[:, :2].T + planes[:, 2] < 0.0, axis=0)
        areas[index] = polygon_area(_clip(cell, planes[crossed]) if np.any(crossed) else cell)
    return areas * (window.area / np.sum(areas))


def in_convex_polygon(points, polygon):
    """Whether each point lies in or on the convex polygon, of either orientation.

    Points within a relative tolerance of an edge count as on it, so that
    samples lying on a cell edge stay inside after the window rotation.
    """
    points = np.asarray(points, dtype=float)
    polygon = np.asarray(polygon, dtype=float)
    after = np.roll(polygon, -1, axis=0)
    cross = ((points[:, None, 0] - after[:, 0]) * (polygon[:, 1] - after[:, 1])
             - (polygon[:, 0] - after[:, 0]) * (points[:, None, 1] - after[:, 1]))
    tolerance = 1e-10 * max(float(np.max(np.ptp(polygon, axis=0))), 1.0) ** 2
    return ~(np.any(cross < -tolerance, axis=1) & np.any(cross > tolerance, axis=1))


def clip_to_convex(polygon, convex):
    """The polygon clipped to a convex polygon (Sutherland-Hodgman)."""
    return _clip(np.asarray(polygon, dtype=float), _planes(convex))


def polygon_area(vertices):
    vertices = np.asarray(vertices, dtype=float)
    if len(vertices) < 3:
        return 0.0
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def circle_polygon(centre, radius, count=1024):
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.asarray(centre, dtype=float) + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def _rotate(points, angle):
    points = np.asarray(points, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]])


def _planes(convex):
    """Inward half-planes a x + b y + c >= 0 of a convex polygon."""
    convex = np.asarray(convex, dtype=float)
    if np.dot(convex[:, 0], np.roll(convex[:, 1], -1)) - np.dot(convex[:, 1], np.roll(convex[:, 0], -1)) < 0.0:
        convex = convex[::-1]
    edges = np.roll(convex, -1, axis=0) - convex
    a, b = -edges[:, 1], edges[:, 0]
    return np.column_stack([a, b, -(a * convex[:, 0] + b * convex[:, 1])])


def _clip(vertices, planes):
    clipped = np.asarray(vertices, dtype=float)
    for a, b, c in planes:
        if len(clipped) == 0:
            break
        output = []
        x_prev, y_prev = clipped[-1]
        g_prev = a * x_prev + b * y_prev + c
        for x_curr, y_curr in clipped:
            g_curr = a * x_curr + b * y_curr + c
            if g_prev * g_curr < 0.0:
                t = g_prev / (g_prev - g_curr)
                output.append([x_prev + t * (x_curr - x_prev), y_prev + t * (y_curr - y_prev)])
            if g_curr >= 0.0:
                output.append([x_curr, y_curr])
            x_prev, y_prev, g_prev = x_curr, y_curr, g_curr
        clipped = np.asarray(output, dtype=float)
    return clipped
