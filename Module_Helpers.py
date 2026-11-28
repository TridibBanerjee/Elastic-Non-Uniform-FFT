# Module_Helpers.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This module stores small general helper functions shared by ENUFFT cases.

import numpy as np
from scipy.spatial import Voronoi


# Compute the positive planar area of one polygon.
def polygon_area_2d(vertices):
    vertices = np.asarray(vertices, dtype=float)
    if len(vertices) < 3:
        return 0.0
    x_values = vertices[:, 0]
    y_values = vertices[:, 1]
    return 0.5 * abs(np.dot(x_values, np.roll(y_values, -1)) - np.dot(y_values, np.roll(x_values, -1)))


# Clip one polygon to the half-planes a x + b y + c >= 0 with the Sutherland-Hodgman algorithm.
def clip_polygon_to_planes(vertices, planes):
    clipped = np.asarray(vertices, dtype=float)
    if len(clipped) == 0:
        return clipped
    for a_value, b_value, c_value in planes:
        output = []
        x_prev, y_prev = clipped[-1]
        g_prev = a_value * x_prev + b_value * y_prev + c_value
        for x_curr, y_curr in clipped:
            g_curr = a_value * x_curr + b_value * y_curr + c_value
            if g_prev * g_curr < 0.0:
                t_cross = g_prev / (g_prev - g_curr)
                output.append([x_prev + t_cross * (x_curr - x_prev), y_prev + t_cross * (y_curr - y_prev)])
            if g_curr >= 0.0:
                output.append([x_curr, y_curr])
            x_prev, y_prev, g_prev = x_curr, y_curr, g_curr
        clipped = np.asarray(output, dtype=float)
        if len(clipped) == 0:
            return clipped
    return clipped


# Clip one polygon to an axis-aligned rectangular box.
def clip_polygon_to_box(vertices, x_min, x_max, y_min, y_max):
    planes = np.array([
        [1.0, 0.0, -x_min],
        [-1.0, 0.0, x_max],
        [0.0, 1.0, -y_min],
        [0.0, -1.0, y_max],
    ], dtype=float)
    return clip_polygon_to_planes(vertices, planes)


# Return the inward half-planes a x + b y + c >= 0 of one convex polygon.
def convex_polygon_planes(vertices):
    vertices = np.asarray(vertices, dtype=float)
    if np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1)) - np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1)) < 0.0:
        vertices = vertices[::-1]
    edges = np.roll(vertices, -1, axis=0) - vertices
    a_values = -edges[:, 1]
    b_values = edges[:, 0]
    c_values = -(a_values * vertices[:, 0] + b_values * vertices[:, 1])
    return np.column_stack([a_values, b_values, c_values])


# Approximate one circle by a regular counter-clockwise polygon.
def circle_polygon(center, radius, vertex_count=1024):
    angles = np.linspace(0.0, 2.0 * np.pi, vertex_count, endpoint=False)
    return np.asarray(center, dtype=float) + float(radius) * np.column_stack([np.cos(angles), np.sin(angles)])


# Compute the area of each sample's Voronoi cell clipped to one convex support polygon.
def clipped_voronoi_areas(x_values, y_values, support_vertices):
    points = np.column_stack([x_values, y_values])
    planes = convex_polygon_planes(support_vertices)
    support_vertices = np.asarray(support_vertices, dtype=float)
    span = float(np.max(np.ptp(np.vstack([points, support_vertices]), axis=0)))
    frame = np.mean(support_vertices, axis=0) + 10.0 * span * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    diagram = Voronoi(np.vstack([points, frame]))
    areas = np.zeros(len(points), dtype=float)
    for index in range(len(points)):
        cell = diagram.vertices[diagram.regions[diagram.point_region[index]]]
        crossed = np.any(cell @ planes[:, :2].T + planes[:, 2] < 0.0, axis=0)
        areas[index] = polygon_area_2d(clip_polygon_to_planes(cell, planes[crossed]) if np.any(crossed) else cell)
    return areas


# Compute the area of one polygon after clipping it to an axis-aligned box.
def polygon_box_intersection_area(vertices, x_min, x_max, y_min, y_max):
    clipped = clip_polygon_to_box(vertices, x_min, x_max, y_min, y_max)
    return polygon_area_2d(clipped)


# Test which points lie inside one triangle.
def points_in_triangle_mask(points, triangle_vertices):
    v0, v1, v2 = triangle_vertices
    d1 = (points[:, 0] - v1[0]) * (v0[1] - v1[1]) - (v0[0] - v1[0]) * (points[:, 1] - v1[1])
    d2 = (points[:, 0] - v2[0]) * (v1[1] - v2[1]) - (v1[0] - v2[0]) * (points[:, 1] - v2[1])
    d3 = (points[:, 0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (points[:, 1] - v0[1])
    has_negative = (d1 < 0.0) | (d2 < 0.0) | (d3 < 0.0)
    has_positive = (d1 > 0.0) | (d2 > 0.0) | (d3 > 0.0)
    return ~(has_negative & has_positive)


# Compute the planar area of one triangle.
def triangle_area_2d(v0, v1, v2):
    return 0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]))


# Write enough digits that saved tables recover the same floating-point value.
def format_float(value):
    return f"{float(value):.18e}"
