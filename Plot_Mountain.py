# Plot_Mountain.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script reads the mountain-wave EMS CSV tables of the idealized and the Alps orography and rebuilds both figures.

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LightSource, LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

from Module_Plot_Template import apply_james_style, label_size, mm, tick_size, title_size


csv_dir = Path("./csv")
figure_dir = Path("./figures")
cases = [
    {
        "name": "Mountain",
        "map_ticks": [-50, 0, 50],
        "z_ticks": [0.0, 1.0],
        "z_aspect": 0.45,
        "relief_step_km": 0.2,
        "contour_levels_km": [0.25, 0.5],
        "contour_smoothing_km": 1.0,
        "surface_smoothing_km": 0.3,
        "scene_spacing_km": 0.4,
    },
    {
        "name": "MountainAlps",
        "map_ticks": [-200, 0, 200],
        "z_ticks": [0.0, 3.0],
        "z_aspect": 0.35,
        "relief_step_km": 0.5,
        "contour_levels_km": [1.0, 2.0],
        "contour_smoothing_km": 5.0,
        "surface_smoothing_km": 2.5,
        "scene_spacing_km": 1.361,
    },
]
figure_width_mm = 139.7
map_mm = 42.0
legend_gap_mm = 2.5
legend_mm = 11.0
label_mm = 6.5
column_gap_mm = 3.5
left_margin_mm = 11.0
row_gap_mm = 8.0
top_mm = 6.0
bottom_mm = 9.5
strip_fraction = 0.28
strip_clearance_mm = 1.5
frame_width = 0.6
view = {"elev": 35.0, "azim": -120.0}
light = LightSource(azdeg=300.0, altdeg=35.0)
line_halfwidth_cells = 0.9
outline_width_cells = 2.2
edge_band_cells = 2.0
edge_band_height = 0.01
axis_label_pad = 0.5
text_color = "#242424"
hatch_color = "#454545"
orography_colors = ["#ffffff", "#ececea", "#d4d4d1", "#adada9", "#82827e", "#585854"]
wind_colors = ["#255c99", "#5f95c8", "#a8cce2", "#e7f0f3", "#ffffff", "#fff0eb", "#f6b5a4", "#e36f62", "#b43b4a"]
mode_colors = ["#ffffff", "#d6e6e0", "#9ec4b9", "#5c9589", "#1f5f57"]
loss_colors = ["#ffffff", "#fff8f5", "#fff0eb", "#fbd5ca", "#f6b5a4", "#ed9285", "#e36f62", "#cf5055", "#b43b4a"]


# Apply the shared style and the EMS-specific figure settings.
def apply_mountain_style():
    apply_james_style()
    plt.rcParams.update({
        "legend.fontsize": 7,
        "axes.edgecolor": text_color,
        "axes.labelcolor": text_color,
        "xtick.color": text_color,
        "ytick.color": text_color,
        "savefig.dpi": 600,
    })


# Build a binned colormap and norm from endpoint colors.
def categorical_gradient(colors, levels, name):
    bin_count = len(levels) - 1
    if len(colors) == bin_count:
        cmap = ListedColormap(colors, name=name)
    else:
        continuous = LinearSegmentedColormap.from_list(name, colors)
        cmap = continuous.resampled(bin_count)
    cmap.set_bad("white")
    return cmap, BoundaryNorm(levels, cmap.N)


# Convert cell centers to plotting cell edges.
def cell_edges(centers):
    centers = np.asarray(centers, dtype=float)
    midpoints = 0.5 * (centers[1:] + centers[:-1])
    first = centers[0] - (midpoints[0] - centers[0])
    last = centers[-1] + (centers[-1] - midpoints[-1])
    return np.concatenate([[first], midpoints, [last]])


# Format tick labels in math mode, so that negative values carry a minus sign.
def math_labels(values, digits=2):
    labels = []
    for value in values:
        value = round(float(value), digits)
        labels.append(f"${0.0 if value == 0.0 else value:g}$")
    return labels


# Convert a rectangle in mm to figure fractions.
def figure_rect(left_mm, bottom_mm, width_mm, height_mm, figure_height_mm):
    return [left_mm / figure_width_mm, bottom_mm / figure_height_mm, width_mm / figure_width_mm, height_mm / figure_height_mm]


# Return the smallest step from a list of round values that is at least the requested step.
def round_step(step, candidates=(0.1, 0.2, 0.25, 0.4, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)):
    for candidate in candidates:
        if candidate >= step - 1.0e-12:
            return candidate
    return candidates[-1]


# Return the bin boundaries and labelled ticks of the signed wind, with a white bin around zero.
def wind_levels(v_surface):
    peak = float(np.nanmax(np.abs(v_surface)))
    tick_step = round_step(2.0 * peak / 4.5)
    boundaries = tick_step / 2.0 * np.arange(-4.5, 5.0, 1.0)
    return boundaries, tick_step * np.arange(-2, 3)


# Return the CSV paths and the figure prefix of one case.
def case_paths(case):
    return {
        "terrain": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Terrain.csv",
        "modes": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Modes.csv",
        "summary": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Summary.csv",
        "figure": figure_dir / f"Banerjee_2026_Enufft_{case['name']}",
    }


# Read the scalar summary row from one Mountain summary CSV.
def read_summary_row(summary_csv):
    with summary_csv.open("r", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = rows[0]
    integer_names = ("wave_modes", "selected_cells", "xgrid", "ygrid", "ems_min_k")
    return {key: value if key == "orography" else int(value) if key in integer_names else float(value) for key, value in row.items()}


# Read the fine-grid topography table and rebuild its arrays.
def read_terrain_data(terrain_csv):
    rows = []
    with terrain_csv.open("r", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    x_size = max(int(row["x_index"]) for row in rows) + 1
    y_size = max(int(row["y_index"]) for row in rows) + 1
    x_km = np.zeros(x_size, dtype=float)
    y_km = np.zeros(y_size, dtype=float)
    full_topography_km = np.zeros((y_size, x_size), dtype=float)
    for row in rows:
        x_index = int(row["x_index"])
        y_index = int(row["y_index"])
        x_km[x_index] = float(row["x_km"])
        y_km[y_index] = float(row["y_km"])
        full_topography_km[y_index, x_index] = float(row["full_topography_km"])
    return x_km, y_km, full_topography_km


# Read the final surface-field table and rebuild its arrays.
def read_mode_data(modes_csv):
    rows = []
    with modes_csv.open("r", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    x_size = max(int(row["column_index"]) for row in rows) + 1
    y_size = max(int(row["row_index"]) for row in rows) + 1
    x_km = np.zeros(x_size, dtype=float)
    y_km = np.zeros(y_size, dtype=float)
    v_surface = np.zeros((y_size, x_size), dtype=float)
    mode_count = np.zeros((y_size, x_size), dtype=float)
    power_fraction = np.zeros((y_size, x_size), dtype=float)
    for row in rows:
        x_index = int(row["column_index"])
        y_index = int(row["row_index"])
        x_km[x_index] = float(row["x_km"])
        y_km[y_index] = float(row["y_km"])
        v_surface[y_index, x_index] = float(row["v_surface_ms"])
        mode_count[y_index, x_index] = float(row["launch_mode_count"])
        power_fraction[y_index, x_index] = float(row["launch_power_fraction"])
    return x_km, y_km, v_surface, mode_count, power_fraction


# Read the CSV tables of one case into one dictionary.
def load_case(case):
    paths = case_paths(case)
    x_topo_km, y_topo_km, topography_km = read_terrain_data(paths["terrain"])
    x_km, y_km, v_surface, mode_count, power_fraction = read_mode_data(paths["modes"])
    return {
        "setup": read_summary_row(paths["summary"]),
        "x_topo_km": x_topo_km,
        "y_topo_km": y_topo_km,
        "topography_km": topography_km,
        "x_km": x_km,
        "y_km": y_km,
        "v_surface": v_surface,
        "mode_count": mode_count,
        "power_loss_percent": np.where(power_fraction > 0.0, (1.0 - power_fraction) * 100.0, np.nan),
    }


# Return the bins, colormap, norm and ticks of every panel quantity of one case.
def panel_scales(data, case):
    wave_modes = int(data["setup"]["wave_modes"])
    wind_boundaries, wind_ticks = wind_levels(data["v_surface"])
    wind_cmap, wind_norm = categorical_gradient(wind_colors, wind_boundaries, "ems_wind")
    mode_boundaries = np.arange(-0.5, wave_modes + 1.5, 1.0)
    mode_cmap, mode_norm = categorical_gradient(mode_colors, mode_boundaries, "ems_modes")
    mode_ticks = np.arange(0, wave_modes + 1, 2 if wave_modes <= 12 else 10)
    allowance = 100.0 * (1.0 - float(data["setup"]["ems_min_a"]))
    loss_boundaries = np.linspace(0.0, allowance, 11)
    loss_cmap, loss_norm = categorical_gradient(loss_colors, loss_boundaries, "ems_power_loss")
    step = case["relief_step_km"]
    relief_top = step * np.ceil(float(np.nanmax(data["topography_km"])) / step - 1.0e-9)
    relief_ticks = np.arange(0.0, relief_top + 1.0e-9, step if relief_top / step <= 6 else 2.0 * step)
    relief_cmap = LinearSegmentedColormap.from_list("ems_orography", orography_colors)
    return {
        "wind": (wind_boundaries, wind_cmap, wind_norm, wind_ticks),
        "mode": (mode_boundaries, mode_cmap, mode_norm, mode_ticks),
        "loss": (loss_boundaries, loss_cmap, loss_norm, loss_boundaries[::2]),
        "relief": (relief_cmap, Normalize(0.0, relief_top), relief_ticks),
    }


# Close the frame of a map, set its ticks and give it the panel letter and a left-aligned title.
def style_map(axis, letter, title, limit_km, ticks, show_x=True, show_y=True):
    axis.set_xlim(-limit_km, limit_km)
    axis.set_ylim(-limit_km, limit_km)
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(math_labels(ticks, 0))
    axis.set_yticklabels(math_labels(ticks, 0))
    axis.set_aspect("equal", adjustable="box")
    axis.set_facecolor((1, 1, 1, 0))
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(frame_width)
        spine.set_color(text_color)
    axis.tick_params(length=2.5, width=frame_width, labelsize=tick_size, pad=1.5, labelbottom=show_x, labelleft=show_y)
    axis.set_xlabel(r"$x$ [km]" if show_x else "", fontsize=label_size, labelpad=1.5)
    axis.set_ylabel(r"$y$ [km]" if show_y else "", fontsize=label_size, labelpad=1.0)
    axis.set_title(f"({letter})  {title}", loc="left", fontsize=title_size, pad=3.0, color=text_color)


# Draw one gridded field as cells on the model grid.
def draw_cells(axis, data, values, cmap, norm):
    x_edges = cell_edges(data["x_km"])
    y_edges = cell_edges(data["y_km"])
    axis.imshow(values, origin="lower", extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]), cmap=cmap, norm=norm, interpolation="nearest", aspect="equal", zorder=1)


# Return the outline field, padded by its edge values, and the smoothed height field of the fine terrain.
def map_terrain(data, case):
    x_km = data["x_topo_km"]
    y_km = data["y_topo_km"]
    spacing = float(x_km[1] - x_km[0])
    pad = lambda values: np.concatenate([[values[0] - spacing], values, [values[-1] + spacing]])
    land = gaussian_filter(np.pad((data["topography_km"] > 0.0).astype(float), 1, mode="edge"), 1.0)
    contour = gaussian_filter(data["topography_km"], case["contour_smoothing_km"] / spacing)
    return pad(x_km), pad(y_km), land, x_km, y_km, contour


# Draw the terrain outline h = 0 and the height contours over one map.
def add_terrain_lines(axis, terrain, case):
    x_padded, y_padded, land, x_km, y_km, contour = terrain
    axis.contour(x_padded, y_padded, land, levels=[0.5], colors=[text_color], linewidths=0.5, alpha=0.85, zorder=4)
    axis.contour(x_km, y_km, contour, levels=case["contour_levels_km"], colors=[hatch_color], linewidths=0.35, alpha=0.75, zorder=4)


# Draw a vertical legend whose bars count the cells in every color bin, next to a color strip with the tick labels.
def add_histogram_legend(figure, rect, boundaries, cmap, counts, ticks, labels):
    axis = figure.add_axes(rect)
    gap = 0.06
    low = float(boundaries[0])
    high = float(boundaries[-1])
    bar_space = 0.92 * (1.0 - strip_fraction - gap)
    largest = max(float(np.max(counts)), 1.0)
    for index, (lower, upper, count) in enumerate(zip(boundaries[:-1], boundaries[1:], counts)):
        color = cmap(index)
        axis.add_patch(Rectangle((1.0 - strip_fraction, lower), strip_fraction, upper - lower, facecolor=color, edgecolor="none", zorder=1))
        if count > 0:
            length = bar_space * count / largest
            inset = 0.08 * (upper - lower)
            axis.add_patch(Rectangle((1.0 - strip_fraction - gap - length, lower + inset), length, upper - lower - 2.0 * inset, facecolor=color, edgecolor=text_color, linewidth=0.25, zorder=1))
    axis.add_patch(Rectangle((1.0 - strip_fraction, low), strip_fraction, high - low, facecolor="none", edgecolor=text_color, linewidth=frame_width, zorder=3))
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(low, high)
    axis.set_xticks([])
    axis.yaxis.tick_right()
    axis.set_yticks(ticks)
    axis.set_yticklabels(labels)
    axis.tick_params(axis="y", labelsize=tick_size, length=2.0, width=frame_width, pad=1.2, colors=text_color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_facecolor((1, 1, 1, 0))


# Draw the orography colorbar as a plain strip at the position of the strips of the histogram legends.
def add_relief_strip(figure, rect, cmap, norm, ticks):
    axis = figure.add_axes(rect)
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axis, ticks=ticks)
    colorbar.outline.set_linewidth(frame_width)
    colorbar.minorticks_off()
    colorbar.ax.tick_params(labelsize=tick_size, length=2.0, width=frame_width, pad=1.2, colors=text_color)
    colorbar.ax.set_yticklabels(math_labels(ticks, 1))


# Return the terrain of the whole model domain on a regular grid, zero outside the fine grid, with its contour field.
def build_scene(data, case):
    limit = float(cell_edges(data["x_km"])[-1])
    spacing = case["scene_spacing_km"]
    count = int(round(2.0 * limit / spacing))
    x_values = np.linspace(-limit + spacing / 2.0, limit - spacing / 2.0, count)
    y_values = x_values.copy()
    x_fine = data["x_topo_km"]
    y_fine = data["y_topo_km"]
    interpolator = RegularGridInterpolator((y_fine, x_fine), data["topography_km"], bounds_error=False, fill_value=0.0)
    yy, xx = np.meshgrid(y_values, x_values, indexing="ij")
    query = np.stack([np.clip(yy, y_fine[0], y_fine[-1]), np.clip(xx, x_fine[0], x_fine[-1])], axis=-1)
    half = 0.5 * float(x_fine[1] - x_fine[0])
    inside = (xx >= x_fine[0] - half) & (xx <= x_fine[-1] + half) & (yy >= y_fine[0] - half) & (yy <= y_fine[-1] + half)
    raw = np.where(inside, np.clip(interpolator(query), 0.0, None), 0.0)
    return {
        "x": x_values,
        "y": y_values,
        "raw": raw,
        "h": np.where(raw > 0.0, gaussian_filter(raw, case["surface_smoothing_km"] / spacing), 0.0),
        "contour": gaussian_filter(raw, case["contour_smoothing_km"] / spacing),
        "limit": limit,
        "spacing": spacing,
    }


# Return the strength of contour lines of constant width in plan view, from the distance of every vertex to the level.
def line_strength(field, levels, spacing):
    gradient_y, gradient_x = np.gradient(field, spacing)
    gradient = np.maximum(np.hypot(gradient_x, gradient_y), 1.0e-9)
    strength = np.zeros(field.shape)
    for level in levels:
        distance = np.abs(field - level) / gradient
        strength = np.maximum(strength, np.clip(1.0 - distance / (line_halfwidth_cells * spacing), 0.0, 1.0))
    return strength


# Return a solid band along the land side of the zero-height line, one cell inland so that it lies on drawn cells.
def outline_strength(raw):
    land = raw > 0.0
    if land.all():
        return np.zeros(raw.shape)
    distance = distance_transform_edt(land)
    return np.where(land & (distance >= 2.0), np.clip(1.0 - (distance - 2.0) / outline_width_cells, 0.0, 1.0), 0.0)


# Blend a line color into surface colors with a given strength.
def blend(colors, strength, color):
    return colors * (1.0 - strength[..., None]) + np.array(to_rgb(color)) * strength[..., None]


# Return the surface colors of the orography, white at zero, with relief shading and the outline and contours drawn in.
def surface_colors(scene, case, cmap, norm):
    h = scene["h"]
    exaggeration = case["z_aspect"] * 2.0 * scene["limit"] / float(norm.vmax)
    shade = light.hillshade(h, vert_exag=0.5 * exaggeration, dx=scene["spacing"], dy=scene["spacing"])
    weight = np.clip(h / (0.2 * float(norm.vmax)), 0.0, 1.0)[..., None]
    colors = cmap(norm(h))[..., :3] * (1.0 - 0.45 * (1.0 - shade[..., None]) * weight)
    colors = blend(colors, line_strength(scene["contour"], case["contour_levels_km"], scene["spacing"]) * 0.8, hatch_color)
    colors = blend(colors, outline_strength(scene["raw"]) * 0.9, text_color)
    return np.clip(colors, 0.0, 1.0)


# Return the box of the plotted domain of a 3D axis, base square, terrain and z axis, in figure mm.
def domain_box_mm(figure, axis, scene):
    figure.canvas.draw()
    projection = axis.get_proj()
    limit = scene["limit"]
    corners = np.array([(-limit, -limit, 0.0), (limit, -limit, 0.0), (limit, limit, 0.0), (-limit, limit, 0.0)])
    cx, cy, _ = proj3d.proj_transform(corners[:, 0], corners[:, 1], corners[:, 2], projection)
    xx, yy = np.meshgrid(scene["x"][::4], scene["y"][::4])
    drawn = scene["raw"][::4, ::4] > 0.0
    sx, sy, _ = proj3d.proj_transform(xx[drawn], yy[drawn], scene["h"][::4, ::4][drawn], projection)
    points = np.vstack([axis.transData.transform(np.column_stack([cx, cy])), axis.transData.transform(np.column_stack([sx, sy])), axis.transData.transform(np.asarray(axis.zaxis.line.get_xydata()))])
    to_mm = 25.4 / figure.dpi
    return points[:, 0].min() * to_mm, points[:, 1].min() * to_mm, points[:, 0].max() * to_mm, points[:, 1].max() * to_mm


# Return the box of the plotted domain together with the drawn tick labels and axis labels of a 3D axis, in figure mm.
def content_box_mm(figure, axis, scene):
    x_low, y_low, x_high, y_high = domain_box_mm(figure, axis, scene)
    renderer = figure.canvas.get_renderer()
    to_mm = 25.4 / figure.dpi
    for sub in (axis.xaxis, axis.yaxis, axis.zaxis):
        low, high = sorted(sub.get_view_interval())
        labels = [tick.label1 for tick in sub.get_major_ticks() if tick.get_loc() is not None and low - 1.0e-9 <= tick.get_loc() <= high + 1.0e-9 and tick.label1.get_text()]
        if sub.label.get_text():
            labels.append(sub.label)
        for label in labels:
            box = label.get_window_extent(renderer)
            x_low = min(x_low, box.x0 * to_mm)
            x_high = max(x_high, box.x1 * to_mm)
            y_low = min(y_low, box.y0 * to_mm)
            y_high = max(y_high, box.y1 * to_mm)
    return x_low, y_low, x_high, y_high


# Scale and move a 3D axis so that its plotted domain is centred on a point and its labels stay inside a region, in mm.
def fit_axis(figure, axis, scene, centre, region):
    figure_height_mm = figure.get_figheight() * 25.4
    for _ in range(8):
        core = domain_box_mm(figure, axis, scene)
        every = content_box_mm(figure, axis, scene)
        core_x = 0.5 * (core[0] + core[2])
        core_y = 0.5 * (core[1] + core[3])
        factor = min(
            (centre[0] - region[0]) / (core_x - every[0]),
            (region[2] - centre[0]) / (every[2] - core_x),
            (centre[1] - region[1]) / (core_y - every[1]),
            (region[3] - centre[1]) / (every[3] - core_y),
        )
        position = axis.get_position()
        left = centre[0] + (position.x0 * figure_width_mm - core_x) * factor
        bottom = centre[1] + (position.y0 * figure_height_mm - core_y) * factor
        axis.set_position([left / figure_width_mm, bottom / figure_height_mm, position.width * factor, position.height * factor])


# Draw the 3D orography of the whole domain with its frame and axes, centred on a point and kept inside a region.
def add_orography_panel(figure, centre, region, scene, case, cmap, norm):
    figure_height_mm = figure.get_figheight() * 25.4
    axis = figure.add_axes(figure_rect(region[0], region[1], region[2] - region[0], region[3] - region[1], figure_height_mm), projection="3d")
    axis.computed_zorder = False
    limit = scene["limit"]
    axis.set_proj_type("ortho")
    axis.view_init(**view)
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_zlim(0.0, float(norm.vmax))
    axis.set_box_aspect((1.0, 1.0, case["z_aspect"]), zoom=1.0)
    corners = [(-limit, -limit), (limit, -limit), (limit, limit), (-limit, limit)]
    direction = np.array([np.cos(np.radians(view["azim"])), np.sin(np.radians(view["azim"]))])
    far = int(np.argmin([np.dot(corner, direction) for corner in corners]))
    for index in range(4):
        start, end = corners[index], corners[(index + 1) % 4]
        behind = far in (index, (index + 1) % 4)
        axis.plot([start[0], end[0]], [start[1], end[1]], [0.0, 0.0], color=text_color, linewidth=frame_width, solid_capstyle="round", zorder=0.5 if behind else 2)
    xx, yy = np.meshgrid(scene["x"], scene["y"])
    band = limit - edge_band_cells * scene["spacing"]
    flat_edge = ((np.abs(xx) > band) | (np.abs(yy) > band)) & (scene["h"] < edge_band_height * float(norm.vmax))
    hidden = (scene["raw"] <= 0.0) | flat_edge
    surface = axis.plot_surface(xx, yy, np.ma.masked_where(hidden, scene["h"]), facecolors=surface_colors(scene, case, cmap, norm), rstride=1, cstride=1, linewidth=0.0, antialiased=False, shade=False, rasterized=True)
    surface.set_zorder(1)
    axis.set_xticks(case["map_ticks"])
    axis.set_yticks(case["map_ticks"])
    axis.set_zticks(case["z_ticks"])
    axis.set_xticklabels(math_labels(case["map_ticks"], 0))
    axis.set_yticklabels(math_labels(case["map_ticks"], 0))
    axis.set_zticklabels(math_labels(case["z_ticks"], 1))
    axis.tick_params(pad=-1.0, labelsize=tick_size, colors=text_color)
    axis.set_xlabel(r"$x$ [km]", labelpad=axis_label_pad, fontsize=tick_size + 1)
    axis.set_ylabel(r"$y$ [km]", labelpad=axis_label_pad, fontsize=tick_size + 1)
    axis.grid(False)
    axis.set_facecolor((1, 1, 1, 0))
    for sub in (axis.xaxis, axis.yaxis, axis.zaxis):
        sub.pane.fill = False
        sub.pane.set_edgecolor((1, 1, 1, 0))
        sub.line.set_linewidth(frame_width)
        sub.line.set_color(text_color)
    fit_axis(figure, axis, scene, centre, region)


# Save the mountain-wave EMS figure as PNG and PDF.
def save_figure(figure, output_prefix):
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_prefix.with_suffix(".png"), dpi=600, transparent=True)
    figure.savefig(output_prefix.with_suffix(".pdf"), dpi=600, transparent=True)


# Read the CSV tables of one case and build its mountain-wave EMS figure.
def plot_case(case):
    paths = case_paths(case)
    print(f"Loading mountain-wave EMS CSV outputs, {case['name']}")
    data = load_case(case)
    apply_mountain_style()
    scales = panel_scales(data, case)
    scene = build_scene(data, case)
    terrain = map_terrain(data, case)
    print("Building figure from CSV data")
    block_mm = left_margin_mm + 2.0 * (map_mm + legend_gap_mm + legend_mm + label_mm) + column_gap_mm
    left_mm = left_margin_mm + (figure_width_mm - block_mm) / 2.0
    lefts = [left_mm, left_mm + map_mm + legend_gap_mm + legend_mm + label_mm + column_gap_mm]
    figure_height_mm = top_mm + 2.0 * map_mm + row_gap_mm + bottom_mm
    bottoms = [figure_height_mm - top_mm - map_mm, figure_height_mm - top_mm - 2.0 * map_mm - row_gap_mm]
    figure = plt.figure(figsize=(figure_width_mm * mm, figure_height_mm * mm))
    figure.patch.set_alpha(0.0)
    boxes = [(lefts[0], bottoms[0]), (lefts[1], bottoms[0]), (lefts[0], bottoms[1]), (lefts[1], bottoms[1])]
    legend_rects = [figure_rect(left + map_mm + legend_gap_mm, bottom, legend_mm, map_mm, figure_height_mm) for left, bottom in boxes]
    limit = float(cell_edges(data["x_km"])[-1])
    ticks = case["map_ticks"]
    relief_cmap, relief_norm, relief_ticks = scales["relief"]
    strip_left_mm = boxes[0][0] + map_mm + legend_gap_mm + (1.0 - strip_fraction) * legend_mm
    panel_right_mm = strip_left_mm - strip_clearance_mm
    centre = (0.5 * (boxes[0][0] + panel_right_mm), boxes[0][1] + 0.5 * map_mm)
    region = (boxes[0][0] - 9.0, boxes[0][1] - 1.5, panel_right_mm, boxes[0][1] + map_mm - 0.5)
    add_orography_panel(figure, centre, region, scene, case, relief_cmap, relief_norm)
    figure.text(boxes[0][0] / figure_width_mm, (boxes[0][1] + map_mm) / figure_height_mm + 3.0 / 72.0 / figure.get_figheight(), r"(a)  Orography $h$ [km]", fontsize=title_size, ha="left", va="baseline", color=text_color)
    add_relief_strip(figure, figure_rect(strip_left_mm, boxes[0][1], strip_fraction * legend_mm, map_mm, figure_height_mm), relief_cmap, relief_norm, relief_ticks)
    axes = [figure.add_axes(figure_rect(left, bottom, map_mm, map_mm, figure_height_mm)) for left, bottom in boxes[1:]]
    selected = data["mode_count"] > 0
    panels = [
        ("b", r"Meridional wind $v$ [m s$^{-1}$]", data["v_surface"], data["v_surface"].ravel(), scales["wind"], 2, False, False),
        ("c", r"Launch-mode count $K^{\star}$", data["mode_count"], data["mode_count"][selected], scales["mode"], 0, True, True),
        ("d", r"Power loss $|\Delta\mathcal{A}/\mathcal{A}|$ [%]", np.ma.masked_invalid(data["power_loss_percent"]), data["power_loss_percent"][selected], scales["loss"], 1, True, False),
    ]
    for axis, legend_rect, (letter, title, values, samples, scale, digits, show_x, show_y) in zip(axes, legend_rects[1:], panels):
        boundaries, cmap, norm, scale_ticks = scale
        counts, _ = np.histogram(samples, bins=boundaries)
        draw_cells(axis, data, values, cmap, norm)
        add_terrain_lines(axis, terrain, case)
        style_map(axis, letter, title, limit, ticks, show_x=show_x, show_y=show_y)
        add_histogram_legend(figure, legend_rect, boundaries, cmap, counts, scale_ticks, math_labels(scale_ticks, digits))
    save_figure(figure, paths["figure"])
    plt.close(figure)
    print(f"Figure saved to {paths['figure']}.png")


# Build the mountain-wave EMS figures of both cases.
def main():
    for case in cases:
        if case_paths(case)["summary"].exists():
            plot_case(case)
        else:
            print(f"Skipping {case['name']}, run Code_Mountain.py first")


if __name__ == "__main__":
    main()
