# Code_Mountain.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script extracts the PinCFlow.jl mountain-wave EMS output of Run_Mountain.jl over the idealized and the Alps orography and writes plot-ready CSV tables.

from pathlib import Path

import h5py
import numpy as np

from Module_Csv import write_dict_rows_csv
from Module_Helpers import format_float


csv_dir = Path("./csv")
cases = [
    {
        "name": "Mountain",
        "input_hdf": Path("./Banerjee_2026_Enufft_MountainWaveEms.h5"),
        "orography": "idealized",
    },
    {
        "name": "MountainAlps",
        "input_hdf": Path("./Banerjee_2026_Enufft_MountainWaveEmsAlps.h5"),
        "orography": "alps",
        "input_npz": Path("./srtm_alps/alps_aeqd_200x200.npz"),
    },
]
# Constants of Run_Mountain.jl. The EMS delta and weights are fixed inside PinCFlow.jl 5.0.1, and the namelist entries below are read from the output.
default_setup = {
    "lx": 200000.0,
    "ly": 200000.0,
    "lz": 10000.0,
    "h0": 1000.0,
    "lambda0": 20000.0,
    "rlambda": 5.0,
    "wave_modes": 10,
    "u0": 10.0,
    "xgrid": 20,
    "ygrid": 20,
    "ems_d": 0.02,
    "ems_wp": 0.5,
    "ems_ws": 0.5,
    "ems_min_k": 0,
    "ems_min_a": 0.99,
    "ems_max_a": 1.0,
}
integer_names = ("wave_modes", "xgrid", "ygrid", "ems_min_k")
namelist_setup = {
    "lx": "domain/lx",
    "ly": "domain/ly",
    "lz": "domain/lz",
    "xgrid": "domain/x_size",
    "ygrid": "domain/y_size",
    "wave_modes": "wkb/wave_modes",
    "ems_min_k": "wkb/minimum_mode_count",
    "ems_min_a": "wkb/minimum_power_fraction",
    "ems_max_a": "wkb/maximum_power_fraction",
}


# Return the CSV paths of one case.
def case_csv_paths(case):
    return {
        "terrain": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Terrain.csv",
        "modes": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Modes.csv",
        "summary": csv_dir / f"Banerjee_2026_Enufft_{case['name']}_Summary.csv",
    }


# Read the final two-dimensional field from one PinCFlow dataset.
def read_last_snapshot(handle, name):
    values = np.asarray(handle[name])
    if values.ndim == 4:
        return values[-1, 0, :, :]
    if values.ndim == 3:
        return values[-1, :, :]
    if values.ndim == 2:
        return values
    raise ValueError(f"Cannot extract final snapshot from {name} with shape {values.shape}")


# Read the maximum over all output times of one surface field.
def read_time_maximum(handle, name, transform):
    values = np.asarray(handle[name], dtype=float)
    if values.ndim == 4:
        values = values[:, 0, :, :]
    return float(np.nanmax(transform(values)))


# Decode one string value written by HDF5.jl.
def read_string(dataset):
    value = np.asarray(dataset).item()
    return value.decode() if isinstance(value, bytes) else str(value)


# Read the run configuration from the namelists that PinCFlow.jl writes, on top of the constants of Run_Mountain.jl.
def read_setup_values(handle, case):
    setup = dict(default_setup)
    setup["orography"] = case["orography"]
    for name, path in namelist_setup.items():
        value = read_string(handle["namelists"][path])
        setup[name] = int(value) if name in integer_names else float(value)
    return setup


# Rebuild the analytical idealized orography on one plotting grid.
def fallback_full_topography(x_m, y_m, setup):
    xx, yy = np.meshgrid(x_m, y_m)
    h0 = float(setup["h0"])
    lambda0 = float(setup["lambda0"])
    rlambda = float(setup["rlambda"])
    wave_modes = int(setup["wave_modes"])
    radius = rlambda * lambda0 / 2.0
    radius_grid = np.sqrt(xx ** 2 + yy ** 2)
    resolved = np.where(radius_grid <= radius, h0 / 4.0 * (1.0 + np.cos(2.0 * np.pi * radius_grid / (rlambda * lambda0))), 0.0)
    kappa = 2.0 * np.pi * np.arange(1, wave_modes + 1) / lambda0
    full_topography = resolved.copy()
    for mode in range(1, wave_modes + 1):
        theta = 2.0 * np.pi * mode / wave_modes
        amplitude = resolved / kappa[mode - 1] / np.sum(1.0 / kappa)
        full_topography += amplitude * np.cos(kappa[mode - 1] * (np.cos(theta) * xx + np.sin(theta) * yy))
    return full_topography


# Rebuild the windowed Alps orography of Run_Mountain.jl, the coarse-cell means plus the deviations from them, on the fine grid of the AEQD cell means.
def alps_full_topography(input_npz, setup):
    elevation = np.asarray(np.load(input_npz)["elev_mean"], dtype=float)
    ny, nx = elevation.shape
    lx = float(setup["lx"])
    ly = float(setup["ly"])
    dx = lx / nx
    dy = ly / ny
    x_m = np.linspace(-(lx - dx) / 2.0, (lx - dx) / 2.0, nx)
    y_m = np.linspace(-(ly - dy) / 2.0, (ly - dy) / 2.0, ny)
    window = (1.0 + np.cos(2.0 * np.pi * x_m[None, :] / lx)) * (1.0 + np.cos(2.0 * np.pi * y_m[:, None] / ly)) / 4.0
    return x_m / 1000.0, y_m / 1000.0, elevation * window / 1000.0


# Rebuild the fine-grid topography used in the orography panel.
def read_topography(setup, case):
    if setup["orography"] == "alps":
        return alps_full_topography(case["input_npz"], setup)
    lx = float(setup["lx"])
    ly = float(setup["ly"])
    wave_modes = int(setup["wave_modes"])
    rlambda = int(round(float(setup["rlambda"])))
    nx = setup["xgrid"] // 2 * rlambda * (wave_modes // 2)
    ny = setup["ygrid"] // 2 * rlambda * (wave_modes // 2)
    dx = lx / 2.0 / nx
    dy = ly / 2.0 / ny
    x_m = np.linspace(-lx / 4.0 + dx / 2.0, lx / 4.0 - dx / 2.0, nx)
    y_m = np.linspace(-ly / 4.0 + dy / 2.0, ly / 4.0 - dy / 2.0, ny)
    return x_m / 1000.0, y_m / 1000.0, fallback_full_topography(x_m, y_m, setup) / 1000.0


# Load the mountain-wave EMS fields and setup from the HDF5 run output.
def read_mountain_output(case):
    with h5py.File(case["input_hdf"], "r") as handle:
        setup = read_setup_values(handle, case)
        topography_x_km, topography_y_km, full_topography_km = read_topography(setup, case)
        return {
            "time_seconds": float(np.asarray(handle["t"])[-1]),
            "x_km": np.asarray(handle["x"]) / 1000.0,
            "y_km": np.asarray(handle["y"]) / 1000.0,
            "v_surface": read_last_snapshot(handle, "v"),
            "mode_count": read_last_snapshot(handle, "launch_mode_count"),
            "power_fraction": read_last_snapshot(handle, "launch_power_fraction"),
            "v_surface_peak": read_time_maximum(handle, "v", np.abs),
            "mode_count_peak": read_time_maximum(handle, "launch_mode_count", lambda values: values),
            "power_loss_peak_percent": read_time_maximum(handle, "launch_power_fraction", lambda values: (1.0 - values) * 100.0),
            "topography_x_km": topography_x_km,
            "topography_y_km": topography_y_km,
            "full_topography_km": full_topography_km,
            "setup": setup,
        }


# Convert the fine-grid topography into CSV rows.
def build_terrain_rows(data):
    rows = []
    x_km = data["topography_x_km"]
    y_km = data["topography_y_km"]
    full_topography_km = data["full_topography_km"]
    for y_index, y_value in enumerate(y_km):
        for x_index, x_value in enumerate(x_km):
            rows.append({
                "x_index": x_index,
                "y_index": y_index,
                "x_km": format_float(x_value),
                "y_km": format_float(y_value),
                "full_topography_km": format_float(full_topography_km[y_index, x_index]),
            })
    return rows


# Convert final wind, retained count, and retained power into CSV rows.
def build_mode_rows(data):
    rows = []
    x_km = data["x_km"]
    y_km = data["y_km"]
    v_surface = data["v_surface"]
    mode_count = data["mode_count"]
    power_fraction = data["power_fraction"]
    power_loss_percent = np.where(power_fraction > 0.0, (1.0 - power_fraction) * 100.0, np.nan)
    for row_index, y_value in enumerate(y_km):
        for column_index, x_value in enumerate(x_km):
            rows.append({
                "column_index": column_index,
                "row_index": row_index,
                "x_km": format_float(x_value),
                "y_km": format_float(y_value),
                "v_surface_ms": format_float(v_surface[row_index, column_index]),
                "launch_mode_count": int(mode_count[row_index, column_index]),
                "launch_power_fraction": format_float(power_fraction[row_index, column_index]),
                "launch_power_loss_percent": format_float(power_loss_percent[row_index, column_index]),
            })
    return rows


# Build the scalar run-configuration and diagnostic summary row.
def build_summary_rows(data):
    setup = data["setup"]
    mode_count = data["mode_count"]
    power_fraction = data["power_fraction"]
    v_surface = data["v_surface"]
    active = mode_count > 0
    active_power = power_fraction[power_fraction > 0.0]
    row = {"orography": setup["orography"]}
    row.update({name: format_float(value) for name, value in setup.items() if name not in integer_names and name != "orography"})
    for name in integer_names:
        row[name] = int(setup[name])
    row["time_seconds"] = format_float(data["time_seconds"])
    row["time_minutes"] = format_float(data["time_seconds"] / 60.0)
    row["selected_cells"] = int(np.count_nonzero(active))
    row["mode_count_min"] = format_float(np.nanmin(mode_count))
    row["mode_count_max"] = format_float(np.nanmax(mode_count))
    row["mode_count_mean_selected"] = format_float(np.mean(mode_count[active])) if np.any(active) else format_float(np.nan)
    row["mode_count_peak_all_times"] = format_float(data["mode_count_peak"])
    row["power_fraction_min"] = format_float(np.nanmin(active_power)) if active_power.size else format_float(np.nan)
    row["power_fraction_max"] = format_float(np.nanmax(active_power)) if active_power.size else format_float(np.nan)
    row["power_loss_max_percent"] = format_float((1.0 - np.nanmin(active_power)) * 100.0) if active_power.size else format_float(np.nan)
    row["power_loss_peak_all_times_percent"] = format_float(data["power_loss_peak_percent"])
    row["v_surface_min_ms"] = format_float(np.nanmin(v_surface))
    row["v_surface_max_ms"] = format_float(np.nanmax(v_surface))
    row["v_surface_peak_all_times_ms"] = format_float(data["v_surface_peak"])
    return [row]


# Extract one HDF5 run output and write the CSV files used by its figure.
def extract_case(case):
    data = read_mountain_output(case)
    paths = case_csv_paths(case)
    write_dict_rows_csv(build_terrain_rows(data), paths["terrain"])
    write_dict_rows_csv(build_mode_rows(data), paths["modes"])
    write_dict_rows_csv(build_summary_rows(data), paths["summary"])
    active_power = data["power_fraction"][data["power_fraction"] > 0.0]
    print(f"Mountain-wave EMS extraction, {data['setup']['orography']} orography")
    print(f"input = {case['input_hdf']}")
    print(f"final time = {data['time_seconds']:.0f} s")
    print(f"selected cells = {np.count_nonzero(data['mode_count'] > 0)}")
    print(f"K* range = {np.nanmin(data['mode_count']):g}, {np.nanmax(data['mode_count']):g}")
    print(f"max power loss = {(1.0 - np.nanmin(active_power)) * 100.0:.6g} %")
    for path in paths.values():
        print(f"Wrote {path}")


# Extract both HDF5 run outputs and write all CSV files used by the figures.
def main():
    csv_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if case["input_hdf"].exists():
            extract_case(case)
        else:
            print(f"Skipping {case['name']}, {case['input_hdf']} not found")


if __name__ == "__main__":
    main()
