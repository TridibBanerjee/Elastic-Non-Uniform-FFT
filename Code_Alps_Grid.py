# Code_Alps_Grid.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script averages the SRTM tiles of the Alps onto the equidistant AEQD grid of the mountain-wave EMS test.

import sys

import numpy as np

from Module_Alps import dem_dir, earth_radius_km, read_srtm_tile, resolve_srtm_tile


tile_dir = dem_dir / "tiles_hgt"
output_npz = dem_dir / "alps_aeqd_200x200.npz"
lat_range = (44, 49)
lon_range = (5, 16)
center_lat = 46.5
center_lon = 10.5
side_km = 544.4
cell_count = 200
tile_samples = 3600


# Print one progress line immediately.
def progress(message=""):
    print(message, flush=True)


# Select the SRTM tile directory.
def source_tile_dir():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 Code_Alps_Grid.py [tile_dir]")
    if len(sys.argv) == 2:
        return sys.argv[1]
    return tile_dir


# Map latitudes and longitudes in degrees onto the azimuthal equidistant plane about the grid centre, in km.
def aeqd_xy(lat, lon):
    phi_center = np.radians(center_lat)
    phi, dlon = np.radians(lat), np.radians(lon - center_lon)
    distance = np.arccos(np.clip(np.sin(phi_center) * np.sin(phi) + np.cos(phi_center) * np.cos(phi) * np.cos(dlon), -1, 1))
    scale = earth_radius_km / np.sinc(distance / np.pi)
    return scale * np.cos(phi) * np.sin(dlon), scale * (np.cos(phi_center) * np.sin(phi) - np.sin(phi_center) * np.cos(phi) * np.cos(dlon))


# Add the heights of one tile to the sums and counts of the grid cells they fall in, in the order of the samples.
def accumulate_tile(height, lat_value, lon_value, total, count):
    lat = lat_value + 1 - np.arange(tile_samples) / tile_samples
    lon = lon_value + np.arange(tile_samples) / tile_samples
    x, y = aeqd_xy(lat[:, None], lon[None, :])
    spacing = side_km / cell_count
    rows = np.floor((y + side_km / 2) / spacing).astype(int)
    columns = np.floor((x + side_km / 2) / spacing).astype(int)
    inside = (rows >= 0) & (rows < cell_count) & (columns >= 0) & (columns < cell_count)
    np.add.at(total, (rows[inside], columns[inside]), height[:tile_samples, :tile_samples][inside])
    np.add.at(count, (rows[inside], columns[inside]), 1.0)


# Average the SRTM tiles onto the AEQD grid and write the cell means.
def main():
    source_dir = source_tile_dir()
    progress("Alps AEQD grid for the mountain-wave EMS test")
    progress(f"  Tiles {source_dir}")
    total = np.zeros((cell_count, cell_count))
    count = np.zeros((cell_count, cell_count))
    for lat_value in range(*lat_range):
        for lon_value in range(*lon_range):
            path = resolve_srtm_tile(source_dir, lat_value, lon_value)
            if not path.exists():
                raise FileNotFoundError(f"Missing SRTM tile {path}")
            height, _ = read_srtm_tile(path)
            accumulate_tile(height, lat_value, lon_value, total, count)
    mean = total / count
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_npz, elev_mean=mean, count=count, L=side_km, lat0=center_lat, lon0=center_lon)
    progress(f"  Domain {side_km:.1f} km x {side_km:.1f} km about {center_lat:.1f} N, {center_lon:.1f} E, grid {cell_count} x {cell_count}, cell {side_km / cell_count:.3f} km")
    progress(f"  Samples per cell {count.min():.0f} to {count.max():.0f}, mean height {mean.min():.1f} to {mean.max():.1f} m")
    progress(f"  Wrote {output_npz}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None
