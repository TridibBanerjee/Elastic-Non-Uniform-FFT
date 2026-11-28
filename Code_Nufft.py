# Code_Nufft.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This script computes the NUFFT-versus-DFT kernel comparison and writes the scattered terrain samples, Fourier coefficients, and error summaries to CSV.

import numpy as np
from pathlib import Path

import enufft

from Module_Csv import write_modes_csv, write_summary_csv, write_terrain_csv
from Module_Orography import generate_dem_points, irregular_orography


csv_dir = Path("./csv")
terrain_csv = csv_dir / "Banerjee_2026_Enufft_Nufft_Terrain.csv"
modes_csv = csv_dir / "Banerjee_2026_Enufft_Nufft_Modes.csv"
summary_csv = csv_dir / "Banerjee_2026_Enufft_Nufft_Summary.csv"
random_seed = 42
lx = 10.0
ly = 10.0
mode_limit = 20
q_dem = 2000
dem_distribution = "moderate"
sigma = 1.5
kernel_width = 8
terrain_specs = [("Multi-peak", "multi_peak"), ("Meandering ridge", "ridge"), ("Basin and peaks", "basin")]
m_values = np.arange(-mode_limit, mode_limit + 1)
n_values = np.arange(-mode_limit, mode_limit + 1)
# The Kaiser-Bessel kernel with the Beatty shape (optimized) and with the fixed shape gamma = 2.34 (baseline).
kernels = {"optimized": enufft.kernel("kb", w=kernel_width, sigma=sigma), "baseline": enufft.kernel("kb", w=kernel_width, sigma=sigma, gamma=2.34)}


# Compute the fixed DEM realization, the terrain heights, and the two kernel comparisons.
def run_case_studies():
    np.random.seed(random_seed)
    x_dem, y_dem = generate_dem_points(q_dem, lx, ly, dem_distribution)
    case_results = []
    for title, kind in terrain_specs:
        h_dem = irregular_orography(x_dem, y_dem, kind)
        dft_coefficients = enufft.dft(x_dem, y_dem, h_dem, mode_limit, mode_limit, lx, ly)
        nufft_coefficients = {name: enufft.nufft(x_dem, y_dem, h_dem, mode_limit, mode_limit, lx, ly, kernel=kern) for name, kern in kernels.items()}
        optimized_error = nufft_coefficients["optimized"] - dft_coefficients
        baseline_error = nufft_coefficients["baseline"] - dft_coefficients
        case_results.append({
            "title": title,
            "kind": kind,
            "h_dem": h_dem,
            "h_dft": dft_coefficients,
            "h_nufft_optimized": nufft_coefficients["optimized"],
            "h_nufft_baseline": nufft_coefficients["baseline"],
            "error_optimized": optimized_error,
            "error_baseline": baseline_error,
        })
    all_errors_optimized = np.concatenate([np.abs(result["error_optimized"]).ravel() for result in case_results])
    all_errors_baseline = np.concatenate([np.abs(result["error_baseline"]).ravel() for result in case_results])
    return {
        "x_dem": x_dem,
        "y_dem": y_dem,
        "case_results": case_results,
        "all_errors_optimized": all_errors_optimized,
        "all_errors_baseline": all_errors_baseline,
    }


# Compute the full comparison and write every plot-ready table to disk.
def main():
    nx_aux = ny_aux = enufft.grid_size(mode_limit, sigma)
    case_data = run_case_studies()
    csv_dir.mkdir(parents=True, exist_ok=True)
    write_terrain_csv(case_data, terrain_csv)
    write_modes_csv(case_data, modes_csv, m_values, n_values)
    write_summary_csv(case_data, summary_csv)
    optimized_median = np.median(case_data["all_errors_optimized"])
    baseline_median = np.median(case_data["all_errors_baseline"])
    optimized_mean = np.mean(case_data["all_errors_optimized"])
    baseline_mean = np.mean(case_data["all_errors_baseline"])
    print("NUFFT kernel comparison")
    print(f"Q={q_dem}, density={dem_distribution}, auxiliary grid={nx_aux}x{ny_aux}, kernel width={kernel_width}")
    print("\nError summary")
    print(f"optimized median |error| = {optimized_median:.3e}")
    print(f"baseline  median |error| = {baseline_median:.3e}")
    print(f"optimized mean   |error| = {optimized_mean:.3e}")
    print(f"baseline  mean   |error| = {baseline_mean:.3e}")
    print(f"\nWrote {terrain_csv}")
    print(f"Wrote {modes_csv}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
