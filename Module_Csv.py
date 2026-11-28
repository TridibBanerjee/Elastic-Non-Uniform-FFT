# Module_Csv.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This module stores the shared CSV-writing functions for ENUFFT cases.

import csv
import numpy as np

from Module_Helpers import format_float


# Write a list of dictionaries with first-seen column order.
def write_dict_rows_csv(rows, output_path):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Write the sorted EMS spectra E(j) for every theory example.
def write_ems_spectra_csv(case_results, spectra_csv):
    with spectra_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["spectrum_index", "spectrum_title", "spectrum_label", "j_mode", "energy"])
        for spectrum_index, result in enumerate(case_results):
            for j_mode, energy in enumerate(result["ems"]["e_sorted"], start=1):
                writer.writerow([spectrum_index, result["title"], result["label"], j_mode, format_float(energy)])


# Write the EMS cumulative fractions and gap ratios for every retained j index.
def write_ems_modes_csv(case_results, modes_csv):
    with modes_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["spectrum_index", "spectrum_title", "spectrum_label", "j_mode", "cumulative_fraction", "gap_ratio", "in_window", "retained_mode"])
        for spectrum_index, result in enumerate(case_results):
            ems = result["ems"]
            for j_mode, cumulative_fraction in enumerate(ems["f_k"], start=1):
                if j_mode <= ems["g"].size:
                    gap_ratio = ems["g"][j_mode - 1]
                else:
                    gap_ratio = np.nan
                writer.writerow([
                    spectrum_index,
                    result["title"],
                    result["label"],
                    j_mode,
                    format_float(cumulative_fraction),
                    format_float(gap_ratio),
                    1 if j_mode <= ems["j_window"] else 0,
                    1 if j_mode <= ems["k_star"] else 0,
                ])


# Write the EMS scalar diagnostics and control parameters for each theory spectrum.
def write_ems_summary_csv(case_results, summary_csv, delta, w1, w2, alpha_min, alpha_max, k_min, k_max):
    with summary_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "spectrum_index", "spectrum_title", "spectrum_label", "delta", "w1", "w2", "alpha_min", "alpha_max", "k_min", "k_max",
            "j_star", "j_window", "sum_energy", "n_eff", "n_eff_clip", "n_eff_norm", "s_delta", "c_measure", "alpha_c", "k_star", "alpha_c_final",
        ])
        for spectrum_index, result in enumerate(case_results):
            ems = result["ems"]
            writer.writerow([
                spectrum_index,
                result["title"],
                result["label"],
                format_float(delta),
                format_float(w1),
                format_float(w2),
                format_float(alpha_min),
                format_float(alpha_max),
                k_min,
                k_max,
                ems["j_star"],
                ems["j_window"],
                format_float(ems["sum_e"]),
                format_float(ems["n_eff"]),
                format_float(ems["n_eff_clip"]),
                format_float(ems["n_eff_norm"]),
                format_float(ems["s_delta"]),
                format_float(ems["c"]),
                format_float(ems["alpha_c"]),
                ems["k_star"],
                format_float(ems["alpha_c_final"]),
            ])
