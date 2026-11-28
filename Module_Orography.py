# Module_Orography.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This module stores the DEM-point generation of the monochromatic test.

import numpy as np


# Evaluate the ridge-biased DEM density used by the monochromatic test.
def mono_ridge_density(x_values, y_values, domain_length_x, domain_length_y):
    ridge_1 = 0.30 * domain_length_x + 0.14 * domain_length_x * np.sin(2.0 * np.pi * y_values / domain_length_y + 0.7)
    ridge_2 = 0.72 * domain_length_x + 0.10 * domain_length_x * np.cos(2.0 * np.pi * y_values / domain_length_y - 0.4)
    ridge_dist_1 = np.abs(x_values - ridge_1) / (0.10 * domain_length_x)
    ridge_dist_2 = np.abs(x_values - ridge_2) / (0.12 * domain_length_x)
    waviness = 0.55 + 0.25 * np.sin(2.0 * np.pi * x_values / domain_length_x + 0.3) + 0.20 * np.cos(4.0 * np.pi * y_values / domain_length_y - 0.6) + 0.15 * np.sin(2.0 * np.pi * (x_values / domain_length_x + y_values / domain_length_y))
    waviness = np.clip(waviness, 0.05, None)
    return 0.20 + 0.90 * np.exp(-ridge_dist_1 ** 2) + 0.75 * np.exp(-ridge_dist_2 ** 2) + waviness


# Draw scattered DEM points from the ridge-biased sampling density.
def generate_dem_points(sample_count, domain_length_x, domain_length_y, distribution, random_seed=None):
    rng = np.random.default_rng(random_seed) if random_seed is not None else None
    if distribution == "mono_ridge":
        rng = np.random.default_rng() if rng is None else rng
        accepted_points = []
        total_trials = 0
        max_trials = max(200000, 70 * sample_count)
        while len(accepted_points) < sample_count and total_trials < max_trials:
            batch_size = min(8000, sample_count - len(accepted_points) + 3000)
            if domain_length_x == domain_length_y:
                candidates = rng.uniform(0.0, domain_length_x, size=(batch_size, 2))
            else:
                candidates = rng.uniform(0.0, 1.0, size=(batch_size, 2)) * np.array([domain_length_x, domain_length_y])
            probability = mono_ridge_density(candidates[:, 0], candidates[:, 1], domain_length_x, domain_length_y)
            probability /= np.max(probability) + 1e-12
            accepted_points.extend(candidates[rng.random(batch_size) < probability].tolist())
            total_trials += batch_size
        if len(accepted_points) < sample_count:
            raise RuntimeError(f"Could not generate {sample_count} DEM points after {total_trials} trials")
        accepted_points = np.asarray(accepted_points[:sample_count], dtype=float)
        return accepted_points[:, 0], accepted_points[:, 1]
    raise ValueError(f"Unknown DEM distribution: {distribution}")
