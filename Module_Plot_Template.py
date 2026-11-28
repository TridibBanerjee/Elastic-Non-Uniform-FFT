# Module_Plot_Template.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This module stores the shared plotting style and figure-export helpers for these ENUFFT plots.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


mm = 1.0 / 25.4

# Text block of the JAMES manuscript (agujournal2019.cls): \textwidth = 5.5 in, body text 10 pt in Latin Modern.
# Every figure is drawn at this width and included with width=\textwidth, so it is not rescaled and its
# font sizes are the printed sizes. Titles, axis labels, legends and colorbar labels use 8 pt, tick labels
# and annotations 7 pt, and numbers printed inside small map cells 5 pt. Computer Modern (cmr10 and the
# matching math fonts shipped with matplotlib) has the same design as the Latin Modern of the text.
text_width_in = 5.5
title_size = 8
label_size = 8
legend_size = 8
tick_size = 7
annotation_size = 7
cell_annotation_size = 5


# Figure size in inches at the full text width for a given height in inches.
def paper_figsize(height_in):
    return (text_width_in, height_in)


# Apply the shared figure style and return the recurring color choices.
def apply_james_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "pdf.fonttype": 42,
            "font.size": annotation_size,
            "axes.titlesize": title_size,
            "axes.labelsize": label_size,
            "xtick.labelsize": tick_size,
            "ytick.labelsize": tick_size,
            "legend.fontsize": legend_size,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "grid.color": "#6f6f6f",
            "savefig.dpi": 600,
            "hatch.linewidth": 0.8,
        }
    )
    return {
        "baseline_hist_color": "#f06b4f",
        "optimized_hist_color": "#4aa3df",
        "baseline_median_color": "#c0392b",
        "optimized_median_color": "#1f78b4",
        "terrain_cmap": plt.get_cmap("YlOrRd_r"),
    }


# Build the common figure output path inside the shared figures folder.
def figure_output_path(file_stem):
    figure_dir = Path("./figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir / f"{file_stem}.png"


# Save the figure as matching PNG and PDF files at its drawn size. No tight bounding box is used, so the
# saved width stays text_width_in and the fonts are printed at their set sizes.
def save_png_and_pdf(figure, output_path):
    figure.savefig(output_path, dpi=300, transparent=True)
    figure.savefig(output_path.with_suffix(".pdf"), transparent=True)
