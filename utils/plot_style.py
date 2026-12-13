"""Single source of truth for figure styling.

Palette = validated reference palette (categorical order is CVD-safe for
adjacent marks). Cognitive levels are *ordered*, so they use an ordinal ramp of
one hue (blue) rather than categorical hues.

Note: matplotlib cannot shape Bangla conjuncts, so figures use romanised /
English glosses; Bangla text is kept in the markdown tables of each report.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Ordinal ramp (blue 250 -> 700) for C1 < C2 < C3 < C4.
LEVEL_COLORS = {"C1": "#84b9f3", "C2": "#338ced", "C3": "#1b64be", "C4": "#0e3d7e"}
SEQ_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"
GRAY = "#9c9c9c"
HIGHLIGHT = CATEGORICAL[0]
MUTED = "#c8c8c8"

SEQ_CMAP = LinearSegmentedColormap.from_list("bloom_seq", SEQ_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list("bloom_div", [DIV_NEG, DIV_MID, DIV_POS])

SUBJECT_COLORS = {  # fixed: colour follows the entity, never its rank
    "BGS": CATEGORICAL[0], "BAN": CATEGORICAL[1], "BUS": CATEGORICAL[2], "CIV": CATEGORICAL[3],
    "HOM": CATEGORICAL[4], "AGR": CATEGORICAL[5], "ISL": CATEGORICAL[6], "ALL": "#191919",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "Nirmala UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": TEXT,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


def savefig(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


apply_style()
