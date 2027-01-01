"""Render seed-level endpoints from the checked Plan 27 export."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
LABELS = {"SGD": "SGD", "LS": "Smoothed SGD", "EMA": "EMA",
          "SAM": "SAM", "individual": "1-SAM", "fresh": "Fresh", "previous": "Previous",
          "shared": "Shared", "full": "Full EDL", "LS400": "Switch only",
          "exact400": "Exact window", "B1": "B1 window"}


def draw(path):
    with path.open(encoding="utf-8") as f:
        rows = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f) if r["phase"] == "test"}
    seeds = sorted({s for _, s in rows})
    assert len(rows) == 96 and len(seeds) == 8
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#f1f4f6", "#a4d6ce", "#056259"])
    plt.rcParams.update({"font.size": 10, "text.color": "#152839", "xtick.color": "#152839",
                         "ytick.color": "#152839"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=.147, right=.99, bottom=.045, top=.84, wspace=.07)
    for panel, field, title in zip(axes, ("val1000", "final_val"),
                                   ("A    After 1,000 updates", "B    At the stopping point")):
        panel.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
        panel.spines[:].set_visible(False)
        panel.set_ylim(len(LABELS)-.5, -.5)
        panel.tick_params(length=0, pad=5)
        panel.xaxis.tick_top()
        panel.axhline(8.5, color="#152839", lw=1.35)
        panel.set_xticks(range(8), [str(s)[-2:] for s in seeds], fontsize=10)
        panel.set_xlim(-.5, 7.5)
        panel.set_yticks([])
        for i, arm in enumerate(LABELS):
            for j, seed in enumerate(seeds):
                row = rows[arm, seed]
                val = 100*int(row[field])/3764 if row[field] else np.nan
                fail = not np.isfinite(val)
                retained = field == "final_val" and row["good"] == "True"
                panel.add_patch(plt.Rectangle((j-.49, i-.485), .98, .97,
                                color="#f9efe3" if fail else cmap(val/100), lw=0))
                if retained:
                    panel.add_patch(plt.Rectangle((j-.47, i-.46), .94, .92,
                                    edgecolor="#e68828", facecolor="none", lw=2.1))
                panel.text(j, i, "Fail" if fail else f"{val:.1f}", va="center", ha="center",
                           fontsize=10.5, color="white" if val >= 77 else "#152839")
    axes[0].set_yticks(range(len(LABELS)), LABELS.values(), fontsize=10)
    fig.savefig(HERE/"grouped.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    path, = (HERE.parent/"results"/"final").glob("*s27101-8.csv")
    draw(path)
