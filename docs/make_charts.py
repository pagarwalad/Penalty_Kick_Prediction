"""Render result figures from the COMP4471 report's confusion matrix.

The matrix is the primary data: its per-class recalls and macro-F1 (0.249)
reproduce the values quoted in the report text. Everything here is derived
from it rather than re-stated from the prose.

Run:  py -3.13 docs/make_charts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent
CLASSES = ["Indirect FK", "Direct FK", "Yellow Card", "Red Card", "Penalty"]

# rows = true class, columns = predicted class
CM = np.array([
    [212, 450, 45, 0, 0],
    [ 50,  76, 13, 0, 0],
    [ 30, 100, 35, 5, 4],
    [  0,   4,  3, 1, 0],
    [  0,   3,  0, 0, 1],
], dtype=float)

# single-hue sequential ramp, light -> dark
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#0d366b"]

THEMES = {
    "light": dict(surface="#fcfcfb", primary="#0b0b0b", secondary="#52514e",
                  muted="#898781", grid="#e1e0d9", baseline="#c3c2b7", bar="#2a78d6"),
    "dark":  dict(surface="#1a1a19", primary="#ffffff", secondary="#c3c2b7",
                  muted="#898781", grid="#2c2c2a", baseline="#383835", bar="#3987e5"),
}
FONT = ["Segoe UI", "DejaVu Sans"]

support = CM.sum(axis=1)
recall = np.divide(np.diag(CM), support, out=np.zeros(5), where=support > 0)
row_norm = np.divide(CM, support[:, None], out=np.zeros_like(CM), where=support[:, None] > 0)


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["baseline"])
    ax.tick_params(colors=t["muted"], labelsize=9, length=0)


def render(mode):
    t = THEMES[mode]
    plt.rcParams["font.family"] = FONT
    cmap = LinearSegmentedColormap.from_list("seqblue", BLUE)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5.2), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor(t["surface"])

    # ---- confusion matrix -------------------------------------------------
    ax1.imshow(row_norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(5):
        for j in range(5):
            # contrast: flip ink once the cell is dark enough
            ink = "#ffffff" if row_norm[i, j] > 0.55 else "#0b0b0b"
            ax1.text(j, i, f"{int(CM[i, j])}", ha="center", va="center",
                     fontsize=11, color=ink,
                     fontweight="600" if i == j else "400")
    ax1.set_xticks(range(5)); ax1.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax1.set_yticks(range(5)); ax1.set_yticklabels(CLASSES)
    ax1.set_xlabel("Predicted", color=t["secondary"], fontsize=10, labelpad=8)
    ax1.set_ylabel("Actual", color=t["secondary"], fontsize=10, labelpad=8)
    ax1.set_title("Confusion matrix — 1,032 held-out fouls",
                  color=t["primary"], fontsize=13, fontweight="600", pad=12, loc="left")
    ax1.tick_params(colors=t["muted"], labelsize=9, length=0)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.text(0, -0.22, "cell shading = share of that actual class",
             color=t["muted"], fontsize=8.5, transform=ax1.transAxes)

    # ---- per-class recall vs support --------------------------------------
    y = np.arange(5)
    ax2.barh(y, recall * 100, height=0.6, color=t["bar"], zorder=3)
    for i, (r, s) in enumerate(zip(recall, support)):
        ax2.text(r * 100 + 1.6, i, f"{r*100:.0f}%  ({int(s)} clips)",
                 va="center", fontsize=9.5, color=t["secondary"])
    ax2.set_yticks(y); ax2.set_yticklabels(CLASSES)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Recall (%)", color=t["secondary"], fontsize=10, labelpad=8)
    ax2.set_title("Recall collapses on the rare classes",
                  color=t["primary"], fontsize=13, fontweight="600", pad=12, loc="left")
    ax2.grid(True, axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    style(ax2, t)

    acc = np.trace(CM) / CM.sum()
    fig.suptitle("Predicting the referee's call from pose alone",
                 color=t["primary"], fontsize=15, fontweight="600",
                 x=0.006, y=0.975, ha="left")
    fig.text(0.006, 0.905,
             f"2-layer LSTM over 25-frame pose sequences · {acc*100:.1f}% accuracy · macro-F1 0.25 "
             f"· majority-class baseline would score 68.5% accuracy but far lower macro-F1",
             color=t["muted"], fontsize=9, ha="left")

    fig.tight_layout(rect=[0, 0, 1, 0.86])
    out = OUT / f"results-{mode}.png"
    fig.savefig(out, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    print("wrote", out.name)


if __name__ == "__main__":
    print("accuracy      %.4f" % (np.trace(CM) / CM.sum()))
    print("majority base %.4f" % (support.max() / support.sum()))
    for c, r, s in zip(CLASSES, recall, support):
        print(f"  {c:<12} recall {r:5.1%}  support {int(s)}")
    for m in THEMES:
        render(m)
