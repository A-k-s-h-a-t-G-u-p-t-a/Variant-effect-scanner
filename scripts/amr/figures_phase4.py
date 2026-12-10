r"""PHASE 4 figure: the artefact in two families side by side.

CTX-M has no panel because it has no areas under the curve: every phenotyped entry in the
snapshot is extended spectrum, so no resistance-versus-other contrast exists. Saying that
on the figure is better than quietly showing two panels where three were planned.

Colour choices are the validated house pair: red against blue, normal-vision Delta E 31.6.

Usage: .\.venv\Scripts\python.exe scripts\amr\figures_phase4.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.evaluate import RESULTS
from phase4_synthesis import TEM_PER_POSITION, shv_frame, tem_frame

OUT = RESULTS / "amr"
BLUE, CRITICAL, INK, MUTED, GRID = "#2a78d6", "#d03b3b", "#0b0b0b", "#52514e", "#dddcd8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def panel(ax, df, lo_col, hi_col, title, subtitle):
    df = df.sort_values("position").reset_index(drop=True)
    ax.axvline(0.5, color=INK, lw=1.2, ls=(0, (4, 4)), zorder=1)
    for i, r in df.iterrows():
        ax.plot([r.substitution, r.position], [i, i], color=MUTED, lw=1.2, alpha=.5, zorder=2)
        ax.plot([r[lo_col], r[hi_col]], [i, i], color=CRITICAL, lw=2.1,
                solid_capstyle="round", alpha=.8, zorder=3)
        ax.plot(r.substitution, i, "o", color=BLUE, ms=7, mec="white", mew=1.1, zorder=4,
                alpha=1.0 if r.per_position else .35)
        ax.plot(r.position, i, "D", color=CRITICAL, ms=6.5, mec="white", mew=1.1, zorder=5)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([("* " if r.per_position else "   ") + r.predictor
                        for _, r in df.iterrows()], fontsize=9)
    for t, (_, r) in zip(ax.get_yticklabels(), df.iterrows()):
        t.set_color(INK if r.per_position else MUTED)
    ax.set_ylim(-0.8, len(df) - 0.2)
    ax.set_xlim(0.22, 0.86)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=26)
    ax.annotate(subtitle, xy=(0, 1.012), xycoords="axes fraction", fontsize=9, color=MUTED)


def main():
    tem, tem_raw = tem_frame()
    shv, shv_raw = shv_frame()
    syn = json.loads((OUT / "phase4_synthesis.json").read_text())

    # phase2e carries no stored interval columns in the frame builder, so pull them back
    e = json.loads((OUT / "phase2e.json").read_text())
    bounds = {r["predictor"]: r["position"] for r in e["resistance_by_position"]}
    tem["position_lo"] = [bounds[p]["lo"] for p in tem.predictor]
    tem["position_hi"] = [bounds[p]["hi"] for p in tem.predictor]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 8.0),
                             gridspec_kw={"height_ratios": [1], "wspace": 0.52})
    st = syn["per_family"]["TEM"]
    panel(axes[0], tem, "position_lo", "position_hi", "TEM-1",
          f"39 resistance residues · shift r = {st['corr_shift_vs_substitution']['r']:+.2f}"
          f" · spread {st['variance_ratio']:.1f}x")
    ss = syn["per_family"]["SHV"]
    panel(axes[1], shv, "position_lo", "position_hi", "SHV-1",
          f"28 resistance residues · shift r = {ss['corr_shift_vs_substitution']['r']:+.2f}"
          f" · spread {ss['variance_ratio']:.1f}x")
    for ax in axes:
        ax.set_xlabel("area under the curve, resistance versus the rest")

    axes[0].plot([], [], "o", color=BLUE, ms=7, label="counting substitutions")
    axes[0].plot([], [], "D", color=CRITICAL, ms=6.5,
                 label="one row per residue (95% interval)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)

    fig.suptitle("The artefact replicates: counting substitutions spreads predictors away "
                 "from chance in both families",
                 x=0.006, ha="left", color=INK, weight="bold", fontsize=13.5)
    fig.text(0.006, 0.013,
             "*  predictor is constant within a residue, so only the red value is meaningful."
             "   In both families every red interval contains 0.5.\n"
             "CTX-M has no panel: every phenotyped entry in the catalogue is extended "
             "spectrum, so the family has no resistance-versus-other contrast to test.",
             fontsize=9, color=MUTED, linespacing=1.6)
    fig.tight_layout(rect=(0, 0.062, 1, 0.945))
    fig.savefig(OUT / "fig_cross_family.png", dpi=200)
    plt.close(fig)
    print(f"saved {OUT / 'fig_cross_family.png'}")


if __name__ == "__main__":
    main()
