r"""PHASE 2b-2e figures.

  fig_unit_of_analysis.png       the headline: what the correction did to every predictor
  fig_resistance_vs_lof.png      the dissociation: strong on breaking, chance on resistance
  fig_evidence_tiers.png         the one surviving positive finding, and its fragility
  fig_positional_clustering.png  why a meaningless sequence index scored 0.593

House style is inherited from figures.py deliberately, so both sets read as one. Colour
choices were validated for colour-vision deficiency with the palette validator: the house red
and orange are NOT separable (normal-vision Delta E 10.8) and are never used as two
categories here. Red against blue is Delta E 31.6 and red against violet 30.8; blue and
violet are the weakest admissible pair at 16.3, so they never appear adjacent in one figure.

Usage: .\.venv\Scripts\python.exe scripts\amr\figures_phase2b.py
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
from src.cluster_stats import auc, auc_ci
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRITICAL, INK, MUTED, GRID = "#d03b3b", "#0b0b0b", "#52514e", "#dddcd8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

PER_POSITION = {"ESMC-300M entropy", "ESMC-600M entropy", "ESM-2 650M entropy",
                "Pfam entropy", "Position in sequence", "Active-site proximity",
                "Semantic change (L1)"}


def fig_unit(e):
    """The correction itself: substitution-level against position-level, per predictor."""
    rows = sorted(e["resistance_by_position"], key=lambda r: r["position"]["auc"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10.4, 0.44 * len(rows) + 2.6))

    ax.axvline(0.5, color=INK, lw=1.2, ls=(0, (4, 4)), zorder=1)
    ax.annotate("chance", xy=(0.5, len(rows) - 0.25), xytext=(4, 0),
                textcoords="offset points", fontsize=9, color=INK)

    for i, r in enumerate(rows):
        sub, pos = r["substitution"], r["position"]["auc"]
        per_pos = r["predictor"] in PER_POSITION
        ax.plot([sub, pos], [i, i], color=MUTED, lw=1.3, alpha=.55, zorder=2)
        ax.plot(sub, i, "o", color=BLUE, ms=7, mec="white", mew=1.1, zorder=4,
                alpha=1.0 if per_pos else .35)
        ax.plot([r["position"]["lo"], r["position"]["hi"]], [i, i], color=CRITICAL, lw=2.2,
                solid_capstyle="round", alpha=.8, zorder=3)
        ax.plot(pos, i, "D", color=CRITICAL, ms=6.5, mec="white", mew=1.1, zorder=5)

    ax.plot([], [], "o", color=BLUE, ms=7, label="as reported, counting substitutions")
    ax.plot([], [], "D", color=CRITICAL, ms=6.5,
            label="corrected, one row per residue (95% interval)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels([("* " if r["predictor"] in PER_POSITION else "  ") + r["predictor"]
                        for r in rows], fontsize=9.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(INK if r["predictor"] in PER_POSITION else MUTED)
    ax.set_xlim(0.22, 0.86)
    ax.set_ylim(-1.0, len(rows) - 0.3)
    ax.set_xlabel("area under the curve, resistance versus neutral")
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_title("Every apparent resistance signal was a unit-of-analysis artefact",
                 loc="left", color=INK, weight="bold", fontsize=12.5)
    ax.annotate("* predictor is constant within a residue, so only the corrected value is\n"
                "  meaningful. After correction no predictor's interval clears chance.",
                xy=(0.0, -0.085), xycoords="axes fraction", fontsize=9, color=MUTED,
                linespacing=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_unit_of_analysis.png", dpi=200)
    plt.close(fig)
    print("  fig_unit_of_analysis.png")


def fig_res_vs_lof(e):
    """The dissociation, at the corrected unit: strong on breaking, chance on resistance."""
    res = {r["predictor"]: r["position"] for r in e["resistance_by_position"]}
    lof = {r["predictor"]: r["position"] for r in e["lof_by_position"]}
    shared = [p for p in res if p in lof]

    # The six model readouts land on top of one another. Labelling each one produces
    # unreadable overlap and says nothing the group label does not, so they are ringed and
    # named once; the points that carry distinct arguments keep their own labels.
    models = {"ESMC-300M log-ratio", "ESMC-300M entropy", "ESMC-600M log-ratio",
              "ESMC-600M entropy", "ESM-2 650M log-ratio", "ESM-2 650M entropy"}
    structural = {"Active-site proximity", "Measured assay"}
    label_offset = {"Semantic change (L1)": (10, -4), "CSCS (semantic + grammar)": (10, 6),
                    "Position in sequence": (-10, -16), "BLOSUM62": (10, 4),
                    "Pfam conservation": (-12, -16), "Pfam entropy": (-12, 8),
                    "Hydropathy change": (10, -2), "Volume change": (10, -2),
                    "Charge change": (10, -2), "Measured assay": (-14, -16),
                    "Active-site proximity": (12, 0)}

    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    ax.plot([0.15, 1.05], [0.15, 1.05], color=GRID, lw=1.4, zorder=1)
    ax.annotate("equal on both axes", xy=(0.70, 0.715), fontsize=8.5, color=MUTED,
                rotation=34, rotation_mode="anchor")
    ax.axvline(0.5, color=INK, lw=1, ls=(0, (4, 4)), zorder=2)
    ax.axhline(0.5, color=INK, lw=1, ls=(0, (4, 4)), zorder=2)

    mx = [res[p]["auc"] for p in shared if p in models]
    my = [lof[p]["auc"] for p in shared if p in models]
    for p in shared:
        c = CRITICAL if p in models else VIOLET if p in structural else MUTED
        a = .22 if p in models else .40
        ax.plot([res[p]["lo"], res[p]["hi"]], [lof[p]["auc"]] * 2, color=c, lw=1.3, alpha=a)
        ax.plot([res[p]["auc"]] * 2, [lof[p]["lo"], lof[p]["hi"]], color=c, lw=1.3, alpha=a)
        ax.plot(res[p]["auc"], lof[p]["auc"], "o", color=c, ms=8.5, mec="white", mew=1.2,
                zorder=6)
        if p not in models:
            dx, dy = label_offset.get(p, (10, -3))
            ax.annotate(p, xy=(res[p]["auc"], lof[p]["auc"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.5, color=c,
                        ha="right" if dx < 0 else "left")
    ax.annotate(f"six language-model readouts\n(three models, two readouts each)",
                xy=(max(mx), max(my)), xytext=(26, 26), textcoords="offset points",
                fontsize=9, color=CRITICAL, linespacing=1.4,
                arrowprops={"arrowstyle": "-", "color": CRITICAL, "lw": 1.1,
                            "shrinkA": 2, "shrinkB": 6})

    ax.plot([], [], "o", color=CRITICAL, ms=8.5, label="language-model readouts")
    ax.plot([], [], "o", color=VIOLET, ms=8.5, label="crystal structure, and the assay")
    ax.plot([], [], "o", color=MUTED, ms=8.5, label="alignment and chemistry baselines")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_xlim(0.25, 0.80)
    ax.set_ylim(0.13, 1.08)
    ax.set_xlabel("resistance versus neutral  (area under the curve, by residue)")
    ax.set_ylabel("loss of function versus neutral  (by residue)")
    ax.grid(True, color=GRID, lw=.8)
    ax.set_title("The failure is specific to gain of function",
                 loc="left", color=INK, weight="bold", fontsize=12.5)
    fig.text(0.012, 0.016, "No predictor rises above chance horizontally. Almost every one "
                           "is strong vertically.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT / "fig_resistance_vs_lof.png", dpi=200)
    plt.close(fig)
    print("  fig_resistance_vs_lof.png")


def fig_tiers(d, dist_by_pos):
    """The surviving positive finding, with its sample size made visible."""
    res = d[d.is_resistance]
    neu = d[(d.fitness_label == "neutral") & ~d.is_resistance]
    rp_all = set(res.seq_pos.unique())
    npos = sorted(set(neu.seq_pos.unique()) - rp_all)

    groups = []
    for tier, label, color in [("standalone", "standalone-evidenced", CRITICAL),
                               ("co_occurring", "co-occurring only", BLUE)]:
        sub = res[res.evidence == tier]
        tp = sorted(sub.seq_pos.unique())
        y = np.r_[np.ones(len(tp), bool), np.zeros(len(npos), bool)]
        s = np.r_[[-dist_by_pos[p] for p in tp], [-dist_by_pos[p] for p in npos]]
        a = auc_ci(y, s, None, 4000, 0)
        groups.append((label, color, tp, a))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    ax = axes[0]
    data = [[dist_by_pos[p] for p in tp] for _, _, tp, _ in groups]
    data.append([dist_by_pos[p] for p in npos])
    labels = [f"{g[0]}\n({len(g[2])} residues)" for g in groups] + \
             [f"neutral reference\n({len(npos)} residues)"]
    colors = [g[1] for g in groups] + [MUTED]
    for i, (v, c) in enumerate(zip(data, colors)):
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).normal(0, .055, len(v)),
                   v, s=34, color=c, alpha=.75, edgecolor="white", lw=.6, zorder=4)
        ax.hlines(np.median(v), i - .26, i + .26, color=c, lw=2.6, zorder=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("distance from the catalytic serine (angstroms)")
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_title("Only well-evidenced sites sit near the active site", loc="left",
                 color=INK, weight="bold")

    ax = axes[1]
    for i, (label, color, tp, a) in enumerate(groups):
        ax.plot([a["lo"], a["hi"]], [i, i], color=color, lw=3, solid_capstyle="round")
        ax.plot(a["auc"], i, "o", color=color, ms=10, mec="white", mew=1.3, zorder=5)
        ax.annotate(f"{a['auc']:.3f}  [{a['lo']:.3f}, {a['hi']:.3f}]\n"
                    f"{len(tp)} residues",
                    xy=(a["auc"], i), xytext=(0, 16), textcoords="offset points",
                    fontsize=9.5, color=color, ha="center", linespacing=1.4)
    ax.axvline(0.5, color=INK, lw=1.2, ls=(0, (4, 4)))
    ax.annotate("chance", xy=(0.5, 1.42), xytext=(5, 0), textcoords="offset points",
                fontsize=9, color=INK)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups], fontsize=10)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0.33, 1.0)
    ax.set_xlabel("proximity as a predictor of resistance (by residue)")
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_title("and the effect rests on ten residues", loc="left", color=INK,
                 weight="bold")

    fig.suptitle("The one finding that survives every correction",
                 x=0.005, ha="left", color=INK, weight="bold", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_evidence_tiers.png", dpi=200)
    plt.close(fig)
    print("  fig_evidence_tiers.png")


def fig_clustering(b, d):
    """The positional baseline: a location shift, not clustering."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    res = d[d.is_resistance].seq_pos.values
    neu = d[(d.fitness_label == "neutral") & ~d.is_resistance].seq_pos.values
    ax = axes[0]
    for v, color, label in [(neu, BLUE, f"neutral (n = {len(neu):,})"),
                            (res, CRITICAL, f"resistance (n = {len(res)})")]:
        x = np.sort(v)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, lw=2.2, label=label)
    ax.plot(res, np.full(len(res), -0.045), "|", color=CRITICAL, ms=9, mew=1.3, clip_on=False)
    ls = b["location_shift"]
    ax.annotate(f"resistance substitutions sit "
                f"{ls['mean_resistance_pos'] - ls['mean_neutral_pos']:+.0f} residues\n"
                f"further along on average (p = {ls['p']:.2g})",
                xy=(0.04, 0.80), xycoords="axes fraction", fontsize=9, color=INK,
                linespacing=1.4)
    ax.set_xlabel("sequence position")
    ax.set_ylabel("cumulative fraction of substitutions")
    ax.set_ylim(-0.06, 1.02)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("A location shift along the sequence", loc="left", color=INK, weight="bold")

    ax = axes[1]
    null = np.load(OUT / "clustering_null_nn.npy")
    cl = b["clustering"]
    ax.hist(null, bins=40, color=BLUE, alpha=.30, lw=0)
    ax.axvline(cl["nn_observed"], color=CRITICAL, lw=2.4)
    ax.annotate(f"observed {cl['nn_observed']:.2f}\np = {cl['p_nn']:.2f}: not clustered",
                xy=(cl["nn_observed"], ax.get_ylim()[1] * .78), xytext=(14, 0),
                textcoords="offset points", fontsize=9, color=CRITICAL, linespacing=1.4)
    ax.set_xlabel("mean nearest-neighbour spacing of resistance residues (residues)")
    ax.set_ylabel(f"permutation replicates (of {len(null):,})")
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_title("Clustering is not the explanation", loc="left", color=INK, weight="bold")

    fig.suptitle("Why a meaningless sequence index scored 0.593 on resistance",
                 x=0.005, ha="left", color=INK, weight="bold", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_positional_clustering.png", dpi=200)
    plt.close(fig)
    print("  fig_positional_clustering.png")


def main():
    b = json.loads((OUT / "phase2b.json").read_text())
    e = json.loads((OUT / "phase2e.json").read_text())
    from phase2b import build
    d, _ = build()
    sd = pd.read_csv(OUT / "structure_distance.csv").drop_duplicates("seq_pos")
    dist_by_pos = dict(zip(sd.seq_pos, sd.ca_dist_ser70))
    d = d[np.isfinite([dist_by_pos.get(p, np.nan) for p in d.seq_pos])].reset_index(drop=True)
    print("writing figures")
    fig_unit(e)
    fig_res_vs_lof(e)
    fig_tiers(d, dist_by_pos)
    fig_clustering(b, d)


if __name__ == "__main__":
    main()
