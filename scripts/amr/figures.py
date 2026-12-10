"""PHASE C4 / 1b TASK 5: figures for the AMR case study.

  fig_roc_curves.png        headline: the model against the assay on the SAME substitutions
  fig_score_by_class.png    model predictions beside measured fitness, suppressors included
  fig_entropy_landscape.png mechanism: catalytic, resistance and suppressor positions
  fig_suppressors.png       written by suppressors.py
  fig_mutation_count.png    supplementary: the additive-cancellation confound

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import LANDMARKS, TEM1_DMS_ID, ambler_to_seq, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS, cached_logprobs
from src.score import entropy_from_logprobs

OUT = RESULTS / "amr"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CRITICAL, INK, MUTED, GRID = "#d03b3b", "#0b0b0b", "#52514e", "#dddcd8"
MATURE_START = 24
SUPPRESSOR_SCORE = 2.0

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def violin(ax, data, pos, color, width=0.7):
    if len(data) >= 10:
        parts = ax.violinplot(data, positions=[pos], widths=width, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_alpha(0.35)
            b.set_edgecolor(color)
            b.set_linewidth(1.5)
        ax.hlines(np.median(data), pos - width / 3, pos + width / 3, color=color, lw=2.5, zorder=4)


def fig_roc(dms, res, aucs, control):
    """The headline: same substitutions, two predictors, and the gap between them."""
    neutral = dms[dms.fitness_label == "neutral"]
    lof = dms[dms.fitness_label == "lof"]
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 4)), label="chance (AUC 0.500)")

    a = aucs["C1_lof_vs_neutral"]
    y = np.r_[np.ones(len(lof)), np.zeros(len(neutral))]
    fpr, tpr, _ = roc_curve(y, np.r_[-lof.model_score.values, -neutral.model_score.values])
    ax.plot(fpr, tpr, color=CRITICAL, lw=2.4,
            label=f"Loss of function, model\nAUC {a['auc']:.3f}, n={a['n_pos']:,}")

    y = np.r_[np.ones(len(res)), np.zeros(len(neutral))]
    for col, color, name, key in [
            ("dms_score", AQUA, "Resistance, measured assay", "H2  all resistance vs neutral"),
            ("model_score", ORANGE, "Resistance, model", None)]:
        fpr, tpr, _ = roc_curve(y, np.r_[-res[col].values, -neutral[col].values])
        v = (control[key]["measured fitness"] if key else aucs["C2_all_resistance"])
        ax.plot(fpr, tpr, color=color, lw=2.4,
                label=f"{name}\nAUC {v['auc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}], n={v['n_pos']}")

    ax.annotate("", xy=(0.46, 0.66), xytext=(0.46, 0.50),
                arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.4})
    ax.annotate("the gap:\n+0.155, p = 0.001", (0.48, 0.58), fontsize=9.5, color=INK, va="center")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("The model misses signal the assay finds\nin the same substitutions",
                 loc="left", color=INK, weight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_roc_curves.png", dpi=200)
    plt.close(fig)


def fig_score_by_class(dms, res):
    sup = res[res.model_score > SUPPRESSOR_SCORE]
    groups = [
        ("Neutral\n(measured)", dms[dms.fitness_label == "neutral"], BLUE),
        ("Loss of function\n(measured)", dms[dms.fitness_label == "lof"], CRITICAL),
        ("Resistance\nsubstitutions", res[res.model_score <= SUPPRESSOR_SCORE], ORANGE),
        ("Suppressor-like", sup, AQUA),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, col, label in [(axes[0], "model_score", "model score (log-ratio)\nnegative = predicted damaging"),
                           (axes[1], "dms_score", "measured fitness\nlow = loss of function")]:
        for i, (name, d, color) in enumerate(groups):
            v = d[col].dropna().values
            if not len(v):
                continue
            violin(ax, v, i, color)
            if len(v) < 100:
                ax.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, .07, len(v)),
                           v, s=18, color=color, edgecolor="white", linewidth=.6, zorder=5)
            ax.annotate(f"n={len(v):,}", (i, ax.get_ylim()[1]), ha="center", va="top",
                        fontsize=9, color=MUTED)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=9)
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color=GRID, lw=.8)
        ax.set_axisbelow(True)
    axes[0].axhline(0, color=MUTED, lw=1, ls=(0, (4, 4)))
    axes[0].set_title("What the model predicts", loc="left", color=INK)
    axes[1].set_title("What the laboratory measured", loc="left", color=INK)
    fig.suptitle("Resistance substitutions sit with the neutral ones; suppressors sit far above",
                 x=.02, ha="left", fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(OUT / "fig_score_by_class.png", dpi=200)
    plt.close(fig)


def fig_entropy_landscape(entropy, seq, res):
    cat = {a: ambler_to_seq(a) for a in LANDMARKS}
    sup = res[res.model_score > SUPPRESSOR_SCORE]
    plain = res[res.model_score <= SUPPRESSOR_SCORE]
    amb = np.array([seq_to_ambler(p) for p in range(MATURE_START, len(seq) + 1)])
    ent = entropy[MATURE_START - 1:]

    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.fill_between(amb, 0, ent, color=BLUE, alpha=.14, lw=0)
    ax.plot(amb, ent, color=BLUE, lw=1.1, label="model entropy at each position")
    pos = sorted(plain.seq_pos.unique())
    ax.scatter([seq_to_ambler(p) for p in pos], entropy[np.array(pos) - 1],
               s=32, color=ORANGE, edgecolor="white", linewidth=.7, zorder=5,
               label=f"resistance positions (n={len(pos)})")
    ax.scatter(list(cat), [entropy[p - 1] for p in cat.values()], s=70, marker="v",
               color=CRITICAL, edgecolor="white", linewidth=.8, zorder=6,
               label=f"catalytic / active-site positions (n={len(cat)})")
    if len(sup):
        ax.scatter([seq_to_ambler(p) for p in sup.seq_pos], entropy[sup.seq_pos.values - 1],
                   s=95, marker="*", color=AQUA, edgecolor="white", linewidth=.8, zorder=7,
                   label=f"suppressor-like positions (n={len(sup)})")
        for r in sup.to_dict("records"):
            ax.annotate(r["mutation"], (seq_to_ambler(r["seq_pos"]), entropy[r["seq_pos"] - 1]),
                        textcoords="offset points", xytext=(0, 12), ha="center",
                        fontsize=8.5, color=AQUA)
    for a, note in [(70, "catalytic\nserine"), (130, "SDN loop"), (166, "omega loop"), (234, "KSG box")]:
        ax.annotate(f"{seq[cat[a]-1]}{a}\n{note}", (a, entropy[cat[a] - 1]),
                    textcoords="offset points", xytext=(0, 14), ha="center", va="bottom",
                    fontsize=8, color=CRITICAL, linespacing=1.3)
    ax.axhline(ent.mean(), color=MUTED, lw=1, ls=(0, (5, 4)))
    ax.annotate(f"protein mean {ent.mean():.2f} nats", (amb[0] + 2, ent.mean()),
                textcoords="offset points", xytext=(0, 5), fontsize=9, color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xlabel("position (Ambler numbering)")
    ax.set_ylabel("entropy (nats)\nlow = model is certain")
    ax.set_xlim(amb[0], amb[-1])
    ax.set_ylim(0, max(ent) * 1.14)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=4)
    ax.set_title("Near-certain about the catalytic core, unremarkable everywhere resistance arises",
                 loc="left", color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_entropy_landscape.png", dpi=200)
    plt.close(fig)


def fig_mutation_count(strat):
    """Supplementary: the evidence that variant-level scoring is confounded."""
    order = ["1 mutation", "2 mutations", "3 or more"]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for col, color, name in [("dms_score", AQUA, "measured assay"),
                             ("model_score", ORANGE, "model score")]:
        vals = [strat[k][col]["auc"] for k in order]
        lo = [strat[k][col]["auc"] - strat[k][col]["lo"] for k in order]
        hi = [strat[k][col]["hi"] - strat[k][col]["auc"] for k in order]
        ax.errorbar(x, vals, yerr=[lo, hi], color=color, lw=2.2, marker="o", markersize=9,
                    capsize=5, markeredgecolor="white", markeredgewidth=1.2, label=name)
    ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.annotate("chance", (x[-1] + .12, 0.5), fontsize=9, color=MUTED, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={strat[k]['model_score']['n_pos']})" for k in order])
    ax.set_xlim(-.3, len(order) - .3)
    ax.set_ylim(0.25, 1.0)
    ax.set_xlabel("mutations carried by the variant")
    ax.set_ylabel("area under the curve")
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("Additive scoring degrades the model but not the assay:\nthe variant-level"
                 " result is a summation artefact", loc="left", color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_mutation_count.png", dpi=200)
    plt.close(fig)


def main():
    seq = tem1_sequence()
    entropy = entropy_from_logprobs(cached_logprobs(None, None, TEM1_DMS_ID, seq))
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    res = muts[muts.is_resistance]
    aucs = json.loads((OUT / "auc_results.json").read_text())
    control = json.loads((OUT / "control_dms.json").read_text())
    strat = json.loads((OUT / "stratification.json").read_text())

    fig_roc(dms, res, aucs, control)
    fig_score_by_class(dms, res)
    fig_entropy_landscape(entropy, seq, res)
    fig_mutation_count(strat)
    for f in ["fig_roc_curves.png", "fig_score_by_class.png", "fig_entropy_landscape.png",
              "fig_mutation_count.png"]:
        print("saved", OUT / f)


if __name__ == "__main__":
    main()
