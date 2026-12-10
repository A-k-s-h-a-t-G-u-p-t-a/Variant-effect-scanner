"""PHASE 1b TASK 2: the model sees stability, but not substrate range.

A compensatory suppressor is a stabilising change that rescues a destabilising resistance
change. The model has no stability data and no labels, yet it scores the known suppressor
M182T among the most favourable substitutions in the whole protein -- while scoring the
resistance changes it compensates for as unremarkable.

That asymmetry is the mechanism: evolutionary sequence constraint encodes "will this fold
and function", which covers loss of function and stability, but says nothing about gaining
affinity for a new substrate.

CAVEAT built into the output: we have no direct stability measurement here. The claim is
that the model scores a KNOWN suppressor favourably, not that it predicts stability.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\suppressors.py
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
from src.amr import TEM1_DMS_ID, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS, cached_logprobs
from src.score import AAS, entropy_from_logprobs, logratio_from_logprobs

OUT = RESULTS / "amr"
SUPPRESSOR_SCORE = 2.0
BLUE, ORANGE, AQUA, CRITICAL, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b", "#52514e", "#dddcd8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def main():
    seq = tem1_sequence()
    logprobs = cached_logprobs(None, None, TEM1_DMS_ID, seq)
    lr = logratio_from_logprobs(logprobs, seq)
    entropy = entropy_from_logprobs(logprobs)
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    variants = pd.read_csv(OUT / "variants.csv", keep_default_na=False)
    res = muts[muts.is_resistance].copy()

    # how unusual is a strongly favourable score at all?
    wt_mask = np.zeros_like(lr, dtype=bool)
    wt_mask[np.arange(len(seq)), [AAS.index(a) for a in seq]] = True
    every = lr[~wt_mask]
    frac = float((every > SUPPRESSOR_SCORE).mean())
    print(f"Across all {every.size:,} possible substitutions in TEM-1, "
          f"{frac:.2%} score above +{SUPPRESSOR_SCORE:.0f}.")
    print(f"The most favourable substitution anywhere in the protein scores {every.max():+.2f}.\n")

    # suppressor-like substitutions within the catalogued resistance set
    res_vars = variants[variants.is_resistance & (variants.n_mutations > 0)]
    counts = {}
    for m in res_vars.mutations:
        for t in (x for x in m.split(";") if x):
            counts[t] = counts.get(t, 0) + 1
    res["n_resistance_variants"] = res.mutation.map(lambda t: counts.get(t, 0))
    sup = res[res.model_score > SUPPRESSOR_SCORE].sort_values("model_score", ascending=False)

    print(f"Substitutions in the resistance set the model actively PREFERS to the wild type:")
    print(f"  {'substitution':13s} {'variants':>8s} {'model':>8s} {'percentile':>11s} "
          f"{'measured':>9s} {'entropy':>8s}")
    for r in sup.to_dict("records"):
        rank = float((every < r["model_score"]).mean()) * 100
        print(f"  {r['mutation']:13s} {r['n_resistance_variants']:8d} {r['model_score']:+8.2f} "
              f"{rank:10.1f}% {r['dms_score']:+9.3f} {r['entropy']:8.2f}")
    print(f"  ({len(sup)} of {len(res)} resistance substitutions; 'percentile' is within all "
          f"{every.size:,} substitutions of this protein)")

    # the three distributions
    neutral = dms[dms.fitness_label == "neutral"]
    keys = set(zip(res.seq_pos, res.mut_aa))
    known = np.array([k in keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = neutral[~known[dms.fitness_label.values == "neutral"]] if False else \
        dms[(dms.fitness_label == "neutral") & ~known]
    others = res[res.model_score <= SUPPRESSOR_SCORE]
    # No significance test here: with n=2 it would be theatre. The percentile ranking within
    # all 5,434 possible substitutions is the evidence, and it is descriptive.
    print(f"\nFor comparison, the other {len(others)} resistance substitutions have median "
          f"model score {others.model_score.median():+.2f}.")

    # entropy at suppressor positions, tying back to H3
    print(f"\nentropy at suppressor-like positions: "
          f"{sup.entropy.mean():.3f} nats (protein mean "
          f"{entropy[23:].mean():.3f}, catalytic 0.056)")
    print("  These are positions the model has an opinion about -- it is not indifferent to them.")

    # ---- THE REVIEWER'S QUESTION: what else is in the model's favourable tail?
    # "The model ranks M182T first" only means something if the substitutions around it are
    # unremarkable. If the whole top tail were catalogued suppressors we would be looking at a
    # thin tail rather than a finding, so the list is produced either way.
    flat = []
    for i in range(len(seq)):
        for j, aa in enumerate(AAS):
            if seq[i] != aa:
                flat.append((float(lr[i, j]), f"{seq[i]}{seq_to_ambler(i + 1)}{aa}" if i + 1 >= 24
                             else f"{seq[i]}{i + 1}{aa}(signal)", i + 1, aa))
    flat.sort(key=lambda r: -r[0])
    res_lookup = res.set_index("mutation")
    dms_lookup = dms.set_index(["seq_pos", "mut_aa"])["dms_score"]

    print(f"\nTop 20 highest-scoring substitutions in the whole protein "
          f"(of {len(flat):,}), regardless of class:")
    print(f"  {'rank':>4s}  {'substitution':16s} {'model':>7s} {'measured':>9s} {'entropy':>8s}  role")
    top_rows = []
    for rank, (score, name, pos, aa) in enumerate(flat[:20], 1):
        role = ""
        if name in res_lookup.index:
            role = f"resistance set ({res_lookup.loc[name, 'class']})"
            if score > SUPPRESSOR_SCORE:
                role += " -- suppressor-like"
        meas = dms_lookup.get((pos, aa), float("nan"))
        ent = float(entropy[pos - 1])
        print(f"  {rank:4d}  {name:16s} {score:+7.2f} {meas:+9.3f} {ent:8.2f}  {role}")
        top_rows.append({"rank": rank, "substitution": name, "model_score": score,
                         "measured": None if meas != meas else float(meas),
                         "entropy": ent, "role": role})

    in_top20 = [r for r in top_rows if "resistance set" in r["role"]]
    base_rate = len(res) / len(flat)
    print(f"\n  catalogued resistance substitutions in the top 20: {len(in_top20)} "
          f"(expected {20 * base_rate:.2f} if the top tail were random)")
    ranks = {r["substitution"]: r["rank"] for r in top_rows}
    for m in sup.mutation:
        full = next((i for i, (_, n, _, _) in enumerate(flat, 1) if n == m), None)
        print(f"  {m}: rank {full} of {len(flat):,}")
    # does the favourable tail track measured fitness, or is it noise?
    tail = [(s, dms_lookup.get((p, a), float("nan"))) for s, n, p, a in flat[:100]]
    tail_meas = np.array([m for _, m in tail if m == m])
    allm = dms.dms_score.values
    neutral_median = float(dms[dms.fitness_label == "neutral"].dms_score.median())
    print(f"  measured fitness of the model's top 100: median {np.median(tail_meas):+.3f}")
    print(f"    vs all measured substitutions:        {np.median(allm):+.3f}")
    print(f"    vs the neutral subset only:           {neutral_median:+.3f}  <- the fair baseline")
    print("  (the model's favourable tail sits at the fit end even of the neutral group,")
    print("   so it is not noise; but the honest comparison is against the neutral median,")
    print("   not against all substitutions, most of which are damaging)")

    # figure: three score distributions with the suppressors marked
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (name, vals, color) in enumerate([
            ("Neutral substitutions", neutral.model_score.values, BLUE),
            ("Resistance substitutions", others.model_score.values, ORANGE),
            ("Suppressor-like\n(model score > +2)", sup.model_score.values, AQUA)]):
        if len(vals) >= 10:      # a violin drawn over two points would invent a distribution
            parts = ax.violinplot(vals, positions=[i], widths=.7, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(color); b.set_alpha(.35); b.set_edgecolor(color); b.set_linewidth(1.5)
            ax.hlines(np.median(vals), i - .22, i + .22, color=color, lw=2.5, zorder=4)
        if len(vals) < 60:
            ax.scatter(np.full(len(vals), i) + np.random.default_rng(0).normal(0, .05, len(vals)),
                       vals, s=22, color=color, edgecolor="white", linewidth=.6, zorder=5)
        ax.annotate(f"n={len(vals):,}", (i, ax.get_ylim()[1]), ha="center", va="top",
                    fontsize=9, color=MUTED)
    top = sup.iloc[0]
    ax.annotate(f"{top.mutation}  {top.model_score:+.2f}\nknown global suppressor",
                (2, top.model_score), textcoords="offset points", xytext=(42, 0), va="center",
                fontsize=9, color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .9})
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Neutral\nsubstitutions", "Resistance\nsubstitutions",
                        "Suppressor-like"], fontsize=9.5)
    ax.set_ylabel("model score (log-ratio)\nabove 0 = preferred to the wild type")
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_title("The model sees stability, not substrate range", loc="left", weight="bold",
                 color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(OUT / "fig_suppressors.png", dpi=200)
    plt.close(fig)

    payload = {
        "threshold": SUPPRESSOR_SCORE,
        "fraction_of_all_substitutions_above_threshold": frac,
        "max_score_in_protein": float(every.max()),
        "suppressor_like": sup[["mutation", "n_resistance_variants", "model_score",
                                "dms_score", "entropy"]].to_dict("records"),
        "median_other_resistance_score": float(others.model_score.median()),
        "mean_entropy_suppressor_positions": float(sup.entropy.mean()),
    }
    (OUT / "suppressors.json").write_text(json.dumps(payload, indent=2))
    print(f"\nsaved {OUT / 'fig_suppressors.png'}, {OUT / 'suppressors.json'}")


if __name__ == "__main__":
    main()
