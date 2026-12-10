r"""PHASE 2e: the unit of analysis, corrected.

THE PROBLEM. Entropy, distance to the catalytic serine, sequence index and alignment column
entropy are all PER-POSITION: they assign one value to every substitution at a residue. Every
area under the curve reported so far counts SUBSTITUTIONS. For a predictor that is constant
within a position, that is a weighted version of the position-level statistic, and the
weights are how many substitutions each position contributes -- which is a property of the
catalogue, not of the predictor.

The weights are badly unbalanced and they are not random:

  resistance positions contribute   1.36 scored substitutions each
  neutral positions contribute      9.32
  substitutions per resistance position correlates -0.50 with distance to Ser70

So positions near the active site carry more catalogued resistance variants, and
substitution-level counting converts that curation density into apparent discrimination. The
effect is not small:

  active-site proximity   0.724 by substitution  ->  0.558 by position
  ESMC-300M entropy       0.647                  ->  0.492

A position-clustered bootstrap widens the interval but does NOT remove this bias, because the
bias is in the point estimate.

WHAT THIS SCRIPT DOES. Everything is recomputed with one row per residue. Predictors that are
genuinely per-substitution (the assay, the log-ratio, semantic change, the chemical baselines)
are aggregated to the position WITHOUT using labels, by averaging over every scored
substitution at that residue; the maximum is reported beside it since the choice is arguable.
Positions are independent here, so an ordinary bootstrap over positions is correct and no
clustering is needed.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase2e.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.cluster_stats import auc, auc_ci, boot_stat, paired_diff, residual_auc_ci
from src.evaluate import RESULTS
from comparison_table import POSITION_LEVEL, REFERENCE
from phase2b import build

OUT = RESULTS / "amr"
N_BOOT = int(os.environ.get("N_BOOT", 4000))
PROX = "Active-site proximity"
DEGREE = 3
LOF_MAJORITY = 0.5        # a position counts as loss-of-function if this fraction or more is
MIN_SCORED = 3            # ... among at least this many scored substitutions
RULE = "=" * 98


def hdr(t):
    print("\n" + RULE + f"\n{t}\n" + RULE, flush=True)


def ci(d, k="auc"):
    return f"{d[k]:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def main():
    d, names = build()
    sd = pd.read_csv(OUT / "structure_distance.csv").drop_duplicates("seq_pos")
    dist_by_pos = dict(zip(sd.seq_pos, sd.ca_dist_ser70))
    d = d[np.isfinite([dist_by_pos.get(p, np.nan) for p in d.seq_pos])].reset_index(drop=True)

    # ---- collapse to one row per residue, using no labels in the aggregation
    g = d.groupby("seq_pos")
    pos_tab = pd.DataFrame({"seq_pos": sorted(d.seq_pos.unique())}).set_index("seq_pos")
    for n in names:
        pos_tab[n] = g[n].mean()
        pos_tab[n + " (max)"] = g[n].max()
    pos_tab["dist"] = [dist_by_pos[p] for p in pos_tab.index]
    pos_tab["n_scored"] = g.size()
    pos_tab["n_resistance"] = g["is_resistance"].sum()
    pos_tab["frac_lof"] = g["fitness_label"].apply(lambda s: (s == "lof").mean())
    pos_tab["frac_neutral"] = g["fitness_label"].apply(lambda s: (s == "neutral").mean())

    is_res = pos_tab.n_resistance > 0
    res_pos = pos_tab[is_res]
    neu_pos = pos_tab[~is_res & (pos_tab.frac_neutral > 0)]
    print(f"{len(pos_tab)} residues with coordinates: {int(is_res.sum())} carry a catalogued "
          f"resistance substitution, {len(neu_pos)} carry a neutral one and no resistance")
    report = {"n_positions": int(len(pos_tab)), "n_resistance_positions": int(is_res.sum()),
              "n_neutral_positions": int(len(neu_pos)), "degree": DEGREE}

    # ---- why the weighting mattered
    hdr("1  THE WEIGHTING THAT INFLATED THE SUBSTITUTION-LEVEL NUMBERS")
    # The counts that matter are CLASS-SPECIFIC: how many rows of each class a position of
    # that class contributes to the comparison. Every position has the same 19 possible
    # substitutions, so printing that total says nothing about the weighting.
    n_res_sub = int(d.is_resistance.sum())
    neu_sub = d[(d.fitness_label == "neutral") & ~d.is_resistance]
    print(f"  the comparison draws {n_res_sub} resistance rows from "
          f"{int(is_res.sum())} positions and {len(neu_sub):,} neutral rows from "
          f"{neu_sub.seq_pos.nunique()} positions:")
    print(f"    resistance rows per resistance position: "
          f"{n_res_sub / max(int(is_res.sum()), 1):.2f}")
    print(f"    neutral rows per neutral position:       "
          f"{len(neu_sub) / max(neu_sub.seq_pos.nunique(), 1):.2f}")
    print(f"  (each position has the same {int(pos_tab.n_scored.max())} scored substitutions "
          f"available, so the imbalance is entirely in which ones are labelled)")
    rho, pv = spearmanr(res_pos.dist, res_pos.n_resistance)
    print(f"  catalogued resistance substitutions per position vs distance to Ser70: "
          f"Spearman {rho:+.3f} (p = {pv:.2g})")
    print("  Positions nearer the active site carry more catalogued variants, so counting")
    print("  substitutions rewards a distance-like predictor for the catalogue's shape.")
    report["weighting"] = {
        "resistance_rows_per_resistance_position": float(n_res_sub / max(int(is_res.sum()), 1)),
        "neutral_rows_per_neutral_position": float(
            len(neu_sub) / max(neu_sub.seq_pos.nunique(), 1)),
        "spearman_count_vs_distance": float(rho), "p": float(pv)}

    # ---- the corrected table
    hdr("2  RESISTANCE VS NEUTRAL, ONE ROW PER RESIDUE")
    print("Positions are independent here, so the bootstrap is an ordinary one over positions.")
    print("'substitution-level' repeats the old number for comparison; 'inflation' is how much")
    print("of it came from the weighting. 'geometry removed' residualises on distance to Ser70.\n")
    y = np.r_[np.ones(len(res_pos), bool), np.zeros(len(neu_pos), bool)]
    cov = np.r_[res_pos.dist.values, neu_pos.dist.values]
    sub = d[d.is_resistance], d[(d.fitness_label == "neutral") & ~d.is_resistance]
    print(f"    {'predictor':30s}{'by position':>22s}{'by substitution':>18s}"
          f"{'inflation':>11s}{'geometry removed':>22s}")
    rows = []
    for n in names:
        s = np.r_[res_pos[n].values, neu_pos[n].values].astype(float)
        a = auc_ci(y, s, None, N_BOOT, 40)
        smax = np.r_[res_pos[n + " (max)"].values, neu_pos[n + " (max)"].values].astype(float)
        amax = auc(y, smax)
        ysub = np.r_[np.ones(len(sub[0]), bool), np.zeros(len(sub[1]), bool)]
        ssub = np.r_[sub[0][n].values, sub[1][n].values].astype(float)
        asub = auc(ysub, ssub)
        rr = residual_auc_ci(y, s, cov, DEGREE, None, N_BOOT, 41)
        rows.append({"predictor": n, "position": a, "position_max": float(amax),
                     "substitution": float(asub), "inflation": float(asub - a["auc"]),
                     "residual": rr})
    for r in sorted(rows, key=lambda r: -r["position"]["auc"]):
        star = "*" if r["predictor"] in POSITION_LEVEL else " "
        print(f"  {star} {r['predictor']:29s}{ci(r['position']):>22s}"
              f"{r['substitution']:>18.3f}{r['inflation']:>+11.3f}"
              f"{ci(r['residual']):>22s}")
    print("\n  * per-position predictor: for these the substitution-level number was inflated")
    print("    by the weighting. For genuinely per-substitution predictors the position-level")
    print("    number is a different quantity, not a correction, because aggregating discards")
    print("    the within-position variation that is their whole point.")
    report["resistance_by_position"] = [
        {"predictor": r["predictor"],
         "position": {k: r["position"][k] for k in ("auc", "lo", "hi")},
         "position_max": r["position_max"], "substitution": r["substitution"],
         "inflation": r["inflation"],
         "residual": {k: r["residual"][k] for k in ("auc", "lo", "hi")}} for r in rows]

    # ---- is anything above chance at all?
    hdr("3  WHICH PREDICTORS BEAT CHANCE AT THE POSITION LEVEL?")
    for r in sorted(rows, key=lambda r: -r["position"]["auc"]):
        a = r["position"]
        verdict = ("above chance" if a["lo"] > 0.5 else
                   "below chance" if a["hi"] < 0.5 else "indistinguishable from chance")
        print(f"  {r['predictor']:30s} {ci(a)}   {verdict}")

    # ---- loss of function at the position level
    hdr("4  LOSS OF FUNCTION AT THE POSITION LEVEL")
    print(f"A residue counts as loss-of-function if at least {LOF_MAJORITY:.0%} of its scored")
    print(f"substitutions are, neutral if fewer are, among residues with at least {MIN_SCORED}")
    print("scored substitutions and no catalogued resistance variant.\n")
    elig = pos_tab[~is_res & (pos_tab.n_scored >= MIN_SCORED)]
    lp = elig[elig.frac_lof >= LOF_MAJORITY]
    nn = elig[elig.frac_lof < LOF_MAJORITY]
    print(f"  {len(lp)} loss-of-function residues vs {len(nn)} neutral residues")
    y2 = np.r_[np.ones(len(lp), bool), np.zeros(len(nn), bool)]
    cov2 = np.r_[lp.dist.values, nn.dist.values]
    lof_rows = []
    for n in names:
        s = np.r_[lp[n].values, nn[n].values].astype(float)
        a = auc_ci(y2, s, None, N_BOOT, 42)
        rr = residual_auc_ci(y2, s, cov2, DEGREE, None, N_BOOT, 43)
        lof_rows.append((n, a, rr))
    print(f"\n    {'predictor':30s}{'by position':>22s}{'geometry removed':>22s}")
    for n, a, rr in sorted(lof_rows, key=lambda t: -t[1]["auc"]):
        print(f"    {n:30s}{ci(a):>22s}{ci(rr):>22s}")
    report["lof_by_position"] = [
        {"predictor": n, "position": {k: a[k] for k in ("auc", "lo", "hi")},
         "residual": {k: rr[k] for k in ("auc", "lo", "hi")}} for n, a, rr in lof_rows]

    # ---- does the model add anything over structure, at the position level?
    hdr("5  DOES THE MODEL ADD OVER STRUCTURE, AT THE POSITION LEVEL?")
    print("Rank averaging again: no fitted parameters, so nothing to overfit.\n")
    for cname, yy, tabs in [("Resistance vs neutral", y, (res_pos, neu_pos)),
                            ("Loss of function vs neutral", y2, (lp, nn))]:
        sp = np.r_[tabs[0][PROX].values, tabs[1][PROX].values].astype(float)
        print(f"  {cname}:  distance alone {auc(yy, sp):.3f}")
        for n in [c for c in names if "entropy" in c.lower() or "log-ratio" in c.lower()
                  or c == REFERENCE]:
            s2 = np.r_[tabs[0][n].values, tabs[1][n].values].astype(float)

            def stat(i, s2=s2, sp=sp, yy=yy):
                return (auc(yy[i], (rankdata(s2[i]) + rankdata(sp[i])) / 2)
                        - auc(yy[i], sp[i]))

            r = boot_stat(stat, yy, None, N_BOOT, 44)
            b = r.pop("boots")
            p = float(max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / len(b)))
            verdict = ("ADDS" if r["lo"] > 0 else "worse" if r["hi"] < 0 else "adds nothing")
            print(f"    + {n:28s} combined "
                  f"{auc(yy, (rankdata(s2) + rankdata(sp)) / 2):.3f}   "
                  f"increment {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={p:.3f}  "
                  f"{verdict}")
        print()

    (OUT / "phase2e.json").write_text(json.dumps(report, indent=2, default=float))
    pd.DataFrame(report["resistance_by_position"]).to_csv(
        OUT / "phase2e_resistance.csv", index=False)
    print(f"saved {OUT / 'phase2e.json'}")


if __name__ == "__main__":
    main()
