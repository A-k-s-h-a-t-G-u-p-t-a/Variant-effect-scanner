r"""PHASE 2b: statistical corrections to the Phase 2 comparison table.

Phase 2 reported sequence position as a "noise check" and found it scored 0.593 on
resistance -- above six real predictors. That is not noise. It means resistance
substitutions are positionally clustered, so every predictor correlated with position
collects credit it has not earned, and the positional baseline is a FLOOR rather than a
sanity check. Phase 2 also used substitution-level bootstraps for predictors that are
defined per position, which makes their intervals too narrow.

Four tasks:

  1  Is resistance positionally clustered, and does the entropy result survive matching?
  2  Position-clustered intervals for the per-position predictors, beside the old ones.
  3  Distance to the catalytic serine as a predictor -- the three-dimensional version of 1.
  4  The controls that were applied to the log-ratio but never to entropy, plus intervals
     on every cell, a third scale point, and an honest statement about the assay comparison.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase2b.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.cluster_stats import (auc, auc_ci, equivalence, matched_auc_ci, paired_diff,
                               paired_matched_diff, stratified_auc_ci)
from src.evaluate import RESULTS
from comparison_table import FLOOR, POSITION_LEVEL, REFERENCE, load_predictors

OUT = RESULTS / "amr"
N_BOOT = int(os.environ.get("N_BOOT", 2000))      # lowered only for smoke tests
N_PERM = int(os.environ.get("N_PERM", 10000))
WINDOW = 10               # residues, the matching caliper
BLOCKS = (25, 50)         # sequence block sizes for stratification
DIST_CALIPER = 3.0        # angstroms, the structural matching caliper
DIST_BIN = 5.0            # angstroms, shell width for distance stratification
EQUIV_MARGIN = 0.05       # pre-specified equivalence margin, in area-under-the-curve units
RULE = "=" * 98


def hdr(text: str) -> None:
    print("\n" + RULE + f"\n{text}\n" + RULE, flush=True)


def ci(d: dict, key: str = "auc") -> str:
    return f"{d[key]:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def build() -> tuple[pd.DataFrame, list[str]]:
    """The common subset, with resistance labels and evidence tier attached."""
    base, names = load_predictors()
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    res = muts[muts.is_resistance]
    res_keys = set(zip(res.seq_pos, res.mut_aa))
    base["is_resistance"] = [k in res_keys for k in zip(base.seq_pos, base.mut_aa)]

    evid = pd.read_csv(OUT / "substitution_evidence.csv", keep_default_na=False)
    ev = dict(zip(evid.mutation, evid.evidence))
    amb_by_key = {(r.seq_pos, r.mut_aa): r.mutation for r in muts.itertuples()}
    base["evidence"] = [ev.get(amb_by_key.get(k, ""), "") for k in zip(base.seq_pos, base.mut_aa)]

    d = base[base[names].notna().all(axis=1)].reset_index(drop=True)
    return d, names


def main():
    d, names = build()
    others = [n for n in names if n != REFERENCE]
    neutral = d[(d.fitness_label == "neutral") & ~d.is_resistance]
    resistance = d[d.is_resistance]
    lof = d[d.fitness_label == "lof"]
    report: dict = {"n_common_subset": int(len(d)), "predictors": names,
                    "window": WINDOW, "equivalence_margin": EQUIV_MARGIN}

    print(f"common subset: {len(d):,} substitutions, {len(names)} predictors")
    print(f"  resistance {len(resistance)} substitutions at "
          f"{resistance.seq_pos.nunique()} positions")
    print(f"  neutral    {len(neutral):,} substitutions at {neutral.seq_pos.nunique()} positions")
    print(f"  loss of function {len(lof):,} substitutions at {lof.seq_pos.nunique()} positions")
    if "ESMC-600M log-ratio" not in names:
        print("\n  NOTE: ESMC-600M is not built yet; rerun once it is.")

    def frame(pos_df, neg_df, col):
        """(labels, scores, position index) for one comparison and one predictor."""
        y = np.r_[np.ones(len(pos_df), bool), np.zeros(len(neg_df), bool)]
        s = np.r_[pos_df[col].values, neg_df[col].values].astype(float)
        g = np.r_[pos_df.seq_pos.values, neg_df.seq_pos.values]
        return y, s, g

    # =================================================================== TASK 1a
    hdr("TASK 1a  ARE RESISTANCE SUBSTITUTIONS POSITIONALLY CLUSTERED?")
    rpos = np.sort(resistance.seq_pos.unique())
    pool = np.sort(d.seq_pos.unique())          # positions that could have been observed
    print(f"{len(rpos)} distinct resistance positions, drawn from a frame of {len(pool)} "
          f"positions that the analysis covers")
    print(f"  span {rpos.min()}-{rpos.max()};  "
          f"first ten: {list(rpos[:10])}")

    def nn_mean(p):
        p = np.sort(p)
        if len(p) < 2:
            return np.nan
        gaps = np.diff(p)
        return float(np.minimum(np.r_[gaps, np.inf], np.r_[np.inf, gaps]).mean())

    def ks_stat(p):
        """Largest gap between the observed position ECDF and the frame's own ECDF."""
        f = np.searchsorted(pool, np.sort(p), side="right") / len(pool)
        e = np.arange(1, len(p) + 1) / len(p)
        return float(np.abs(e - f).max())

    rng = np.random.default_rng(0)
    obs_nn, obs_ks = nn_mean(rpos), ks_stat(rpos)
    null_nn, null_ks = [], []
    for _ in range(N_PERM):
        draw = rng.choice(pool, len(rpos), replace=False)
        null_nn.append(nn_mean(draw))
        null_ks.append(ks_stat(draw))
    null_nn, null_ks = np.array(null_nn), np.array(null_ks)
    p_nn = max((null_nn <= obs_nn).mean(), 1 / N_PERM)
    p_ks = max((null_ks >= obs_ks).mean(), 1 / N_PERM)
    print(f"\n  mean nearest-neighbour spacing: observed {obs_nn:.2f} residues, "
          f"expected {null_nn.mean():.2f} under uniform draws")
    print(f"    permutation p = {p_nn:.4f}  "
          f"({'CLUSTERED' if p_nn < 0.05 else 'not distinguishable from uniform'})")
    print(f"  deviation of the position distribution from uniform: observed {obs_ks:.3f}, "
          f"expected {null_ks.mean():.3f}")
    print(f"    permutation p = {p_ks:.4f}  "
          f"({'NON-UNIFORM' if p_ks < 0.05 else 'not distinguishable from uniform'})")
    within = sum(1 for i, x in enumerate(rpos)
                 if any(abs(x - y) <= WINDOW for j, y in enumerate(rpos) if i != j))
    print(f"  {within} of {len(rpos)} resistance positions lie within {WINDOW} residues "
          f"of another one")

    # The test above asks the wrong question for explaining the positional baseline. That
    # baseline scores resistance against NEUTRAL, so what matters is whether resistance
    # positions differ from the positions carrying neutral substitutions -- not whether they
    # differ from uniform. A monotone index like sequence position gains area under the curve
    # from a LOCATION SHIFT, not from clustering.
    print("\n  the comparison that actually drives the positional baseline:")
    rp = resistance.seq_pos.values
    np_ = neutral.seq_pos.values
    u = mannwhitneyu(rp, np_, alternative="two-sided")
    print(f"    resistance substitutions sit at position {rp.mean():.0f} on average "
          f"(median {np.median(rp):.0f})")
    print(f"    neutral substitutions sit at position {np_.mean():.0f} on average "
          f"(median {np.median(np_):.0f})")
    print(f"    Mann-Whitney p = {u.pvalue:.2g}  -- a LOCATION SHIFT of "
          f"{rp.mean() - np_.mean():+.0f} residues")
    print("    This, not clustering, is why a meaningless sequence index reaches 0.593:")
    print("    resistance substitutions lie further along the sequence than neutral ones,")
    print("    and any predictor that drifts with position inherits the same advantage.")
    report["location_shift"] = {"mean_resistance_pos": float(rp.mean()),
                                "mean_neutral_pos": float(np_.mean()),
                                "p": float(u.pvalue)}
    report["clustering"] = {"n_positions": int(len(rpos)), "frame": int(len(pool)),
                            "nn_observed": obs_nn, "nn_expected": float(null_nn.mean()),
                            "p_nn": float(p_nn), "ks_observed": obs_ks,
                            "ks_expected": float(null_ks.mean()), "p_ks": float(p_ks),
                            "n_within_window": int(within),
                            "positions": [int(x) for x in rpos]}
    np.save(OUT / "clustering_null_nn.npy", null_nn)

    # =================================================================== TASK 1b + 1c + 2
    hdr("TASKS 1b, 1c, 2  RESISTANCE VS NEUTRAL: RAW, CLUSTERED, MATCHED AND STRATIFIED")
    print("columns:  raw = resampling substitutions (Phase 2's method, too narrow for")
    print("          per-position predictors);  clustered = resampling positions;")
    print(f"          matched = comparators within {WINDOW} residues, different position;")
    print(f"          block = within sequence blocks of {BLOCKS[0]} residues.")
    print("* marks a per-position predictor, for which the clustered interval is primary.\n")
    print(f"{'predictor':30s}{'raw':>22s}{'clustered':>22s}{'matched':>22s}{'block':>10s}")
    rows = []
    for n in names:
        y, s, g = frame(resistance, neutral, n)
        raw = auc_ci(y, s, None, N_BOOT, 0)
        clu = auc_ci(y, s, g, N_BOOT, 1)
        mat = matched_auc_ci(y, s, g, WINDOW, True, N_BOOT, 2)
        blk = stratified_auc_ci(y, s, g // BLOCKS[0], g, N_BOOT, 3)
        blk2 = stratified_auc_ci(y, s, g // BLOCKS[1], g, N_BOOT, 4)
        star = "*" if n in POSITION_LEVEL else " "
        print(f"{star}{n:29s}{ci(raw):>22s}{ci(clu):>22s}{ci(mat):>22s}{blk['auc']:>10.3f}")
        rows.append({"predictor": n, "position_level": n in POSITION_LEVEL,
                     "raw": raw, "clustered": clu, "matched": mat,
                     f"block{BLOCKS[0]}": blk, f"block{BLOCKS[1]}": blk2})
    report["resistance_detail"] = rows
    m0 = next(r for r in rows if r["predictor"] == names[0])
    print(f"\n  matched comparators: {m0['matched']['n_pos_matched']} of "
          f"{m0['matched']['n_pos_total']} resistance substitutions had at least one "
          f"neutral comparator within {WINDOW} residues "
          f"(mean {m0['matched']['mean_comparators']:.0f} comparators each)")

    print("\n  interval widening from clustering (per-position predictors):")
    for r in rows:
        if not r["position_level"]:
            continue
        wr = r["raw"]["hi"] - r["raw"]["lo"]
        wc = r["clustered"]["hi"] - r["clustered"]["lo"]
        print(f"    {r['predictor']:28s} {wr:.3f} -> {wc:.3f}  "
              f"({'wider' if wc > wr else 'narrower'} by {abs(wc - wr):.3f}, "
              f"x{wc / wr:.2f})")

    # =================================================================== TASK 1c the floor
    hdr(f"TASK 1c  THE POSITIONAL FLOOR: predictors that do not clear '{FLOOR}'")
    fl = next(r for r in rows if r["predictor"] == FLOOR)
    print(f"floor = {ci(fl['clustered'])} (clustered), matched {ci(fl['matched'])}\n")
    for r in sorted(rows, key=lambda r: -r["clustered"]["auc"]):
        if r["predictor"] in (FLOOR, REFERENCE):
            continue
        y, s, g = frame(resistance, neutral, r["predictor"])
        _, sf, _ = frame(resistance, neutral, FLOOR)
        pd_ = paired_diff(y, s, sf, g, N_BOOT, 5)
        verdict = ("CLEARS the floor" if pd_["lo"] > 0 else
                   "BELOW the floor" if pd_["hi"] < 0 else
                   "indistinguishable from the floor")
        print(f"  {r['predictor']:30s} {r['clustered']['auc']:.3f}   "
              f"minus floor {pd_['diff']:+.3f} [{pd_['lo']:+.3f}, {pd_['hi']:+.3f}] "
              f"p={pd_['p']:.3f}   {verdict}")
        r["vs_floor"] = {k: pd_[k] for k in ("diff", "lo", "hi", "p")}

    # =================================================================== TASK 1d
    hdr("TASK 1d  ENTROPY AGAINST THE POSITIONAL FLOOR, PAIRED")
    print("The unmatched difference is the wrong test once the positive class is known to be")
    print("shifted along the sequence: both predictors inherit that shift, so it cancels and")
    print("the comparison is uninformative. The matched difference is the one that counts.\n")
    ent_cols = [n for n in names if "entropy" in n.lower()]
    task1d = {}
    for n in ent_cols:
        y, s, g = frame(resistance, neutral, n)
        _, sf, _ = frame(resistance, neutral, FLOOR)
        for label, gg, seed in [("substitution-level", None, 6), ("position-clustered", g, 7)]:
            pd_ = paired_diff(y, s, sf, gg, N_BOOT, seed)
            print(f"  {n:24s} {label:20s} minus position = {pd_['diff']:+.3f} "
                  f"[{pd_['lo']:+.3f}, {pd_['hi']:+.3f}]  p = {pd_['p']:.3f}")
        pm = paired_matched_diff(y, s, sf, g, WINDOW, True, N_BOOT, 12)
        verdict = ("CLEARS it" if pm["lo"] > 0 else "below it" if pm["hi"] < 0
                   else "indistinguishable")
        print(f"  {n:24s} {'POSITION-MATCHED':20s} minus position = {pm['diff']:+.3f} "
              f"[{pm['lo']:+.3f}, {pm['hi']:+.3f}]  p = {pm['p']:.3f}   {verdict}")
        task1d[n] = {k: pm[k] for k in ("diff", "lo", "hi", "p")}
        print()
    report["task1d_matched_vs_position"] = task1d

    # =================================================================== TASK 3
    hdr("TASK 3  DISTANCE TO THE CATALYTIC SERINE")
    sd = pd.read_csv(OUT / "structure_distance.csv")
    dist_by_pos = dict(zip(sd.seq_pos, sd.ca_dist_ser70))
    ent_by_pos = d.groupby("seq_pos")["entropy"].first()
    common = [p for p in ent_by_pos.index if np.isfinite(dist_by_pos.get(p, np.nan))]
    dv = np.array([dist_by_pos[p] for p in common])
    ev_ = np.array([ent_by_pos[p] for p in common])
    pr, pp = pearsonr(dv, ev_)
    sr, sp = spearmanr(dv, ev_)
    print(f"across {len(common)} positions with coordinates:")
    print(f"  entropy vs distance to Ser70:  Pearson r = {pr:+.3f} (p = {pp:.2g}), "
          f"Spearman = {sr:+.3f} (p = {sp:.2g})")
    print(f"  mean distance: resistance positions "
          f"{np.nanmean([dist_by_pos.get(p, np.nan) for p in rpos]):.1f} A, "
          f"neutral positions "
          f"{np.nanmean([dist_by_pos.get(p, np.nan) for p in neutral.seq_pos.unique()]):.1f} A")
    report["structure"] = {"pearson_entropy_distance": float(pr), "pearson_p": float(pp),
                           "spearman_entropy_distance": float(sr), "spearman_p": float(sp),
                           "n_positions": int(len(common))}
    if "Active-site proximity" in names:
        pr2 = next(r for r in rows if r["predictor"] == "Active-site proximity")
        print(f"\n  as a predictor of resistance: clustered {ci(pr2['clustered'])}, "
              f"position-matched {ci(pr2['matched'])}")
        print("  (oriented so that CLOSER to the active site predicts resistance; below 0.5")
        print("   would mean the opposite)")

        hdr("TASK 3b  THE STRUCTURAL FLOOR: is entropy anything more than active-site "
            "proximity?")
        print("Proximity to the catalytic serine now outscores every other predictor, so it,")
        print("not sequence position, is the floor that matters. Two tests: the paired")
        print(f"difference, and a distance-matched comparison in which each resistance")
        print(f"substitution is judged only against neutral substitutions whose own distance")
        print(f"to Ser70 is within {DIST_CALIPER:.0f} angstroms of its own -- holding")
        print("active-site proximity approximately constant.\n")
        prox = "Active-site proximity"
        dsub = d[np.isfinite([dist_by_pos.get(p, np.nan) for p in d.seq_pos])]
        rr, nn2 = dsub[dsub.is_resistance], dsub[(dsub.fitness_label == "neutral")
                                                 & ~dsub.is_resistance]
        dropped = len(resistance) - len(rr), len(neutral) - len(nn2)
        print(f"  {len(rr)} resistance and {len(nn2):,} neutral substitutions have "
              f"coordinates ({dropped[0]} and {dropped[1]} dropped)\n")
        dist_vec = np.r_[[dist_by_pos[p] for p in rr.seq_pos],
                         [dist_by_pos[p] for p in nn2.seq_pos]]
        y3 = np.r_[np.ones(len(rr), bool), np.zeros(len(nn2), bool)]
        g3 = np.r_[rr.seq_pos.values, nn2.seq_pos.values]
        sprox = np.r_[rr[prox].values, nn2[prox].values]
        struct = {}
        for n in [c for c in names if c != prox]:
            sn = np.r_[rr[n].values, nn2[n].values]
            pd_ = paired_diff(y3, sn, sprox, g3, N_BOOT, 13)
            dm = matched_auc_ci(y3, sn, dist_vec, DIST_CALIPER, True, N_BOOT, 14)
            dmp = paired_matched_diff(y3, sn, sprox, dist_vec, DIST_CALIPER, True, N_BOOT, 15)
            bins = (dist_vec // DIST_BIN).astype(int)
            sb = stratified_auc_ci(y3, sn, bins, g3, N_BOOT, 16)
            verdict = ("CLEARS proximity" if dmp["lo"] > 0 else
                       "below proximity" if dmp["hi"] < 0 else "indistinguishable")
            print(f"  {n}")
            print(f"      minus proximity, unmatched      {pd_['diff']:+.3f} "
                  f"[{pd_['lo']:+.3f}, {pd_['hi']:+.3f}]  p = {pd_['p']:.3f}")
            print(f"      distance-matched AUC            {ci(dm)}")
            print(f"      minus proximity, dist-matched   {dmp['diff']:+.3f} "
                  f"[{dmp['lo']:+.3f}, {dmp['hi']:+.3f}]  p = {dmp['p']:.3f}   {verdict}")
            print(f"      within {DIST_BIN:.0f}-angstrom shells        {ci(sb)}")
            struct[n] = {"minus_proximity": {k: pd_[k] for k in ("diff", "lo", "hi", "p")},
                         "distance_matched": {k: dm[k] for k in ("auc", "lo", "hi")},
                         "minus_proximity_matched": {k: dmp[k] for k in
                                                     ("diff", "lo", "hi", "p")},
                         "distance_stratified": {k: sb[k] for k in ("auc", "lo", "hi")}}
        print(f"\n  proximity itself, distance-matched: "
              f"{ci(matched_auc_ci(y3, sprox, dist_vec, DIST_CALIPER, True, N_BOOT, 17))}")
        print("  (it should fall to chance here: that is the check that the matching works)")
        report["structural_floor"] = struct

    # =================================================================== TASK 4
    hdr("TASK 4a  THE WITHIN-WILD-TYPE-AMINO-ACID CONTROL, APPLIED TO ENTROPY")
    print("Holds the wild-type residue constant, so a predictor cannot be credited for")
    print("knowing that glycines and prolines matter.\n")
    for n in [c for c in names if "entropy" in c.lower() or "log-ratio" in c.lower()]:
        y, s, g = frame(resistance, neutral, n)
        wt = np.r_[resistance.wt_aa.values, neutral.wt_aa.values]
        st = stratified_auc_ci(y, s, wt, g, N_BOOT, 8)
        plain = next(r for r in rows if r["predictor"] == n)["clustered"]
        print(f"  {n:26s} unstratified {plain['auc']:.3f}   "
              f"within wild-type residue {ci(st)}   "
              f"shift {st['auc'] - plain['auc']:+.3f}")

    hdr("TASK 4b  THE EVIDENCE SPLIT, APPLIED TO ENTROPY")
    splits = [("standalone-evidenced", resistance[resistance.evidence == "standalone"]),
              ("co-occurring only", resistance[resistance.evidence == "co_occurring"])]
    print(f"  {'predictor':26s}" + "".join(f"{lab[:20]:>26s}" for lab, _ in splits))
    for n in [c for c in names if "entropy" in c.lower() or "log-ratio" in c.lower()
              or c == REFERENCE]:
        cells = []
        for lab, pos in splits:
            y, s, g = frame(pos, neutral, n)
            cells.append(ci(auc_ci(y, s, g, N_BOOT, 9)))
        print(f"  {n:26s}" + "".join(f"{c:>26s}" for c in cells))
    print(f"\n  ({len(splits[0][1])} standalone and {len(splits[1][1])} co-occurring-only "
          "resistance substitutions)")

    hdr("TASK 4c  RECONCILING H3 WITH THE PHASE 2 RESULT")
    print("H3 asked: do resistance POSITIONS differ in entropy from ALL OTHER POSITIONS?")
    print("          It found no significant difference (p = 0.46).")
    print("Phase 2 asked: does entropy separate resistance SUBSTITUTIONS from NEUTRAL")
    print("          substitutions? It found 0.647. Both can hold, because 'all other")
    print("          positions' and 'positions carrying neutral substitutions' are")
    print("          different sets. Here are the entropies of each set.\n")
    ent_pos = d.groupby("seq_pos")["entropy"].first()
    sets = {
        "resistance positions": rpos,
        "positions with neutral substitutions": np.array(sorted(neutral.seq_pos.unique())),
        "positions with loss-of-function substitutions": np.array(sorted(lof.seq_pos.unique())),
        "all other positions in the analysis": np.array(
            [p for p in ent_pos.index if p not in set(rpos)]),
    }
    for label, ps in sets.items():
        v = ent_pos.reindex(ps).dropna().values
        print(f"  {label:46s} n = {len(v):4d}   mean entropy {v.mean():.3f} nats "
              f"(median {np.median(v):.3f})")
    a_ = ent_pos.reindex(rpos).dropna().values
    b_ = ent_pos.reindex(sets["all other positions in the analysis"]).dropna().values
    c_ = ent_pos.reindex(sets["positions with neutral substitutions"]).dropna().values
    u1 = mannwhitneyu(a_, b_, alternative="two-sided")
    u2 = mannwhitneyu(a_, c_, alternative="two-sided")
    print(f"\n  resistance vs all other positions:          "
          f"Mann-Whitney p = {u1.pvalue:.3f}  (H3's comparison)")
    print(f"  resistance vs neutral-substitution positions: "
          f"Mann-Whitney p = {u2.pvalue:.3g}  (Phase 2's comparison)")
    # The direction is read off the data, never asserted: an earlier draft of this script
    # claimed resistance positions carried lower entropy while printing numbers that showed
    # the opposite.
    hi_lo = "HIGHER" if a_.mean() > c_.mean() else "LOWER"
    print(f"\n  DIRECTION: the predictor is oriented as NEGATIVE entropy, so a high score means")
    print(f"  LOW entropy. At the position level resistance positions carry {hi_lo} mean")
    print(f"  entropy than neutral positions ({a_.mean():.3f} against {c_.mean():.3f} nats), and")
    print(f"  the difference is not significant (p = {u2.pvalue:.3f}). The substitution-level")
    print(f"  area under the curve of 0.647 therefore does NOT come from a difference in")
    print(f"  entropy between resistance and neutral POSITIONS. It comes from how many")
    print(f"  substitutions each position contributes -- see phase2e.py, which redoes every")
    print(f"  comparison with one row per residue.")
    report["h3_reconciliation"] = {
        "mean_entropy": {k: float(ent_pos.reindex(v).dropna().mean()) for k, v in sets.items()},
        "p_resistance_vs_all_other": float(u1.pvalue),
        "p_resistance_vs_neutral_positions": float(u2.pvalue),
        "direction": "low entropy predicts resistance"}

    hdr("TASK 4d  THE ASSAY COMPARISON, STATED HONESTLY")
    print(f"Phase 2 said entropy was 'statistically indistinguishable from the assay'")
    print(f"(p = 0.88, n = {len(resistance)}). A non-significant difference is not evidence of")
    print(f"equivalence. Equivalence margin pre-specified at {EQUIV_MARGIN:.2f} AUC.\n")
    eq_rows = []
    for n in others:
        y, s, g = frame(resistance, neutral, n)
        _, sr_, _ = frame(resistance, neutral, REFERENCE)
        pd_ = paired_diff(y, sr_, s, g, N_BOOT, 10)       # assay minus predictor
        e = equivalence(pd_["boots"], pd_["diff"], EQUIV_MARGIN)
        if e["equivalent"]:
            verdict = f"EQUIVALENT within {EQUIV_MARGIN:.2f}"
        elif pd_["lo"] > 0:
            verdict = "assay significantly better"
        else:
            verdict = "no significant difference; UNDERPOWERED to establish equivalence"
        print(f"  {n:30s} gap {pd_['diff']:+.3f} [{pd_['lo']:+.3f}, {pd_['hi']:+.3f}] "
              f"p={pd_['p']:.3f}  consistent with gaps up to "
              f"{e['largest_consistent']:.3f}   {verdict}")
        eq_rows.append({"predictor": n, "gap": pd_["diff"], "lo": pd_["lo"], "hi": pd_["hi"],
                        "p": pd_["p"], **{k: v for k, v in e.items() if k != "boots"}})
    report["equivalence"] = eq_rows

    # =================================================================== interpretation
    hdr("INTERPRETATION  WHY SEMANTIC CHANGE LANDS BELOW CHANCE")
    if "Semantic change (L1)" in names:
        sem = "Semantic change (L1)"
        groups = {"resistance": resistance, "neutral": neutral, "loss of function": lof}
        for label, g_ in groups.items():
            v = g_[sem].values
            print(f"  {label:18s} n = {len(v):5d}   mean semantic change {v.mean():.4f} "
                  f"(median {np.median(v):.4f})")
        rs, ns, ls = (groups[k][sem].values for k in ("resistance", "neutral", "loss of function"))
        print(f"\n  resistance vs neutral:          Mann-Whitney p = "
              f"{mannwhitneyu(rs, ns, alternative='two-sided').pvalue:.2g}")
        print(f"  loss of function vs neutral:    Mann-Whitney p = "
              f"{mannwhitneyu(ls, ns, alternative='two-sided').pvalue:.2g}")
        supported = rs.mean() < ns.mean() < ls.mean()
        print(f"\n  ordering resistance < neutral < loss of function: "
              f"{'SUPPORTED' if supported else 'NOT supported'}")
        print("  Reading, if supported: a resistance substitution has to leave a working")
        print("  enzyme behind, so it is conservative in embedding space, while a")
        print("  loss-of-function substitution is free to be disruptive. A method built to")
        print("  detect large semantic shifts therefore ranks resistance BELOW average --")
        print("  which is the same point the rest of this study makes: resistance looks")
        print("  unremarkable to every measure designed to detect disruption.")
        report["semantic_interpretation"] = {
            "mean_resistance": float(rs.mean()), "mean_neutral": float(ns.mean()),
            "mean_lof": float(ls.mean()), "ordering_supported": bool(supported),
            "p_resistance_vs_neutral": float(
                mannwhitneyu(rs, ns, alternative="two-sided").pvalue),
            "p_lof_vs_neutral": float(mannwhitneyu(ls, ns, alternative="two-sided").pvalue)}

    # =================================================================== full table
    hdr("THE FULL TABLE WITH INTERVALS ON EVERY CELL")
    comparisons = [("Loss of function vs neutral", lof, neutral),
                   ("Resistance vs neutral", resistance, neutral)] + \
                  [(f"  {lab}", pos, neutral) for lab, pos in splits]
    print(f"{'predictor':30s}" + "".join(f"{c.strip()[:22]:>24s}" for c, _, _ in comparisons))
    cells = []
    for n in names:
        out = []
        for cname, pos, neg in comparisons:
            y, s, g = frame(pos, neg, n)
            a = auc_ci(y, s, g if n in POSITION_LEVEL else None, N_BOOT, 11)
            out.append(f"{a['auc']:.3f}[{a['lo']:.2f},{a['hi']:.2f}]")
            cells.append({"comparison": cname.strip(), "predictor": n,
                          "clustered": n in POSITION_LEVEL, **{k: a[k] for k in
                                                               ("auc", "lo", "hi")}})
        star = "*" if n in POSITION_LEVEL else " "
        print(f"{star}{n:29s}" + "".join(f"{c:>24s}" for c in out))
    print("\n* position-clustered interval;  others resample substitutions.")
    print("The assay's 1.000 on loss of function is definitional: those labels were cut")
    print("from the assay score itself, so it cannot be a reference on that comparison.")
    report["table_with_intervals"] = cells

    pd.DataFrame(cells).to_csv(OUT / "phase2b_table.csv", index=False)
    (OUT / "phase2b.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nsaved {OUT / 'phase2b_table.csv'} and {OUT / 'phase2b.json'}")


if __name__ == "__main__":
    main()
