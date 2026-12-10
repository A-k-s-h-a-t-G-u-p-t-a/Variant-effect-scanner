"""PHASE 2.5: every predictor against every comparison, plus the gap statistic generalised.

Two things happen here.

1. THE COMPARISON TABLE. Each predictor is scored on each comparison with a bootstrap
   interval. Predictors are evaluated on the COMMON SUBSET of substitutions that all of
   them can score, so that none is flattered by covering only the easy positions (the Pfam
   alignment, for instance, does not reach 42 of TEM-1's residues).

2. THE GAP STATISTIC, GENERALISED. Earlier we found that our model trails the measured assay
   by about 0.15 whichever way the labels are sliced, while absolute performance swings
   widely. That looked like a property of the gap rather than of our model. Here the same
   paired bootstrap is applied to EVERY predictor against the assay, across the evidence
   splits. If the gap is stable for all of them while absolute values move, the gap is the
   statistic to report whenever labels are noisy -- a methodological result, not a local one.

All predictors are oriented so that HIGHER means "more likely in the positive class".

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\comparison_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import auc_ci
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
N_BOOT = 2000
REFERENCE = "Measured assay"        # the gap is always measured against this
FLOOR = "Position in sequence"      # the positional floor every predictor must clear

# Predictors that assign ONE value to every substitution at a residue. For these, resampling
# substitutions treats correlated observations as independent, so the position-clustered
# interval is the one to report. Semantic change is included because whole-sequence
# embeddings of substitutions at the same residue are near-duplicates of one another.
POSITION_LEVEL = {
    "ESMC-300M entropy", "ESMC-600M entropy", "ESM-2 650M entropy", "Pfam entropy",
    "Position in sequence", "Active-site proximity", "Semantic change (L1)",
}


def load_predictors() -> tuple[pd.DataFrame, list[str]]:
    """One row per substitution, one column per predictor, all oriented higher = positive."""
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(
        columns={"DMS_score": "dms_score", "mutant": "mutation"})
    base = dms[["mutation", "seq_pos", "mut_aa", "wt_aa", "fitness_label", "dms_score",
                "model_score", "entropy"]].copy()
    base["Measured assay"] = -base.dms_score
    base["ESMC-300M log-ratio"] = -base.model_score
    base["ESMC-300M entropy"] = -base.entropy
    # Join on (sequence position, mutant amino acid), never on the mutation string: the
    # tables do not all use the same numbering convention.
    base_key = list(zip(base.seq_pos, base.mut_aa))

    def merge(path, cols):
        if not (OUT / path).exists():
            print(f"  (skipping {path}: not built yet)")
            return
        d = pd.read_csv(OUT / path)
        assert {"seq_pos", "mut_aa"} <= set(d.columns), f"{path} lacks seq_pos/mut_aa"
        dkey = list(zip(d.seq_pos, d.mut_aa))
        for src, dst, sign in cols:
            if src not in d.columns:
                continue
            base[dst] = pd.Series(base_key).map(dict(zip(dkey, sign * d[src]))).values

    merge("semantic_change.csv", [("semantic_l1", "Semantic change (L1)", 1)])
    merge("pfam_conservation.csv", [("pfam_logodds", "Pfam conservation", -1),
                                    ("pfam_entropy", "Pfam entropy", -1)])
    merge("esm2_650M.csv", [("esm2_score", "ESM-2 650M log-ratio", -1),
                            ("esm2_entropy", "ESM-2 650M entropy", -1)])
    merge("esmc_600M.csv", [("esmc600_score", "ESMC-600M log-ratio", -1),
                            ("esmc600_entropy", "ESMC-600M entropy", -1)])
    merge("structure_distance.csv", [("active_site_proximity", "Active-site proximity", 1)])
    merge("naive_baselines.csv", [("blosum62", "BLOSUM62", -1),
                                  ("charge_change", "Charge change", 1),
                                  ("hydropathy", "Hydropathy change", 1),
                                  ("volume_change", "Volume change", 1),
                                  ("relative_pos", "Position in sequence", 1)])

    # CSCS: Hie et al. combine grammaticality and semantic change by summing their ranks
    if "Semantic change (L1)" in base:
        ok = base["Semantic change (L1)"].notna()
        cscs = np.full(len(base), np.nan)
        cscs[ok.values] = (rankdata(base.loc[ok, "Semantic change (L1)"])
                           + rankdata(-base.loc[ok, "ESMC-300M log-ratio"]))
        base["CSCS (semantic + grammar)"] = cscs

    names = [c for c in base.columns if c not in
             ("mutation", "seq_pos", "mut_aa", "wt_aa", "fitness_label", "dms_score",
              "model_score", "entropy")]
    return base, names


def paired_gap(y, ref, other, seed=0):
    """AUC(reference) - AUC(other) on identical samples, with a bootstrap interval."""
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, ref) - roc_auc_score(y, other)
    pi, ni = np.flatnonzero(y), np.flatnonzero(~y)
    d = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])
        if y[i].all() or not y[i].any():
            continue
        d.append(roc_auc_score(y[i], ref[i]) - roc_auc_score(y[i], other[i]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))
    return {"gap": float(obs), "lo": float(lo), "hi": float(hi), "p": float(p)}


def main():
    print("loading predictors")
    base, names = load_predictors()
    evid = pd.read_csv(OUT / "substitution_evidence.csv", keep_default_na=False)
    ev = dict(zip(evid.mutation.map(lambda m: m), evid.evidence))
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    res_keys = set(zip(muts[muts.is_resistance].seq_pos, muts[muts.is_resistance].mut_aa))

    # mutations.csv uses Ambler numbering; dms_labels uses sequence numbering. Match on (pos, aa).
    base["is_resistance"] = [k in res_keys for k in zip(base.seq_pos, base.mut_aa)]
    amb_by_key = {(r.seq_pos, r.mut_aa): r.mutation for r in muts.itertuples()}
    base["evidence"] = [ev.get(amb_by_key.get(k, ""), "") for k in zip(base.seq_pos, base.mut_aa)]

    complete = base[names].notna().all(axis=1)
    print(f"  {len(names)} predictors; {complete.sum():,} of {len(base):,} substitutions "
          f"scored by all of them (the common subset)")
    for n in names:
        miss = base[n].isna().sum()
        if miss:
            print(f"    {n}: missing {miss:,}")

    d = base[complete]
    neutral = d[(d.fitness_label == "neutral") & ~d.is_resistance]
    comparisons = [
        ("Loss of function vs neutral", d[d.fitness_label == "lof"], neutral),
        ("Resistance vs neutral", d[d.is_resistance], neutral),
        ("  standalone-evidenced", d[d.is_resistance & (d.evidence == "standalone")], neutral),
        ("  co-occurring only", d[d.is_resistance & (d.evidence == "co_occurring")], neutral),
    ]

    rows, gaps = [], []
    for cname, pos, neg in comparisons:
        y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        ref = np.r_[pos[REFERENCE].values, neg[REFERENCE].values]
        for n in names:
            s = np.r_[pos[n].values, neg[n].values]
            a = auc_ci(y, s)
            rows.append({"comparison": cname.strip(), "predictor": n, "n_pos": len(pos),
                         **{k: a[k] for k in ("auc", "lo", "hi")}})
            if n != REFERENCE:
                g = paired_gap(y, ref, s)
                gaps.append({"comparison": cname.strip(), "predictor": n, **g})

    table = pd.DataFrame(rows)
    gapdf = pd.DataFrame(gaps)
    table.to_csv(OUT / "comparison_table.csv", index=False)
    gapdf.to_csv(OUT / "comparison_gaps.csv", index=False)

    # ---- the printed table
    print("\n" + "=" * 100)
    print("COMPARISON TABLE -- area under the curve (common subset of "
          f"{complete.sum():,} substitutions)")
    print("=" * 100)
    piv = table.pivot(index="predictor", columns="comparison", values="auc")
    cols = [c.strip() for c, _, _ in comparisons]
    piv = piv[[c for c in cols if c in piv.columns]]
    order = ([REFERENCE] + [n for n in names if n != REFERENCE])
    print(piv.loc[[o for o in order if o in piv.index]].round(3).to_string())

    # ---- gap invariance across predictors
    print("\n" + "=" * 100)
    print("THE GAP STATISTIC, GENERALISED: assay minus predictor, across the evidence split")
    print("Does each predictor's SHORTFALL stay stable while its absolute value moves?")
    print("=" * 100)
    splits = ["Resistance vs neutral", "standalone-evidenced", "co-occurring only"]
    print(f"{'predictor':34s} " + "".join(f"{s[:22]:>24s}" for s in splits) + "   gap range")
    for n in names:
        if n == REFERENCE:
            continue
        cells, gv, av = [], [], []
        for s in splits:
            g = gapdf[(gapdf.predictor == n) & (gapdf.comparison == s)]
            a = table[(table.predictor == n) & (table.comparison == s)]
            if len(g) and len(a):
                gv.append(g.iloc[0]["gap"])
                av.append(a.iloc[0]["auc"])
                cells.append(f"{a.iloc[0]['auc']:.3f} / {g.iloc[0]['gap']:+.3f}")
            else:
                cells.append("-")
        spread = (max(gv) - min(gv)) if len(gv) > 1 else float("nan")
        aspread = (max(av) - min(av)) if len(av) > 1 else float("nan")
        print(f"{n:34s} " + "".join(f"{c:>24s}" for c in cells)
              + f"   gap spread {spread:.3f} vs AUC spread {aspread:.3f}")
    print("\n  each cell is  AUC / gap-to-assay.  A small gap spread beside a large AUC spread")
    print("  means the gap is the more stable statistic for that predictor.")

    (OUT / "comparison_summary.json").write_text(json.dumps(
        {"n_common_subset": int(complete.sum()), "predictors": names,
         "table": table.to_dict("records"), "gaps": gapdf.to_dict("records")}, indent=2))
    print(f"\nsaved {OUT / 'comparison_table.csv'}, {OUT / 'comparison_gaps.csv'}")


if __name__ == "__main__":
    main()
