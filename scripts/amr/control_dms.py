"""PHASE 1.1: the DMS-as-predictor control. Run this before trusting any H2 claim.

THE WORRY. Our "purest test" compares 38 resistance substitutions that the ampicillin assay
calls neutral against ~2,263 other substitutions that the same assay calls neutral. Both
groups are defined as identical on the only axis the experiment measures. If so, an area
under the curve near 0.5 would be guaranteed by construction rather than earned by any
failure of the model, and the headline claim would be empty.

THE TEST. Re-run every H2 comparison with the EXPERIMENTAL FITNESS as the predictor, in
place of the model score. Same labels, same bootstrap, same code path (src.amr.auc_ci):
only the predictor column changes. If the experiment itself cannot separate the groups,
no predictor grounded in that experiment could.

Both predictors are oriented so that HIGHER means "more likely to be in the positive class".

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\control_dms.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import auc_ci, parse_mutation
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
PREDICTORS = {
    "model score": "model_score",
    "measured fitness": "dms_score",
}


def comparison_sets(dms, muts):
    """(name, positives, negatives) for every H2 comparison, as substitution-level frames."""
    res = muts[muts.is_resistance]
    keys = set(zip(res.seq_pos, res.mut_aa))
    known = np.array([k in keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = dms[(dms.fitness_label == "neutral") & ~known]
    lof = dms[dms.fitness_label == "lof"]
    return [
        ("H1  loss of function vs neutral", lof, neutral, "both groups defined BY the assay"),
        ("H2  all resistance vs neutral", res, neutral, "positives defined clinically, negatives by the assay"),
        ("H2  resistance keeping activity", res[res.fitness_label == "neutral"], neutral,
         "BOTH groups assay-neutral -- the circularity worry"),
        ("    of which extended spectrum", res[res["class"] == "esbl"], neutral, ""),
        ("    of which inhibitor resistant", res[res["class"] == "irt"], neutral, ""),
    ]


def main():
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    variants = pd.read_csv(OUT / "variants.csv", keep_default_na=False)
    results = {}

    print("Both predictors oriented so HIGHER = more likely positive.")
    print("'measured fitness' is the ampicillin assay value, negated so high = more damaged.\n")
    print(f"{'comparison':36s} {'n+':>5s}  " + "  ".join(f"{p:>22s}" for p in PREDICTORS))
    print("-" * 92)

    for name, pos, neg, note in comparison_sets(dms, muts):
        row, cells = {}, []
        for label, col in PREDICTORS.items():
            y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
            s = np.r_[-pos[col].values, -neg[col].values]     # negate: low score = damaged
            a = auc_ci(y, s)
            row[label] = a
            cells.append(f"{a['auc']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]")
        results[name.strip()] = row
        print(f"{name:36s} {len(pos):5d}  " + "  ".join(f"{c:>22s}" for c in cells))
        if note:
            print(f"{'':36s}        {note}")

    # ---- variant level: additive over each variant's constituent substitutions
    print()
    sub_scores = muts.set_index("mutation")[["model_score", "dms_score"]]
    rv = variants[variants.is_resistance & (variants.n_mutations > 0)]
    neutral_pool = dms[dms.fitness_label == "neutral"]
    sizes = rv.n_mutations.values
    row, cells = {}, []
    for label, col in PREDICTORS.items():
        obs = np.array([sum(sub_scores.loc[t, col] for t in m.split(";") if t)
                        for m in rv.mutations])
        null = np.array([neutral_pool[col].sample(k, replace=False, random_state=int(s)).sum()
                         for s, k in enumerate(np.tile(sizes, 8))])
        y = np.r_[np.ones(len(obs), bool), np.zeros(len(null), bool)]
        a = auc_ci(y, np.r_[-obs, -null])
        row[label] = a
        cells.append(f"{a['auc']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]")
    results["variant level additive"] = row
    print(f"{'    variant level (additive)':36s} {len(rv):5d}  " + "  ".join(f"{c:>22s}" for c in cells))

    # ---- why: where each group actually sits on the fitness axis
    res = muts[muts.is_resistance]
    pure = res[res.fitness_label == "neutral"]
    keys = set(zip(res.seq_pos, res.mut_aa))
    known = np.array([k in keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = dms[(dms.fitness_label == "neutral") & ~known]
    print("\nwhere each group sits on the measured fitness axis:")
    for nm, d in [("neutral comparison set", neutral), ("all resistance", res),
                  ("resistance keeping activity", pure)]:
        q = d.dms_score.quantile([.25, .5, .75]).values
        print(f"  {nm:28s} n={len(d):5d}  median {q[1]:+.3f}  IQR [{q[0]:+.3f}, {q[2]:+.3f}]")

    # ---- verdict, read against the pre-set decision table
    print("\n" + "=" * 92)
    pure_dms = results["H2  resistance keeping activity"]["measured fitness"]
    all_dms = results["H2  all resistance vs neutral"]["measured fitness"]
    print("DECISION (from the pre-set table in the next-steps plan)")
    for nm, a in [("all resistance", all_dms), ("resistance keeping activity", pure_dms)]:
        if a["lo"] <= 0.5 <= a["hi"]:
            verdict = "~0.5  -> invisible on this axis for ANY predictor"
        elif a["auc"] > 0.6:
            verdict = ">0.6  -> the assay DOES carry signal the model misses"
        elif a["auc"] < 0.45:
            verdict = "<0.45 -> resistance substitutions are fitter under ampicillin"
        else:
            verdict = "between the pre-set bands -- judgement call"
        print(f"  {nm:28s} measured-fitness AUC {a['auc']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]  {verdict}")
    print("=" * 92)

    (OUT / "control_dms.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {OUT / 'control_dms.json'}")


if __name__ == "__main__":
    main()
