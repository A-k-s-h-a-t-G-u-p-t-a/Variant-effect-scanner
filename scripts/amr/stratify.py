"""PHASE 1.3: is the near-zero variant score an artefact of additive cancellation?

THE WORRY. Many catalogued resistance variants carry a compensatory, stabilising change
alongside the resistance change. Additive scoring sums them, so a damaging score plus a
favourable one can cancel to near zero -- manufacturing exactly the result H2 predicts,
for entirely the wrong reason.

THE TEST. Stratify the variant-level comparison by how many mutations each variant carries.
If the near-zero pattern appears only in multi-mutation variants, it is a confound and must
be reported as one. If the single-mutation stratum behaves the same way, the result is clean.

Candidate compensatory substitutions are identified EMPIRICALLY -- substitutions measured as
fitter than wild type that recur across variants -- rather than from remembered position
numbers, which section 2 of the original spec warns against.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\stratify.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import auc_ci
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
NULL_REPEATS = 12


def variant_auc(obs, sizes, pool, col, seed=0):
    """Variants against size-matched random combinations of neutral substitutions."""
    null = np.array([pool[col].sample(k, replace=False, random_state=seed * 1000 + s).sum()
                     for s, k in enumerate(np.tile(sizes, NULL_REPEATS))])
    y = np.r_[np.ones(len(obs), bool), np.zeros(len(null), bool)]
    return auc_ci(y, np.r_[-np.asarray(obs), -null])


def main():
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    variants = pd.read_csv(OUT / "variants.csv", keep_default_na=False)
    sub = muts.set_index("mutation")[["model_score", "dms_score"]]
    pool = dms[dms.fitness_label == "neutral"]
    rv = variants[variants.is_resistance & (variants.n_mutations > 0)].copy()

    for col in ("model_score", "dms_score"):
        rv[f"add_{col}"] = [sum(sub.loc[t, col] for t in m.split(";") if t) for m in rv.mutations]

    results = {}
    print("Variant-level area under the curve, stratified by how many mutations the variant carries")
    print("(resistance variants vs size-matched random combinations of neutral substitutions)\n")
    print(f"{'stratum':16s} {'variants':>9s}  {'model score':>22s}  {'measured fitness':>22s}")
    print("-" * 75)
    strata = [("1 mutation", rv.n_mutations == 1), ("2 mutations", rv.n_mutations == 2),
              ("3 or more", rv.n_mutations >= 3), ("all", rv.n_mutations > 0)]
    for name, mask in strata:
        d = rv[mask]
        if len(d) < 5:
            print(f"{name:16s} {len(d):9d}  (too few to bootstrap)")
            continue
        row = {}
        cells = []
        for col in ("model_score", "dms_score"):
            a = variant_auc(d[f"add_{col}"].values, d.n_mutations.values, pool, col)
            row[col] = a
            cells.append(f"{a['auc']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]")
        results[name] = row
        print(f"{name:16s} {len(d):9d}  " + "  ".join(f"{c:>22s}" for c in cells))

    # ---- empirically identify candidate compensatory substitutions
    print("\nCandidate compensatory substitutions (measured fitter than the neutral median,")
    print("and recurring across variants) -- identified from data, not from memory:")
    neutral_median = pool.dms_score.median()
    counts = {}
    for m in rv.mutations:
        for t in (x for x in m.split(";") if x):
            counts[t] = counts.get(t, 0) + 1
    cand = sorted(
        ((t, n, float(sub.loc[t, "dms_score"]), float(sub.loc[t, "model_score"]))
         for t, n in counts.items()
         if n >= 3 and sub.loc[t, "dms_score"] > neutral_median),
        key=lambda r: -r[1])
    print(f"  neutral-set median measured fitness = {neutral_median:+.3f}")
    for t, n, d_, m_ in cand[:8]:
        print(f"    {t:8s} in {n:3d} variants   measured {d_:+.3f}   model {m_:+.3f}")
    if not cand:
        print("    none found")

    # ---- does removing them change the picture?
    flagged = {t for t, *_ in cand}
    rv["has_candidate"] = [any(t in flagged for t in m.split(";") if t) for m in rv.mutations]
    print(f"\n  {rv.has_candidate.sum()} of {len(rv)} resistance variants contain at least one candidate")
    clean = rv[~rv.has_candidate]
    if len(clean) >= 5:
        row = {}
        for col in ("model_score", "dms_score"):
            row[col] = variant_auc(clean[f"add_{col}"].values, clean.n_mutations.values, pool, col)
        results["excluding_candidate_compensatory"] = row
        print(f"  excluding them ({len(clean)} variants): "
              f"model {row['model_score']['auc']:.3f} "
              f"[{row['model_score']['lo']:.3f},{row['model_score']['hi']:.3f}]   "
              f"measured {row['dms_score']['auc']:.3f} "
              f"[{row['dms_score']['lo']:.3f},{row['dms_score']['hi']:.3f}]")

    # ---- verdict
    print("\n" + "=" * 75)
    single = results.get("1 mutation", {}).get("model_score")
    allv = results.get("all", {}).get("model_score")
    if single and allv:
        same = abs(single["auc"] - allv["auc"]) < 0.12 and single["lo"] <= 0.5 <= single["hi"]
        print("CONFOUND CHECK:", "CLEAN" if same else "POSSIBLE CONFOUND")
        print(f"  single-mutation variants alone: {single['auc']:.3f} "
              f"[{single['lo']:.3f}, {single['hi']:.3f}] (n={single['n_pos']})")
        print(f"  all variants:                   {allv['auc']:.3f} "
              f"[{allv['lo']:.3f}, {allv['hi']:.3f}] (n={allv['n_pos']})")
        print("  The single-mutation stratum involves no summation, so if it shows the same"
              "\n  pattern the near-zero scores cannot be an artefact of additive cancellation.")
    print("=" * 75)

    (OUT / "stratification.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {OUT / 'stratification.json'}")


if __name__ == "__main__":
    main()
