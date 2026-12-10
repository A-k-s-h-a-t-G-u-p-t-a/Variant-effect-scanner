r"""PHASE 2.6: three checks the comparison table raises but does not answer.

1. CIRCULARITY. The loss-of-function labels were derived from the assay scores by KDE
   thresholding, so the assay's 1.000 in that column is definitional, not a result.
   Confirmed here rather than assumed.

2. DOES THE DISSOCIATION NEED A NEURAL NETWORK? Tested on the Pfam alignment, where entropy
   and log-odds can be computed from column frequencies alone. RESULT: only half of the
   crossover survives. The alignment reproduces log-odds beating entropy on loss of function,
   but shows no entropy advantage on resistance. The resistance half is specific to the
   language models, so it is not simply read off the family alignment.

3. IS GAP INVARIANCE GENERAL? Reported as the ratio gap-spread / AUC-spread per predictor,
   so a predictor whose absolute AUC barely moves cannot be credited with a stable gap.

Usage: .\.venv\Scripts\python.exe scripts\amr\table_followup.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluate import RESULTS
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from comparison_table import REFERENCE, load_predictors, paired_gap

OUT = RESULTS / "amr"


def main():
    base, names = load_predictors()
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    res_keys = set(zip(muts[muts.is_resistance].seq_pos, muts[muts.is_resistance].mut_aa))
    base["is_resistance"] = [k in res_keys for k in zip(base.seq_pos, base.mut_aa)]
    d = base[base[names].notna().all(axis=1)]
    neutral = d[(d.fitness_label == "neutral") & ~d.is_resistance]

    # ---- 1. circularity of the loss-of-function column
    print("=" * 92)
    print("1. IS THE ASSAY'S 1.000 ON LOSS OF FUNCTION CIRCULAR?")
    print("=" * 92)
    lof, neu = d[d.fitness_label == "lof"], neutral
    print(f"   loss-of-function assay scores: max {lof.dms_score.max():.4f}")
    print(f"   neutral assay scores:          min {neu.dms_score.min():.4f}")
    sep = lof.dms_score.max() < neu.dms_score.min()
    print(f"   the two classes are {'PERFECTLY SEPARATED' if sep else 'overlapping'} by the assay score")
    print("   -> the labels were cut from this very score by a density threshold, so 1.000 is")
    print("      definitional. The assay cannot serve as a reference on this comparison, which")
    print("      is why the gap statistic is computed only on the resistance splits.")

    # ---- 2. the dissociation without a neural network
    print("\n" + "=" * 92)
    print("2. DOES THE ENTROPY/LOG-RATIO DISSOCIATION SURVIVE WITHOUT A NEURAL NETWORK?")
    print("=" * 92)
    pairs = [("ESM Cambrian 300M", "ESMC-300M entropy", "ESMC-300M log-ratio"),
             ("Pfam alignment    ", "Pfam entropy", "Pfam conservation")]
    for label, ent_col, lr_col in pairs:
        for cname, pos in [("resistance", d[d.is_resistance]), ("loss of function", lof)]:
            y = np.r_[np.ones(len(pos), bool), np.zeros(len(neu), bool)]
            e = np.r_[pos[ent_col].values, neu[ent_col].values]
            l = np.r_[pos[lr_col].values, neu[lr_col].values]
            g = paired_gap(y, e, l)          # entropy minus log-ratio, same samples
            star = "significant" if g["p"] < 0.05 else "not significant"
            print(f"   {label}  {cname:17s} entropy - log-ratio = {g['gap']:+.3f} "
                  f"[{g['lo']:+.3f}, {g['hi']:+.3f}]  p = {g['p']:.3f}  ({star})")
        print()
    print("   The crossover needs BOTH signs: positive on resistance, negative on loss of")
    print("   function. The models show both. The alignment shows only the loss-of-function")
    print("   half; its resistance difference is indistinguishable from zero. So the resistance")
    print("   advantage of entropy is a property of the models, not of column frequencies --")
    print("   and it cannot be obtained from the family alignment for free.")

    # ---- 3. how general is gap invariance?
    print("=" * 92)
    print("3. GAP INVARIANCE AS A RATIO (gap spread / AUC spread; below 1 = gap is the")
    print("   steadier statistic). Ranked.")
    print("=" * 92)
    tab = pd.read_csv(OUT / "comparison_table.csv")
    gaps = pd.read_csv(OUT / "comparison_gaps.csv")
    splits = ["Resistance vs neutral", "standalone-evidenced", "co-occurring only"]
    rows = []
    for n in names:
        if n == REFERENCE:
            continue
        gv = [gaps[(gaps.predictor == n) & (gaps.comparison == s)].iloc[0]["gap"] for s in splits]
        av = [tab[(tab.predictor == n) & (tab.comparison == s)].iloc[0]["auc"] for s in splits]
        gs, as_ = max(gv) - min(gv), max(av) - min(av)
        rows.append({"predictor": n, "gap_spread": gs, "auc_spread": as_,
                     "ratio": gs / as_ if as_ > 0 else np.nan})
    r = pd.DataFrame(rows).sort_values("ratio")
    for x in r.itertuples():
        mark = "gap steadier" if x.ratio < 1 else "AUC steadier"
        print(f"   {x.predictor:34s} {x.gap_spread:.3f} / {x.auc_spread:.3f} = "
              f"{x.ratio:5.2f}   {mark}")
    n_ok = (r.ratio < 1).sum()
    print(f"\n   {n_ok} of {len(r)} predictors: the gap to the assay moves less than the")
    print("   absolute score does. The exceptions are the predictors whose absolute AUC hardly")
    print("   moves at all, where there is little for a gap to be steadier than.")
    r.to_csv(OUT / "gap_invariance_ratio.csv", index=False)
    print(f"\n   saved {OUT / 'gap_invariance_ratio.csv'}")


if __name__ == "__main__":
    main()
