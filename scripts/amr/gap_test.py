"""PHASE 1.2: put a p-value on the gaps, rather than eyeballing whether intervals overlap.

Two different gaps, needing two different tests:

  A  PAIRED   model score vs measured fitness on the SAME comparison set. Both predictors
              score the identical substitutions, so one bootstrap resample is scored by
              both and the difference is taken within the resample. This is the test that
              matters after the DMS control: it asks whether the model misses signal that
              is demonstrably present in the same data.

  B  UNPAIRED loss-of-function detection (H1) vs resistance detection (H2). These use
              different positive sets and different sample sizes, so there is no pairing
              and this is NOT a DeLong test; each comparison is resampled independently.

p-values are two-sided, from the bootstrap distribution of the difference.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\gap_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
N_BOOT = 4000


def two_sided_p(diffs: np.ndarray) -> float:
    """Proportion of the bootstrap distribution on the far side of zero, doubled."""
    d = np.asarray(diffs)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(max(p, 1.0 / len(d)))        # cannot resolve below the resample resolution


def paired_gap(pos, neg, col_a, col_b, seed=0):
    """Difference in area under the curve between two predictors on identical samples."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    a = np.r_[-pos[col_a].values, -neg[col_a].values]
    b = np.r_[-pos[col_b].values, -neg[col_b].values]
    obs = roc_auc_score(y, b) - roc_auc_score(y, a)
    p_idx, n_idx = np.flatnonzero(y), np.flatnonzero(~y)
    diffs = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(p_idx, len(p_idx), True), rng.choice(n_idx, len(n_idx), True)])
        if y[i].all() or not y[i].any():
            continue
        diffs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(obs), "lo": float(lo), "hi": float(hi), "p": two_sided_p(diffs),
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def unpaired_gap(pos1, neg1, pos2, neg2, col, seed=0):
    """Difference between two comparisons that share no samples; each resampled separately."""
    rng = np.random.default_rng(seed)

    def one(pos, neg, idx_p=None, idx_n=None):
        y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        s = np.r_[-pos[col].values, -neg[col].values]
        if idx_p is None:
            return roc_auc_score(y, s)
        i = np.concatenate([idx_p, len(pos) + idx_n])
        return roc_auc_score(y[i], s[i])

    obs = one(pos1, neg1) - one(pos2, neg2)
    diffs = []
    for _ in range(N_BOOT):
        d1 = one(pos1, neg1, rng.integers(0, len(pos1), len(pos1)), rng.integers(0, len(neg1), len(neg1)))
        d2 = one(pos2, neg2, rng.integers(0, len(pos2), len(pos2)), rng.integers(0, len(neg2), len(neg2)))
        diffs.append(d1 - d2)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": float(obs), "lo": float(lo), "hi": float(hi), "p": two_sided_p(diffs)}


def main():
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    res = muts[muts.is_resistance]
    keys = set(zip(res.seq_pos, res.mut_aa))
    known = np.array([k in keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = dms[(dms.fitness_label == "neutral") & ~known]
    lof = dms[dms.fitness_label == "lof"]
    results = {}

    print("A. PAIRED: does the model miss signal the assay finds in the same substitutions?")
    print("   (positive difference = the measured assay separates them better than the model)\n")
    for name, pos in [("all resistance vs neutral", res),
                      ("resistance keeping activity", res[res.fitness_label == "neutral"]),
                      ("extended spectrum only", res[res["class"] == "esbl"]),
                      ("inhibitor resistant only", res[res["class"] == "irt"])]:
        g = paired_gap(pos, neutral, "model_score", "dms_score")
        results[f"paired_{name}"] = g
        star = "significant" if g["lo"] > 0 or g["hi"] < 0 else "not significant"
        print(f"  {name:30s} n+={g['n_pos']:3d}  assay - model = {g['difference']:+.3f} "
              f"[{g['lo']:+.3f}, {g['hi']:+.3f}]  p = {g['p']:.4f}  {star}")

    print("\nB. UNPAIRED: the headline contrast, H1 against H2 (different sample sets).")
    g = unpaired_gap(lof, neutral, res, neutral, "model_score")
    results["unpaired_H1_minus_H2"] = g
    print(f"  loss of function (0.878) - resistance (0.517), model score")
    print(f"    difference = {g['difference']:+.3f}  [{g['lo']:+.3f}, {g['hi']:+.3f}]  p = {g['p']:.4f}")
    print("    note: not a DeLong test -- the two comparisons share only their negative set,")
    print("    so each was resampled independently rather than paired.")

    (OUT / "gap_tests.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {OUT / 'gap_tests.json'}")


if __name__ == "__main__":
    main()
