r"""PHASE 4: the SHV replication — the same paired table that is TEM's central exhibit.

Every predictor is scored twice on the same data:

  by substitution   positives are catalogued resistance substitutions; negatives are every
                    other possible single substitution at a residue carrying none
  by residue        positives are residues carrying at least one catalogued resistance
                    substitution; negatives are every other mapped residue

For a predictor that is constant within a residue the first number is a curation-weighted
version of the second, and the difference between them is the artefact under test. For a
genuinely per-substitution predictor the two numbers answer different questions and the
difference is not an error; both cases are marked.

Intervals are position-clustered at the substitution level, because substitutions at one
residue are not independent. At the residue level the rows are already independent and an
ordinary bootstrap is correct.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_shv_analyze.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.cluster_stats import auc, auc_ci
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
N_BOOT = int(os.environ.get("N_BOOT", 4000))

# column -> (display name, orientation) with +1 meaning the raw value already points at
# "more likely to be a resistance change", -1 meaning it has to be flipped.
PREDICTORS = [
    ("esmc300_logratio", "ESMC-300M log-ratio", -1, False),
    ("esmc300_entropy", "ESMC-300M entropy", -1, True),
    ("esmc600_logratio", "ESMC-600M log-ratio", -1, False),
    ("esmc600_entropy", "ESMC-600M entropy", -1, True),
    ("esm2_logratio", "ESM-2 650M log-ratio", -1, False),
    ("esm2_entropy", "ESM-2 650M entropy", -1, True),
    ("pfam_logodds", "Pfam conservation", -1, False),
    ("pfam_entropy", "Pfam entropy", -1, True),
    ("blosum62", "BLOSUM62", -1, False),
    ("charge_change", "Charge change", 1, False),
    ("hydropathy", "Hydropathy change", 1, False),
    ("volume_change", "Volume change", 1, False),
    ("relative_pos", "Position in sequence", 1, True),
    ("ca_dist_ser70", "Active-site proximity", -1, True),
]


def hanley_mcneil_se(n1: int, n0: int, a: float = 0.5) -> float:
    """Standard error of an area under the curve, Hanley and McNeil."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a)
                          + (n0 - 1) * (q2 - a * a)) / (n1 * n0)))


def main():
    p = pd.read_csv(OUT / "phase4_shv_predictors.csv")
    subs = pd.read_csv(OUT / "phase4_shv_substitutions.csv")
    meta = json.loads((OUT / "phase4_shv_data.json").read_text())

    res_keys = set(zip(subs[subs.is_resistance].seq_pos, subs[subs.is_resistance].mut_aa))
    res_pos = set(subs[subs.is_resistance].seq_pos)
    p["is_resistance"] = [k in res_keys for k in zip(p.seq_pos, p.mut_aa)]
    p["at_resistance_position"] = p.seq_pos.isin(res_pos)

    cols = [c for c, *_ in PREDICTORS if c in p.columns]
    complete = p[cols].notna().all(axis=1)
    d = p[complete].copy()
    print(f"SHV: {len(p):,} possible substitutions, {complete.sum():,} scored by every "
          f"predictor ({len(p) - int(complete.sum())} dropped for missing values)")

    # ---- substitution level
    pos_s = d[d.is_resistance]
    neg_s = d[~d.at_resistance_position]
    print(f"  by substitution: {len(pos_s)} resistance against {len(neg_s):,} others "
          f"at {neg_s.seq_pos.nunique()} residues")

    # ---- residue level, aggregating per-substitution predictors without using labels
    g = d.groupby("seq_pos")
    tab = pd.DataFrame({c: g[c].mean() for c in cols})
    tab["is_resistance"] = tab.index.isin(res_pos)
    pos_p, neg_p = tab[tab.is_resistance], tab[~tab.is_resistance]
    print(f"  by residue:      {len(pos_p)} resistance against {len(neg_p)} others")

    mde = 0.5 + 2.802 * hanley_mcneil_se(len(pos_p), len(neg_p))
    print(f"  minimum detectable effect at the residue level (80% power, two-sided 0.05): "
          f"area under the curve {mde:.3f}")

    rows = []
    for col, name, sign, per_position in PREDICTORS:
        if col not in d.columns:
            continue
        ys = np.r_[np.ones(len(pos_s), bool), np.zeros(len(neg_s), bool)]
        ss = sign * np.r_[pos_s[col].values, neg_s[col].values]
        gs = np.r_[pos_s.seq_pos.values, neg_s.seq_pos.values]
        a_sub = auc_ci(ys, ss, gs, N_BOOT, 50)

        yp = np.r_[np.ones(len(pos_p), bool), np.zeros(len(neg_p), bool)]
        sp = sign * np.r_[pos_p[col].values, neg_p[col].values]
        a_pos = auc_ci(yp, sp, None, N_BOOT, 51)

        rows.append({"predictor": name, "per_position": per_position,
                     "substitution": a_sub["auc"], "substitution_lo": a_sub["lo"],
                     "substitution_hi": a_sub["hi"],
                     "position": a_pos["auc"], "position_lo": a_pos["lo"],
                     "position_hi": a_pos["hi"],
                     "shift": a_sub["auc"] - a_pos["auc"]})

    t = pd.DataFrame(rows).sort_values("position", ascending=False)
    print("\n" + "=" * 96)
    print("SHV — RESISTANCE VERSUS OTHER, BOTH UNITS")
    print("=" * 96)
    print(f"{'predictor':30s}{'by residue':>24s}{'by substitution':>24s}{'shift':>9s}")
    for r in t.itertuples():
        star = "*" if r.per_position else " "
        print(f"{star}{r.predictor:29s}"
              f"{f'{r.position:.3f} [{r.position_lo:.3f}, {r.position_hi:.3f}]':>24s}"
              f"{f'{r.substitution:.3f} [{r.substitution_lo:.3f}, {r.substitution_hi:.3f}]':>24s}"
              f"{r.shift:>+9.3f}")
    print("\n* per-residue predictor: for these the by-substitution figure is invalid.")

    above = t[t.position_lo > 0.5]
    below = t[t.position_hi < 0.5]
    print(f"\n  clearing chance at the residue level: "
          f"{list(above.predictor) if len(above) else 'none'}")
    print(f"  significantly below chance: {list(below.predictor) if len(below) else 'none'}")

    pp = t[t.per_position]
    summary = {
        "family": "SHV",
        "n_resistance_substitutions": int(len(pos_s)),
        "n_resistance_positions": int(len(pos_p)),
        "n_other_positions": int(len(neg_p)),
        "n_negative_substitutions": int(len(neg_s)),
        "substitutions_per_resistance_position": float(len(pos_s) / len(pos_p)),
        "substitutions_per_negative_position": float(len(neg_s) / len(neg_p)),
        "minimum_detectable_auc": float(mde),
        "shift_all": {"mean": float(t["shift"].mean()), "sd": float(t["shift"].std(ddof=1)),
                      "min": float(t["shift"].min()), "max": float(t["shift"].max())},
        "shift_per_position_predictors": {
            "n": int(len(pp)), "mean": float(pp["shift"].mean()),
            "sd": float(pp["shift"].std(ddof=1)), "min": float(pp["shift"].min()),
            "max": float(pp["shift"].max())},
        "position_auc_spread": float(t.position.std(ddof=1)),
        "substitution_auc_spread": float(t.substitution.std(ddof=1)),
        "variance_ratio": float(t.substitution.std(ddof=1) / t.position.std(ddof=1)),
        "corr_shift_vs_substitution_auc": float(np.corrcoef(t.substitution, t["shift"])[0, 1]),
        "clears_chance_by_residue": list(above.predictor),
        "below_chance_by_residue": list(below.predictor),
        "table": t.to_dict("records"),
        "data": meta,
    }
    from scipy.stats import pearsonr
    r, pv = pearsonr(t.substitution, t["shift"])
    summary["corr_shift_vs_substitution_auc_p"] = float(pv)
    print(f"\n  mean shift across all {len(t)} predictors: {t["shift"].mean():+.3f} "
          f"(sd {t["shift"].std(ddof=1):.3f}, range {t["shift"].min():+.3f} to {t["shift"].max():+.3f})")
    print(f"  mean shift across the {len(pp)} per-residue predictors: {pp["shift"].mean():+.3f} "
          f"(sd {pp["shift"].std(ddof=1):.3f})")
    print(f"  shift vs by-substitution value: r = {r:+.3f} (p = {pv:.2g})")
    print(f"  spread by substitution / spread by residue = "
          f"{summary['variance_ratio']:.2f}x")

    t.to_csv(OUT / "phase4_shv_table.csv", index=False)
    (OUT / "phase4_shv.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nsaved {OUT / 'phase4_shv_table.csv'} and {OUT / 'phase4_shv.json'}")


if __name__ == "__main__":
    main()
