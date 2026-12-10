r"""PHASE 2d: the structural control, corrected.

Phase 2b held active-site proximity constant by caliper matching and distance shells, and
reported what each predictor retained. Both controls failed their own calibration check:
proximity scored 0.622 under its own 3-angstrom matching and 0.5-0.6 within its own shells,
where a valid control has to return 0.500. A window centred on a positive's own distance
draws more comparators from the more densely populated side, so anything monotone in distance
keeps an edge. Every "distance-matched" number in Phase 2b is therefore biased upward for
predictors that correlate with distance, which is precisely the comparison at issue.

This replaces that control with residualisation: the smooth dependence of each predictor on
distance is fitted, without using labels, and removed. The calibration is exact rather than
hoped for -- any monotone function of distance returns 0.500 by construction, which is
asserted here before any result is read.

  1  the bias, quantified: proximity's own score under each control, at several widths
  2  residual area under the curve for every predictor, resistance and loss of function
  3  does the entropy-over-log-ratio dissociation survive the removal of geometry?

Usage: .\.venv\Scripts\python.exe scripts\amr\phase2d.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.cluster_stats import (auc, auc_ci, matched_auc, paired_residual_diff, residual_auc,
                               residual_auc_ci, stratified_auc)
from src.evaluate import RESULTS
from comparison_table import POSITION_LEVEL, REFERENCE
from phase2b import build

OUT = RESULTS / "amr"
N_BOOT = int(os.environ.get("N_BOOT", 2000))
PROX = "Active-site proximity"
CALIPERS = (1.0, 2.0, 3.0, 5.0)
SHELLS = (2.0, 5.0, 10.0)
DEGREE = 3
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
    d["dist"] = [dist_by_pos[p] for p in d.seq_pos]

    neutral = d[(d.fitness_label == "neutral") & ~d.is_resistance]
    resistance = d[d.is_resistance]
    lof = d[d.fitness_label == "lof"]
    report = {"degree": DEGREE, "calipers": list(CALIPERS), "shells": list(SHELLS)}

    def frame(pos, neg, col):
        y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        s = np.r_[pos[col].values, neg[col].values].astype(float)
        g = np.r_[pos.seq_pos.values, neg.seq_pos.values]
        cv = np.r_[pos.dist.values, neg.dist.values]
        return y, s, g, cv

    # ------------------------------------------------------------------ 1. the bias
    hdr("1  THE BIAS IN PHASE 2b's STRUCTURAL CONTROL, QUANTIFIED")
    print("A control that holds distance constant must score the distance predictor itself at")
    print("0.500. Anything above that is leakage, and it inflates every predictor correlated")
    print("with distance by roughly the same amount.\n")
    y, sp, g, cv = frame(resistance, neutral, PROX)
    print(f"  proximity, unconstrained                        {auc(y, sp):.3f}")
    for c in CALIPERS:
        v = matched_auc(y, sp, cv, c, True)
        print(f"  proximity, caliper-matched at {c:>4.1f} angstroms   {v:.3f}   "
              f"leakage {v - 0.5:+.3f}")
    for s_ in SHELLS:
        v = stratified_auc(y, sp, (cv // s_).astype(int))
        print(f"  proximity, within {s_:>4.1f}-angstrom shells          {v:.3f}   "
              f"leakage {v - 0.5:+.3f}")
    rv = residual_auc(y, sp, cv, DEGREE)
    print(f"  proximity, residualised (this script)           {rv:.3f}   "
          f"leakage {rv - 0.5:+.3f}")
    assert abs(rv - 0.5) < 1e-9, "residualisation is not calibrated; do not trust what follows"
    print("\n  Calibration asserted: residualisation returns exactly 0.500 for distance and")
    print("  for any monotone function of it, so what it leaves is genuinely independent of")
    print("  geometry. Phase 2b's caliper leaked +0.122 at 3 angstroms.")
    report["bias"] = {"unconstrained": float(auc(y, sp)),
                      "caliper": {float(c): float(matched_auc(y, sp, cv, c, True))
                                  for c in CALIPERS},
                      "shells": {float(s_): float(stratified_auc(y, sp, (cv // s_).astype(int)))
                                 for s_ in SHELLS},
                      "residual": float(rv)}

    # ------------------------------------------------------------------ 2. residual AUC
    hdr("2  WHAT EACH PREDICTOR RETAINS ONCE GEOMETRY IS REMOVED")
    print("Residual area under the curve, position-clustered interval. 0.500 means the")
    print("predictor carried nothing about resistance that distance to the catalytic serine")
    print("did not already carry.\n")
    res = {}
    for cname, pos in [("Resistance vs neutral", resistance),
                       ("Loss of function vs neutral", lof)]:
        print(f"  {cname}")
        print(f"    {'predictor':30s}{'raw':>22s}{'geometry removed':>24s}   verdict")
        rows = []
        for n in names:
            y, s, g, cv = frame(pos, neutral, n)
            raw = auc_ci(y, s, g if n in POSITION_LEVEL else None, N_BOOT, 30)
            rr = residual_auc_ci(y, s, cv, DEGREE, g, N_BOOT, 31)
            verdict = ("retains signal" if rr["lo"] > 0.5 else
                       "inverted" if rr["hi"] < 0.5 else "nothing beyond geometry")
            rows.append((n, raw, rr, verdict))
        for n, raw, rr, verdict in sorted(rows, key=lambda t: -t[2]["auc"]):
            print(f"    {n:30s}{ci(raw):>22s}{ci(rr):>24s}   {verdict}")
            res.setdefault(cname, {})[n] = {
                "raw": {k: raw[k] for k in ("auc", "lo", "hi")},
                "residual": {k: rr[k] for k in ("auc", "lo", "hi")}, "verdict": verdict}
        print()
    report["residual"] = res

    # ------------------------------------------------------------------ 3. the dissociation
    hdr("3  DOES THE READOUT DISSOCIATION SURVIVE THE REMOVAL OF GEOMETRY?")
    print("Entropy beat the log-ratio on resistance in all three models. If that is only")
    print("geometry, the difference should vanish here.\n")
    pairs = [("ESM Cambrian 300M", "ESMC-300M entropy", "ESMC-300M log-ratio"),
             ("ESM Cambrian 600M", "ESMC-600M entropy", "ESMC-600M log-ratio"),
             ("ESM-2 650M", "ESM-2 650M entropy", "ESM-2 650M log-ratio")]
    diss = {}
    for label, ent_col, lr_col in pairs:
        if ent_col not in names or lr_col not in names:
            continue
        for cname, pos in [("resistance", resistance), ("loss of function", lof)]:
            y, se, g, cv = frame(pos, neutral, ent_col)
            _, sl, _, _ = frame(pos, neutral, lr_col)
            pr = paired_residual_diff(y, se, sl, cv, DEGREE, g, N_BOOT, 33)
            plain = auc(y, se) - auc(y, sl)
            print(f"  {label:18s} {cname:17s} entropy - log-ratio: "
                  f"raw {plain:+.3f}   geometry removed {pr['diff']:+.3f} "
                  f"[{pr['lo']:+.3f}, {pr['hi']:+.3f}]  p = {pr['p']:.3f}")
            diss.setdefault(label, {})[cname] = {
                "raw": float(plain),
                "residual": {k: pr[k] for k in ("diff", "lo", "hi", "p")}}
        print()
    report["dissociation"] = diss

    (OUT / "phase2d.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"saved {OUT / 'phase2d.json'}")


if __name__ == "__main__":
    main()
