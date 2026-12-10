r"""PHASE 2c: the three checks that decide the headline.

Phase 2b found that proximity to the catalytic serine (0.724) outscores every model readout
and the measured assay (0.667), and that entropy does not clear it under distance matching.
Before that can headline, three things have to be established.

  CHECK 1  Is 0.724 biology or curation? If the catalogue over-represents active-site
           residues, distance predicts the curator. Tested by splitting on evidence tier:
           substitutions with independent single-mutation evidence, against those seen only
           alongside other mutations.

  CHECK 2  Does geometry dominate everywhere on this protein, or only on resistance? Distance
           is run through the loss-of-function comparison, where the sequence models are
           strong. If distance wins there too the claim is about the protein; if it loses, the
           models carry real information about breaking the protein and fail specifically on
           gain of function.

  CHECK 3  Does the model add anything on top of structure? Distance is combined with each
           model readout and compared against distance alone. Rank averaging is the primary
           method because it fits NO parameters and therefore cannot overfit 53 positives;
           grouped cross-validated logistic regression is reported beside it, with folds split
           by position so that no residue appears in both training and test.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase2c.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.cluster_stats import auc, auc_ci, boot_stat, matched_auc_ci, paired_diff
from src.evaluate import RESULTS
from comparison_table import POSITION_LEVEL, REFERENCE
from phase2b import build

OUT = RESULTS / "amr"
N_BOOT = int(os.environ.get("N_BOOT", 2000))
PROX = "Active-site proximity"
POCKET_CUTOFFS = (8, 10, 12, 15)      # angstroms, conventional active-site-pocket radii
DIST_CALIPER = 3.0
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
    report = {"n": int(len(d)), "pocket_cutoffs": list(POCKET_CUTOFFS)}

    def frame(pos, neg, col):
        y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        s = np.r_[pos[col].values, neg[col].values].astype(float)
        g = np.r_[pos.seq_pos.values, neg.seq_pos.values]
        return y, s, g

    # ================================================================== CHECK 1
    hdr("CHECK 1  IS 0.724 BIOLOGY, OR IS DISTANCE PREDICTING THE CURATOR?")
    tiers = [("standalone-evidenced", resistance[resistance.evidence == "standalone"]),
             ("co-occurring only", resistance[resistance.evidence == "co_occurring"])]
    print("If the catalogue over-represents active-site residues, distance should work mainly")
    print("on the weakly-evidenced subset. Independent single-mutation evidence is the subset")
    print("that cannot be explained that way.\n")
    c1 = {}
    for label, pos in tiers:
        if len(pos) < 3:
            print(f"  {label}: only {len(pos)} substitutions, skipped")
            continue
        y, s, g = frame(pos, neutral, PROX)
        a = auc_ci(y, s, g, N_BOOT, 20)
        m = matched_auc_ci(y, s, g, 10, True, N_BOOT, 21)
        print(f"  {label:24s} n = {len(pos):3d} at {pos.seq_pos.nunique():2d} positions   "
              f"proximity {ci(a)}   position-matched {ci(m)}")
        c1[label] = {"n": int(len(pos)), "n_positions": int(pos.seq_pos.nunique()),
                     "auc": {k: a[k] for k in ("auc", "lo", "hi")},
                     "matched": {k: m[k] for k in ("auc", "lo", "hi")}}
    # the same split for the model readouts, for context
    print("\n  for context, the same split for the other leading predictors:")
    for n in [REFERENCE, "ESMC-300M entropy", "ESMC-300M log-ratio"]:
        if n not in names:
            continue
        cells = []
        for label, pos in tiers:
            if len(pos) < 3:
                continue
            y, s, g = frame(pos, neutral, n)
            cells.append(ci(auc_ci(y, s, g if n in POSITION_LEVEL else None, N_BOOT, 22)))
        print(f"    {n:24s}" + "".join(f"{c:>26s}" for c in cells))

    print("\n  distance distribution by class (positions, not substitutions):")
    pos_class = {
        "resistance": sorted(resistance.seq_pos.unique()),
        "neutral": sorted(neutral.seq_pos.unique()),
        "loss of function": sorted(lof.seq_pos.unique()),
    }
    for label, ps in pos_class.items():
        v = np.array([dist_by_pos[p] for p in ps])
        print(f"    {label:18s} n = {len(v):3d}   mean {v.mean():5.1f} A   "
              f"median {np.median(v):5.1f} A   "
              f"quartiles {np.percentile(v, 25):4.1f}-{np.percentile(v, 75):4.1f}")
    rv = np.array([dist_by_pos[p] for p in pos_class["resistance"]])
    nv = np.array([dist_by_pos[p] for p in pos_class["neutral"]])
    lv = np.array([dist_by_pos[p] for p in pos_class["loss of function"]])
    print(f"\n    resistance vs neutral:         Mann-Whitney p = "
          f"{mannwhitneyu(rv, nv, alternative='two-sided').pvalue:.2g}")
    print(f"    resistance vs loss of function: Mann-Whitney p = "
          f"{mannwhitneyu(rv, lv, alternative='two-sided').pvalue:.2g}")

    print("\n  resistance positions inside conventional active-site-pocket radii:")
    for c in POCKET_CUTOFFS:
        fr = (rv <= c).mean()
        fn = (nv <= c).mean()
        print(f"    within {c:2d} A of Ser70:  {int((rv <= c).sum()):2d}/{len(rv)} resistance "
              f"({100 * fr:4.1f}%)   vs {int((nv <= c).sum()):3d}/{len(nv)} neutral "
              f"({100 * fn:4.1f}%)   enrichment x{fr / fn if fn else float('nan'):.2f}")
    report["check1"] = {"by_tier": c1,
                        "distance_by_class": {k: {"mean": float(np.mean([dist_by_pos[p]
                                                                        for p in v])),
                                                  "median": float(np.median([dist_by_pos[p]
                                                                             for p in v])),
                                                  "n": len(v)}
                                              for k, v in pos_class.items()},
                        "pocket_enrichment": {int(c): {"resistance_frac": float((rv <= c).mean()),
                                                       "neutral_frac": float((nv <= c).mean())}
                                              for c in POCKET_CUTOFFS},
                        "p_resistance_vs_neutral": float(
                            mannwhitneyu(rv, nv, alternative="two-sided").pvalue)}

    # ================================================================== CHECK 2
    hdr("CHECK 2  DOES GEOMETRY DOMINATE EVERYWHERE, OR ONLY ON RESISTANCE?")
    print("The loss-of-function comparison is where the sequence models are strong. If")
    print("distance wins there too, the finding is about this protein; if it loses, the models")
    print("carry real information about breaking the protein and fail only on gain of")
    print("function.\n")
    c2 = {}
    for cname, pos in [("Resistance vs neutral", resistance),
                       ("Loss of function vs neutral", lof)]:
        print(f"  {cname}")
        y, sp, g = frame(pos, neutral, PROX)
        ap = auc_ci(y, sp, g, N_BOOT, 23)
        print(f"    {PROX:28s} {ci(ap)}")
        c2[cname] = {PROX: {k: ap[k] for k in ("auc", "lo", "hi")}}
        for n in [c for c in names if "entropy" in c.lower() or "log-ratio" in c.lower()
                  or c == REFERENCE]:
            y2, s2, g2 = frame(pos, neutral, n)
            a2 = auc_ci(y2, s2, g2 if n in POSITION_LEVEL else None, N_BOOT, 24)
            pdf = paired_diff(y2, s2, sp, g2, N_BOOT, 25)
            verdict = ("beats distance" if pdf["lo"] > 0 else
                       "loses to distance" if pdf["hi"] < 0 else "ties with distance")
            print(f"    {n:28s} {ci(a2)}   minus distance {pdf['diff']:+.3f} "
                  f"[{pdf['lo']:+.3f}, {pdf['hi']:+.3f}] p={pdf['p']:.3f}  {verdict}")
            c2[cname][n] = {"auc": {k: a2[k] for k in ("auc", "lo", "hi")},
                            "minus_distance": {k: pdf[k] for k in ("diff", "lo", "hi", "p")}}
        print()
    report["check2"] = c2

    # ================================================================== CHECK 3
    hdr("CHECK 3  DOES THE MODEL ADD ANYTHING ON TOP OF STRUCTURE?")
    print("Primary method: RANK AVERAGING. It fits no parameters, so with 53 positives it")
    print("cannot overfit and the in-sample number is honest. Secondary: logistic regression")
    print("with 5-fold cross-validation grouped BY POSITION, so no residue appears in both")
    print("training and test; its interval treats the out-of-fold scores as fixed and so")
    print("slightly understates uncertainty, which is stated rather than hidden.\n")
    c3 = {}
    for cname, pos in [("Resistance vs neutral", resistance),
                       ("Loss of function vs neutral", lof)]:
        print(f"  {cname}")
        y, sp, g = frame(pos, neutral, PROX)
        base = auc(y, sp)
        print(f"    distance alone: {base:.3f}")
        for n in [c for c in names if "entropy" in c.lower() or "log-ratio" in c.lower()]:
            y2, s2, g2 = frame(pos, neutral, n)

            def stat(i, s2=s2, sp=sp, y2=y2):
                comb = (rankdata(s2[i]) + rankdata(sp[i])) / 2
                return auc(y2[i], comb) - auc(y2[i], sp[i])

            r = boot_stat(stat, y2, g2, N_BOOT, 26)
            boots = r.pop("boots")
            p = float(max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / len(boots)))
            comb_auc = auc(y2, (rankdata(s2) + rankdata(sp)) / 2)
            verdict = ("ADDS over structure" if r["lo"] > 0 else
                       "worse than structure alone" if r["hi"] < 0 else
                       "adds nothing detectable")
            # grouped cross-validated logistic regression
            X = np.c_[s2, sp]
            oof = np.full(len(y2), np.nan)
            gk = GroupKFold(n_splits=5)
            for tr, te in gk.split(X, y2, groups=g2):
                if y2[tr].all() or not y2[tr].any():
                    continue
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                m.fit(X[tr], y2[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            ok = np.isfinite(oof)
            cv_auc = auc(y2[ok], oof[ok])
            print(f"    + {n:26s} rank-average {comb_auc:.3f}  "
                  f"increment {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={p:.3f}  "
                  f"{verdict}")
            print(f"      {'':26s} cross-validated logistic regression {cv_auc:.3f} "
                  f"(vs {base:.3f} for distance alone)")
            c3.setdefault(cname, {})[n] = {
                "distance_alone": float(base), "rank_average": float(comb_auc),
                "increment": {"est": r["est"], "lo": r["lo"], "hi": r["hi"], "p": p},
                "cv_logistic": float(cv_auc)}
        print()
    report["check3"] = c3

    (OUT / "phase2c.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"saved {OUT / 'phase2c.json'}")


if __name__ == "__main__":
    main()
