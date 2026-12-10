"""PHASE 1b TASK 1: are passenger substitutions diluting the substitution-level result?

THE DISCREPANCY. Two of our own numbers disagree:
  substitution level, n=58        0.517
  single-mutation variants, n=21  0.643
They should roughly agree, and a reviewer will notice.

THE LIKELY CAUSE. If a three-mutation resistance variant contributed all three of its
substitutions to the 58, then substitutions that merely travelled along are labelled
resistance-conferring when they are not. A stabilising suppressor is exactly such a
passenger. Passengers behave like neutral substitutions, dragging the area under the
curve toward 0.5.

THE TEST. Split the 58 by how strong the evidence is that the substitution ALONE confers
resistance, and score each group separately with both predictors.

  standalone    appears as the sole change in at least one catalogued resistance variant
  co-occurring  only ever seen alongside other substitutions

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\passenger_check.py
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
SUPPRESSOR_SCORE = 2.0        # a substitution the model actively prefers to the wild type
MIN_PRIMARY_N = 15            # below this, an area under the curve is indicative, not primary


def main():
    dms = pd.read_csv(OUT / "dms_labels.csv").rename(columns={"DMS_score": "dms_score"})
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    variants = pd.read_csv(OUT / "variants.csv", keep_default_na=False)

    res_vars = variants[variants.is_resistance & (variants.n_mutations > 0)]
    res = muts[muts.is_resistance].copy()

    # how each substitution is evidenced, counted over resistance variants only
    total, standalone = {}, {}
    for r in res_vars.to_dict("records"):
        toks = [t for t in r["mutations"].split(";") if t]
        for t in toks:
            total[t] = total.get(t, 0) + 1
            if len(toks) == 1:
                standalone[t] = standalone.get(t, 0) + 1
    res["n_resistance_variants"] = res.mutation.map(lambda t: total.get(t, 0))
    res["n_standalone_variants"] = res.mutation.map(lambda t: standalone.get(t, 0))
    res["evidence"] = np.where(res.n_standalone_variants >= 1, "standalone", "co_occurring")

    keys = set(zip(res.seq_pos, res.mut_aa))
    known = np.array([k in keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = dms[(dms.fitness_label == "neutral") & ~known]

    def score(sub):
        out = {}
        for label, col in [("model", "model_score"), ("assay", "dms_score")]:
            y = np.r_[np.ones(len(sub), bool), np.zeros(len(neutral), bool)]
            out[label] = auc_ci(y, np.r_[-sub[col].values, -neutral[col].values])
        return out

    results = {}
    print(f"{len(res)} resistance substitutions, split by strength of standalone evidence")
    print(f"comparison set: {len(neutral)} neutral substitutions\n")
    print(f"{'group':34s} {'n':>4s}  {'model':>22s}  {'assay (measured)':>22s}")
    print("-" * 88)
    groups = [("all resistance substitutions", res),
              ("standalone-evidenced", res[res.evidence == "standalone"]),
              ("co-occurring only", res[res.evidence == "co_occurring"])]
    for name, sub in groups:
        if len(sub) < 3:
            print(f"{name:34s} {len(sub):4d}  (too few)")
            continue
        s = score(sub)
        results[name] = s
        flag = "" if len(sub) >= MIN_PRIMARY_N else "  <- indicative only, n < 15"
        print(f"{name:34s} {len(sub):4d}  "
              f"{s['model']['auc']:.3f} [{s['model']['lo']:.3f},{s['model']['hi']:.3f}]   "
              f"{s['assay']['auc']:.3f} [{s['assay']['lo']:.3f},{s['assay']['hi']:.3f}]{flag}")

    # the paired model-vs-assay gap within each group (identical substitutions, so pairable)
    print("\nPaired gap within each group (assay minus model, same substitutions):")
    rng_seed = 0
    for name, sub in groups:
        if len(sub) < 3:
            continue
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.ones(len(sub), bool), np.zeros(len(neutral), bool)]
        m = np.r_[-sub.model_score.values, -neutral.model_score.values]
        d = np.r_[-sub.dms_score.values, -neutral.dms_score.values]
        obs = roc_auc_score(y, d) - roc_auc_score(y, m)
        rng = np.random.default_rng(rng_seed)
        pi, ni = np.flatnonzero(y), np.flatnonzero(~y)
        boots = []
        for _ in range(4000):
            i = np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])
            if y[i].all() or not y[i].any():
                continue
            boots.append(roc_auc_score(y[i], d[i]) - roc_auc_score(y[i], m[i]))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / len(boots))
        results.setdefault(name, {})["paired_gap"] = {
            "difference": float(obs), "lo": float(lo), "hi": float(hi), "p": float(p)}
        print(f"  {name:34s} {obs:+.3f} [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}"
              f"{'  significant' if lo > 0 or hi < 0 else '  not significant'}")

    # third cut: suppressor-like substitutions among the co-occurring group
    co = res[res.evidence == "co_occurring"]
    sup = co[co.model_score > SUPPRESSOR_SCORE].sort_values("model_score", ascending=False)
    print(f"\nSuppressor-like substitutions among the co-occurring-only group")
    print(f"(model score > +{SUPPRESSOR_SCORE:.0f}: the model actively prefers them to the wild type)")
    if len(sup):
        print(f"  {'substitution':13s} {'variants':>8s} {'model':>8s} {'measured':>9s} {'entropy':>8s}")
        for r in sup.to_dict("records"):
            print(f"  {r['mutation']:13s} {r['n_resistance_variants']:8d} "
                  f"{r['model_score']:+8.2f} {r['dms_score']:+9.3f} {r['entropy']:8.2f}")
    else:
        print("  none")

    # and what happens if those are removed from the co-occurring set
    if len(sup):
        trimmed = res[~res.mutation.isin(sup.mutation)]
        s = score(trimmed)
        results["excluding suppressor-like"] = s
        print(f"\n  excluding them from the full set ({len(trimmed)} substitutions): "
              f"model {s['model']['auc']:.3f} [{s['model']['lo']:.3f},{s['model']['hi']:.3f}]   "
              f"assay {s['assay']['auc']:.3f} [{s['assay']['lo']:.3f},{s['assay']['hi']:.3f}]")

    res[["mutation", "class", "evidence", "n_resistance_variants", "n_standalone_variants",
         "model_score", "dms_score", "fitness_label", "entropy"]].sort_values(
        ["evidence", "model_score"]).to_csv(OUT / "substitution_evidence.csv", index=False)

    # verdict against the pre-set table
    print("\n" + "=" * 88)
    a, b = results.get("standalone-evidenced"), results.get("co-occurring only")
    if a and b:
        d = a["model"]["auc"] - b["model"]["auc"]
        n_stand = a["model"]["n_pos"]
        if d > 0.08:
            verdict = ("standalone CLEARLY HIGHER -> 0.517 is diluted by passengers; "
                       "report standalone as primary, 0.517 as the conservative figure")
        elif d < -0.08:
            verdict = "standalone LOWER -> unexpected; stop and report before writing"
        else:
            verdict = "BOTH SIMILAR -> the set is clean; 0.517 stands, the 0.643 gap is small-sample noise"
        print(f"standalone {a['model']['auc']:.3f} (n={n_stand})  minus  "
              f"co-occurring {b['model']['auc']:.3f} (n={b['model']['n_pos']})  =  {d:+.3f}")
        print(verdict)
        if n_stand < MIN_PRIMARY_N:
            print(f"NOTE: standalone group is n={n_stand}, under {MIN_PRIMARY_N}. "
                  "Treat its value as indicative, not primary.")
    print("=" * 88)

    (OUT / "passenger_check.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {OUT / 'passenger_check.json'}, {OUT / 'substitution_evidence.csv'}")


if __name__ == "__main__":
    main()
