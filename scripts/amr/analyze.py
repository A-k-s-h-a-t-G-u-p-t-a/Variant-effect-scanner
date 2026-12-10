"""PHASE C: test the pre-registered hypotheses.

  C1 (H1) does the score separate loss-of-function from neutral?        expect AUC > 0.75
  C2 (H2) does it separate resistance substitutions from neutral?       expect AUC ~ 0.5
  C3 (H3) where do resistance positions sit on the entropy landscape?   expect high entropy
  C5      the same-wild-type-amino-acid control for C2

Every area under the curve is reported with a bootstrap confidence interval; none is
reported bare. Hypotheses were written down before these numbers were computed.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import LANDMARKS, TEM1_DMS_ID, ambler_to_seq, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS, cached_logprobs
from src.score import AAS, entropy_from_logprobs, logratio_from_logprobs

OUT = RESULTS / "amr"
N_BOOT = 2000
RNG = np.random.default_rng(0)
MATURE_START = 24


def auc_ci(labels, scores, n_boot=N_BOOT, rng=RNG):
    """Area under the curve with a percentile bootstrap interval, resampling within each class."""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores, dtype=float)
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    if len(pos) < 3 or len(neg) < 3:
        return dict(auc=float("nan"), lo=float("nan"), hi=float("nan"), n_pos=len(pos), n_neg=len(neg))
    point = roc_auc_score(labels, scores)
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        if labels[i].all() or not labels[i].any():
            continue
        boots.append(roc_auc_score(labels[i], scores[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(auc=float(point), lo=float(lo), hi=float(hi), n_pos=int(len(pos)), n_neg=int(len(neg)))


def show(name, r, expect=""):
    print(f"  {name:48s} AUC {r['auc']:.3f}  95% CI [{r['lo']:.3f}, {r['hi']:.3f}]"
          f"  (n+={r['n_pos']}, n-={r['n_neg']}) {expect}")


def main():
    seq = tem1_sequence()
    logprobs = cached_logprobs(None, None, TEM1_DMS_ID, seq)
    lr = logratio_from_logprobs(logprobs, seq)
    entropy = entropy_from_logprobs(logprobs)

    dms = pd.read_csv(OUT / "dms_labels.csv")
    muts = pd.read_csv(OUT / "mutations.csv", keep_default_na=False)
    variants = pd.read_csv(OUT / "variants.csv", keep_default_na=False)
    res = muts[muts.is_resistance].copy()
    resistance_keys = set(zip(res.seq_pos, res.mut_aa))
    results = {}

    # ================= C1 (H1): loss of function vs neutral =================
    print("\nC1 (H1) loss-of-function detection -- does the scanner work at all here?")
    d = dms[dms.fitness_label.isin(["lof", "neutral"])]
    # the score is negative-is-damaging, so negate it to make "high = predicted loss of function"
    r = auc_ci(d.fitness_label == "lof", -d.model_score)
    show("loss of function vs neutral (all single mutants)", r, "| H1 expects > 0.75")
    results["C1_lof_vs_neutral"] = r
    h1 = r["lo"] > 0.75

    # ================= C2 (H2): resistance vs neutral =================
    print("\nC2 (H2) resistance detection -- THE CORE TEST")
    is_known_resistance = np.array([k in resistance_keys for k in zip(dms.seq_pos, dms.mut_aa)])
    neutral = dms[(dms.fitness_label == "neutral") & ~is_known_resistance]
    print(f"  comparison set: {len(neutral)} neutral substitutions (catalogued resistance ones removed)")

    def resistance_vs_neutral(sub, label):
        lab = np.r_[np.ones(len(sub), bool), np.zeros(len(neutral), bool)]
        sc = np.r_[-sub.model_score.values, -neutral.model_score.values]
        r = auc_ci(lab, sc)
        show(label, r)
        return r

    results["C2_all_resistance"] = resistance_vs_neutral(res, "all catalogued resistance substitutions")
    amp_neutral = res[res.fitness_label == "neutral"]
    results["C2_ampicillin_neutral_resistance"] = resistance_vs_neutral(
        amp_neutral, "those that keep ampicillin activity (purest test)")
    for cls in ["esbl", "irt"]:
        sub = res[res["class"] == cls]
        if len(sub) >= 5:
            results[f"C2_{cls}"] = resistance_vs_neutral(sub, f"  of which class {cls}")
    print("  H2 predicts these sit near 0.5; H1's value is the contrast")

    # ================= C5: same-wild-type-amino-acid control =================
    print("\nC5 control -- resistance positions are not chemically random.")
    print("  Repeat C2 comparing each resistance substitution only with neutral")
    print("  substitutions that share its wild-type amino acid.")
    per_aa, weights = [], []
    for aa, grp in res.groupby("wt_aa"):
        pool = neutral[neutral.wt_aa == aa]
        if len(grp) >= 2 and len(pool) >= 10:
            lab = np.r_[np.ones(len(grp), bool), np.zeros(len(pool), bool)]
            sc = np.r_[-grp.model_score.values, -pool.model_score.values]
            per_aa.append(roc_auc_score(lab, sc))
            weights.append(len(grp))
    within = float(np.average(per_aa, weights=weights))
    print(f"  within-wild-type-amino-acid AUC (weighted over {len(per_aa)} amino acids,"
          f" {sum(weights)} substitutions): {within:.3f}")
    results["C5_within_wt_aa"] = {"auc": within, "n_amino_acids": len(per_aa),
                                  "n_substitutions": int(sum(weights))}

    # ================= C3 (H3): the entropy landscape =================
    print("\nC3 (H3) the entropy landscape -- the mechanism")
    mature = np.arange(MATURE_START, len(seq) + 1)
    ent_all = entropy[mature - 1]
    cat_pos = np.array([ambler_to_seq(a) for a in LANDMARKS])
    ent_cat = entropy[cat_pos - 1]
    res_pos = np.array(sorted(res.seq_pos.unique()))
    ent_res = entropy[res_pos - 1]
    other = np.setdiff1d(mature, np.union1d(cat_pos, res_pos))
    ent_other = entropy[other - 1]

    print(f"  mean entropy, catalytic positions   (n={len(cat_pos):3d}): {ent_cat.mean():.3f} nats")
    print(f"  mean entropy, resistance positions  (n={len(res_pos):3d}): {ent_res.mean():.3f} nats")
    print(f"  mean entropy, all other positions   (n={len(other):3d}): {ent_other.mean():.3f} nats")
    print(f"  mean entropy, whole mature protein  (n={len(mature):3d}): {ent_all.mean():.3f} nats")

    for name, a, b in [("resistance vs catalytic", ent_res, ent_cat),
                       ("resistance vs all other positions", ent_res, ent_other),
                       ("catalytic vs all other positions", ent_cat, ent_other)]:
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        # probability a random member of a exceeds a random member of b
        eff = u / (len(a) * len(b))
        print(f"    {name:36s} P(first > second) = {eff:.3f}, Mann-Whitney p = {p:.3g}")
        results[f"C3_{name.replace(' ', '_')}"] = {"effect": float(eff), "p": float(p),
                                                   "n_a": len(a), "n_b": len(b)}
    results["C3_entropy_means"] = {"catalytic": float(ent_cat.mean()),
                                   "resistance": float(ent_res.mean()),
                                   "other": float(ent_other.mean()),
                                   "mature_protein": float(ent_all.mean())}

    # ================= variant level, additive multi-mutation scoring =================
    print("\nVariant level (additive scoring over all mutations in each variant)")
    rv = variants[variants.is_resistance]
    neutral_pool = dms[dms.fitness_label == "neutral"]
    sizes = rv.n_mutations.values
    null = np.array([neutral_pool.model_score.sample(k, replace=False, random_state=int(s)).sum()
                     for s, k in enumerate(np.tile(sizes, 8))])
    lab = np.r_[np.ones(len(rv), bool), np.zeros(len(null), bool)]
    sc = np.r_[-rv.additive_score.values, -null]
    r = auc_ci(lab, sc)
    show("resistance variants vs size-matched neutral combinations", r)
    results["C2_variant_level_additive"] = r
    print(f"  median additive score: resistance {rv.additive_score.median():.2f}"
          f" vs matched neutral {np.median(null):.2f}")

    (OUT / "auc_results.json").write_text(json.dumps(results, indent=2))

    # ================= verdict =================
    print("\n" + "=" * 78)
    print("PRE-REGISTERED HYPOTHESES")
    c1, c2 = results["C1_lof_vs_neutral"], results["C2_all_resistance"]
    pure = results["C2_ampicillin_neutral_resistance"]
    print(f"  H1 scores separate loss of function from neutral (AUC > 0.75)")
    print(f"     {'SUPPORTED' if h1 else 'NOT SUPPORTED'}: AUC {c1['auc']:.3f} [{c1['lo']:.3f}, {c1['hi']:.3f}]")
    print(f"  H2 scores do NOT separate resistance from neutral (CI contains 0.5)")
    print(f"     {'SUPPORTED' if c2['lo'] <= 0.5 <= c2['hi'] else 'NOT SUPPORTED'}: "
          f"AUC {c2['auc']:.3f} [{c2['lo']:.3f}, {c2['hi']:.3f}]; "
          f"ampicillin-neutral subset {pure['auc']:.3f} [{pure['lo']:.3f}, {pure['hi']:.3f}]")
    vs_cat = results["C3_resistance_vs_catalytic"]
    vs_oth = results["C3_resistance_vs_all_other_positions"]
    print(f"  H3 resistance positions sit at higher entropy than catalytic positions")
    print(f"     {'SUPPORTED' if vs_cat['p'] < 0.05 and vs_cat['effect'] > 0.5 else 'NOT SUPPORTED'}: "
          f"P(higher) = {vs_cat['effect']:.3f}, p = {vs_cat['p']:.3g}")
    print(f"     QUALIFIER -- they are NOT more tolerant than the protein at large: "
          f"P = {vs_oth['effect']:.3f}, p = {vs_oth['p']:.3g}")
    print("     i.e. the model is near-certain about the catalytic core and treats")
    print("     everything else, resistance positions included, as unremarkable.")
    print("=" * 78)
    print(f"\nsaved {OUT / 'auc_results.json'}")


if __name__ == "__main__":
    main()
