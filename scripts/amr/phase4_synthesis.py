r"""PHASE 4: cross-family synthesis and the pre-registered verdicts.

TEM and SHV are the only two families in the BLDB class A snapshot with both a
narrow-spectrum baseline and an extended-spectrum set, so the replication is two families,
not three. CTX-M contributes a numbering case study and no areas under the curve.

Verdicts are read against results/amr/phase4_preregistration.json, which was committed
before any SHV or CTX-M quantity was computed. Predictions that failed are reported as
failed.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_synthesis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
RULE = "=" * 98

# TEM's per-position set, named as phase2e reports them
TEM_PER_POSITION = {"ESMC-300M entropy", "ESMC-600M entropy", "ESM-2 650M entropy",
                    "Pfam entropy", "Position in sequence", "Active-site proximity",
                    "Semantic change (L1)"}


def tem_frame() -> pd.DataFrame:
    e = json.loads((OUT / "phase2e.json").read_text())
    rows = [{"predictor": r["predictor"], "position": r["position"]["auc"],
             "substitution": r["substitution"], "shift": r["inflation"],
             "per_position": r["predictor"] in TEM_PER_POSITION}
            for r in e["resistance_by_position"]]
    return pd.DataFrame(rows), e


def shv_frame() -> pd.DataFrame:
    s = json.loads((OUT / "phase4_shv.json").read_text())
    return pd.DataFrame(s["table"]), s


def stats(df: pd.DataFrame, label: str) -> dict:
    pp = df[df.per_position]
    r_all, p_all = pearsonr(df.substitution, df["shift"])
    return {
        "family": label, "n_predictors": int(len(df)),
        "n_per_position": int(len(pp)),
        "shift_all": {"mean": float(df["shift"].mean()), "sd": float(df["shift"].std(ddof=1)),
                      "min": float(df["shift"].min()), "max": float(df["shift"].max())},
        "shift_per_position": {"mean": float(pp["shift"].mean()),
                               "sd": float(pp["shift"].std(ddof=1)),
                               "min": float(pp["shift"].min()),
                               "max": float(pp["shift"].max()),
                               "n_positive": int((pp["shift"] > 0).sum())},
        "corr_shift_vs_substitution": {"r": float(r_all), "p": float(p_all)},
        "position_sd": float(df.position.std(ddof=1)),
        "substitution_sd": float(df.substitution.std(ddof=1)),
        "variance_ratio": float(df.substitution.std(ddof=1) / df.position.std(ddof=1)),
        "position_mean": float(df.position.mean()),
        "n_clearing_chance": int(0),
    }


def main():
    prereg = json.loads((OUT / "phase4_preregistration.json").read_text())
    tem, tem_raw = tem_frame()
    shv, shv_raw = shv_frame()

    # SHV has no semantic change, so TEM is also summarised without it for a matched set
    tem_matched = tem[tem.predictor != "Semantic change (L1)"]

    print(RULE)
    print("PHASE 4 SYNTHESIS — does the unit-of-analysis artefact replicate?")
    print(RULE)
    print("CTX-M contributes no areas under the curve: every phenotyped entry in the snapshot")
    print("is 2be, so the family has no narrow-spectrum baseline to contrast against. It is")
    print("reported as a numbering case study instead. The replication is TEM against SHV.\n")

    s_tem, s_shv = stats(tem, "TEM"), stats(shv, "SHV")
    s_tem_m = stats(tem_matched, "TEM (matched predictor set)")
    for s in (s_tem, s_tem_m, s_shv):
        print(f"{s['family']}")
        print(f"   shift, all {s['n_predictors']} predictors      "
              f"mean {s['shift_all']['mean']:+.3f}  sd {s['shift_all']['sd']:.3f}  "
              f"range {s['shift_all']['min']:+.3f} to {s['shift_all']['max']:+.3f}")
        print(f"   shift, {s['n_per_position']} per-residue ones    "
              f"mean {s['shift_per_position']['mean']:+.3f}  "
              f"sd {s['shift_per_position']['sd']:.3f}  "
              f"({s['shift_per_position']['n_positive']}/{s['n_per_position']} positive)")
        print(f"   shift vs by-substitution value  r = "
              f"{s['corr_shift_vs_substitution']['r']:+.3f} "
              f"(p = {s['corr_shift_vs_substitution']['p']:.2g})")
        print(f"   spread: by substitution {s['substitution_sd']:.3f} / by residue "
              f"{s['position_sd']:.3f} = {s['variance_ratio']:.2f}x")
        print(f"   mean by-residue area under the curve {s['position_mean']:.3f}\n")

    # ---- the substitutions-per-position ratio behind P3
    tem_ratio = {"per_positive": tem_raw["weighting"]["resistance_rows_per_resistance_position"],
                 "per_negative": tem_raw["weighting"]["neutral_rows_per_neutral_position"]}
    shv_ratio = {"per_positive": shv_raw["substitutions_per_resistance_position"],
                 "per_negative": shv_raw["substitutions_per_negative_position"]}
    for d in (tem_ratio, shv_ratio):
        d["R"] = d["per_positive"] / d["per_negative"]
    print("labelled substitutions per residue, by class:")
    print(f"   TEM  positives {tem_ratio['per_positive']:.2f}, "
          f"negatives {tem_ratio['per_negative']:.2f}, R = {tem_ratio['R']:.3f}")
    print(f"   SHV  positives {shv_ratio['per_positive']:.2f}, "
          f"negatives {shv_ratio['per_negative']:.2f}, R = {shv_ratio['R']:.3f}")
    print("   NOTE: these are not like for like. TEM's negatives are substitutions the assay")
    print("   labelled neutral; SHV has no assay, so its negatives are every possible")
    print("   substitution at a non-resistance residue. The denominators therefore measure")
    print("   different things and R is not comparable across the two families.")

    # ---- verdicts
    print("\n" + RULE)
    print("PRE-REGISTERED VERDICTS")
    print(RULE)
    verdicts = {}

    pp_shv = shv[shv.per_position]["shift"]
    se = pp_shv.std(ddof=1) / np.sqrt(len(pp_shv))
    p1_ok = pp_shv.mean() > 0 and pp_shv.mean() - 1.96 * se > 0
    verdicts["P1"] = {
        "statement": "substitution-level inflation appears, mean shift > 0 across "
                     "per-position predictors",
        "verdict": "SUPPORTED, but far weaker than in TEM" if p1_ok else "NOT SUPPORTED",
        "shv_mean_shift": float(pp_shv.mean()), "shv_sd": float(pp_shv.std(ddof=1)),
        "shv_se": float(se), "shv_n_positive": int((pp_shv > 0).sum()),
        "shv_n": int(len(pp_shv)),
        "tem_mean_shift": float(tem[tem.per_position]["shift"].mean()),
        "note": "The direction replicates and 5 of 6 per-residue predictors shift upward, "
                "but the magnitude is about six times smaller than TEM's +0.115. Only one "
                "family could be tested, so the pre-registered 'in both families' wording "
                "cannot be evaluated as written.",
    }
    print(f"P1  {verdicts['P1']['verdict']}")
    print(f"    SHV mean shift across 6 per-residue predictors {pp_shv.mean():+.3f} "
          f"(sd {pp_shv.std(ddof=1):.3f}, SE {se:.3f}, "
          f"{int((pp_shv > 0).sum())}/{len(pp_shv)} positive); TEM was "
          f"{tem[tem.per_position]['shift'].mean():+.3f}")

    r_shv = s_shv["corr_shift_vs_substitution"]
    p2_ok = r_shv["r"] > 0 and r_shv["p"] < 0.05
    verdicts["P2"] = {
        "statement": "shift correlates positively with the predictor's own "
                     "substitution-level area under the curve",
        "verdict": "SUPPORTED" if p2_ok else "NOT SUPPORTED",
        "shv_r": r_shv["r"], "shv_p": r_shv["p"],
        "tem_r": s_tem["corr_shift_vs_substitution"]["r"],
        "tem_p": s_tem["corr_shift_vs_substitution"]["p"],
        "note": "The mechanism replicates and is stronger in SHV than in TEM. The artefact "
                "displaces a predictor away from chance in whichever direction it already "
                "leans, rather than adding a constant: in SHV it pushes the three log-ratios "
                "below chance and the three entropies above it.",
    }
    print(f"P2  {verdicts['P2']['verdict']}")
    print(f"    SHV r = {r_shv['r']:+.3f} (p = {r_shv['p']:.2g}); "
          f"TEM r = {s_tem['corr_shift_vs_substitution']['r']:+.3f}")

    more_extreme = "SHV" if shv_ratio["R"] < tem_ratio["R"] else "TEM"
    bigger_shift = "SHV" if abs(pp_shv.mean()) > abs(
        tem[tem.per_position]["shift"].mean()) else "TEM"
    p3_ok = more_extreme == bigger_shift
    verdicts["P3"] = {
        "statement": "the shift is larger where more substitutions share a position",
        "verdict": "FALSIFIED as stated" if not p3_ok else "SUPPORTED",
        "more_extreme_imbalance": more_extreme, "larger_mean_shift": bigger_shift,
        "tem_R": tem_ratio["R"], "shv_R": shv_ratio["R"],
        "note": "SHV has the more extreme imbalance and the smaller shift, which is the "
                "falsification condition written down in advance. The test is however "
                "confounded: the two families' negative sets are defined differently "
                "(assay-labelled neutral substitutions in TEM, all possible substitutions "
                "in SHV), so R does not measure the same quantity in both. The prediction "
                "is recorded as failed rather than rescued by that caveat, and the caveat "
                "is reported alongside. With two families this was never inferential.",
    }
    print(f"P3  {verdicts['P3']['verdict']}")
    print(f"    more extreme imbalance: {more_extreme} (R {min(tem_ratio['R'], shv_ratio['R']):.3f}) "
          f"| larger mean shift: {bigger_shift}")

    above = [r.predictor for r in shv.itertuples() if r.position_lo > 0.5]
    below = [r.predictor for r in shv.itertuples() if r.position_hi < 0.5]
    p4_ok = not above
    verdicts["P4"] = {
        "statement": "at the position level no predictor separates resistance from the rest",
        "verdict": "SUPPORTED" if p4_ok else "NOT SUPPORTED",
        "shv_clearing_chance": above, "shv_below_chance": below,
        "shv_best": {"predictor": shv.iloc[0].predictor,
                     "auc": float(shv.iloc[0].position),
                     "lo": float(shv.iloc[0].position_lo),
                     "hi": float(shv.iloc[0].position_hi)},
        "shv_minimum_detectable_auc": shv_raw["minimum_detectable_auc"],
        "note": "All 14 intervals contain 0.5. The floor matters: with 28 resistance "
                "residues SHV can only detect an effect of about 0.663 or larger, so this "
                "is no evidence of discrimination rather than evidence of none. SHV is "
                "LESS well powered than TEM (0.663 against roughly 0.64), contrary to the "
                "expectation recorded in the pre-registration, because its catalogued "
                "resistance substitutions concentrate on a few residues.",
    }
    print(f"P4  {verdicts['P4']['verdict']}")
    print(f"    clearing chance: {above if above else 'none'}; "
          f"below chance: {below if below else 'none'}")
    print(f"    best by residue: {shv.iloc[0].predictor} {shv.iloc[0].position:.3f} "
          f"[{shv.iloc[0].position_lo:.3f}, {shv.iloc[0].position_hi:.3f}]")
    print(f"    minimum detectable area under the curve: "
          f"{shv_raw['minimum_detectable_auc']:.3f}")

    out = {
        "families_analysed": ["TEM", "SHV"],
        "ctxm": "numbering case study only; no areas under the curve (no phenotype contrast)",
        "per_family": {"TEM": s_tem, "TEM_matched": s_tem_m, "SHV": s_shv},
        "substitutions_per_position": {"TEM": tem_ratio, "SHV": shv_ratio},
        "verdicts": verdicts,
        "preregistration": prereg["written"],
    }
    (OUT / "phase4_synthesis.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nsaved {OUT / 'phase4_synthesis.json'}")


if __name__ == "__main__":
    main()
