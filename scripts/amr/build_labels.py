"""PHASE A3 + B: build the labelled, scored tables the analysis runs on.

Three outputs, all in results/amr/:

  dms_labels.csv  every Stiffler single mutant, labelled loss-of-function / neutral /
                  ambiguous, with the model's score, entropy and within-protein percentile.
  mutations.csv   one row per distinct resistance substitution (the level H2 is tested at),
                  carrying its clinical class, its measured ampicillin fitness and the model score.
  variants.csv    one row per catalogued TEM variant, with an additive multi-mutation score.

LABEL THRESHOLD: the loss-of-function / neutral boundary is the trough of the fitness
density between the two modes, NOT a round number and NOT the median. See THRESHOLD_NOTE.

Run verify_numbering.py and fetch_variants.py first.
Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\build_labels.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import AMR, TEM1_DMS_ID, ambler_to_seq, parse_mutation, seq_to_ambler, tem1_sequence
from src.evaluate import PG_DIR, RESULTS, cached_logprobs
from src.score import AAS, entropy_from_logprobs, logratio_from_logprobs

OUT = RESULTS / "amr"
KDE_BANDWIDTH = 0.15
LABEL_MARGIN = 0.15          # half-width of the excluded band around the trough
RESISTANCE_CLASSES = ("esbl", "irt", "esbl_irt")
# A substitution can occur in variants of several classes. Documented precedence, highest first.
CLASS_PRECEDENCE = ("esbl", "esbl_irt", "irt", "narrow_spectrum", "unknown")

THRESHOLD_NOTE = (
    "Loss-of-function and neutral are separated at the trough of the kernel density of the "
    "Stiffler single-mutant fitness distribution, taken between the two principal modes "
    f"(Gaussian KDE, bandwidth {KDE_BANDWIDTH}). Variants within +/-{LABEL_MARGIN} of the "
    "trough are labelled ambiguous and excluded from the loss-of-function analysis. The "
    "trough location is stable to within 0.1 across bandwidths 0.08-0.20. ProteinGym's own "
    "cutoff for this assay is the median, which falls on the slope rather than in the trough."
)


def fitness_threshold(scores: np.ndarray) -> dict:
    kde = gaussian_kde(scores, bw_method=KDE_BANDWIDTH)
    grid = np.linspace(scores.min(), scores.max(), 4000)
    dens = kde(grid)
    modes, troughs = argrelextrema(dens, np.greater)[0], argrelextrema(dens, np.less)[0]
    lo_mode, hi_mode = grid[modes[0]], grid[modes[-1]]
    between = [i for i in troughs if lo_mode < grid[i] < hi_mode]
    assert between, "no density trough between the modes: distribution is not bimodal"
    trough = float(grid[between[int(np.argmin(dens[between]))]])
    return {"trough": trough, "lof_mode": float(lo_mode), "neutral_mode": float(hi_mode),
            "margin": LABEL_MARGIN, "bandwidth": KDE_BANDWIDTH}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seq = tem1_sequence()

    # ---- model readouts for TEM-1, from the scan cached during Gate 4 (no new model run)
    logprobs = cached_logprobs(None, None, TEM1_DMS_ID, seq)
    lr = logratio_from_logprobs(logprobs, seq)
    entropy = entropy_from_logprobs(logprobs)
    wt_mask = np.zeros_like(lr, dtype=bool)
    wt_mask[np.arange(len(seq)), [AAS.index(a) for a in seq]] = True
    others = np.sort(lr[~wt_mask])
    pct = 100 * (others.size - np.searchsorted(others, lr, side="right")) / others.size

    def score_of(wt, ambler, mut):
        sp = ambler_to_seq(ambler)
        assert seq[sp - 1] == wt, f"wild type mismatch at Ambler {ambler}: {seq[sp-1]} not {wt}"
        j = AAS.index(mut)
        return lr[sp - 1, j], pct[sp - 1, j], entropy[sp - 1], sp

    # ---- the Stiffler assay: loss-of-function labels
    dms = pd.read_csv(PG_DIR / f"{TEM1_DMS_ID}.csv")
    singles = dms[~dms["mutant"].str.contains(":")].copy()
    th = fitness_threshold(singles["DMS_score"].values)
    lo, hi = th["trough"] - LABEL_MARGIN, th["trough"] + LABEL_MARGIN
    singles["fitness_label"] = np.where(singles["DMS_score"] <= lo, "lof",
                                np.where(singles["DMS_score"] >= hi, "neutral", "ambiguous"))
    parsed = singles["mutant"].map(parse_mutation)
    singles["wt_aa"] = [p[0] for p in parsed]
    singles["seq_pos"] = [p[1] for p in parsed]
    singles["mut_aa"] = [p[2] for p in parsed]
    singles["ambler_pos"] = singles["seq_pos"].map(seq_to_ambler)
    singles["model_score"] = [lr[p - 1, AAS.index(m)] for p, m in zip(singles.seq_pos, singles.mut_aa)]
    singles["model_percentile"] = [pct[p - 1, AAS.index(m)] for p, m in zip(singles.seq_pos, singles.mut_aa)]
    singles["entropy"] = [entropy[p - 1] for p in singles.seq_pos]

    print(f"loss-of-function threshold (density trough): {th['trough']:+.3f}")
    print(f"  modes at {th['lof_mode']:+.3f} (loss of function) and {th['neutral_mode']:+.3f} (neutral)")
    print(f"  excluded band: {lo:+.3f} to {hi:+.3f}")
    print(singles["fitness_label"].value_counts().to_string(), "\n")

    # ---- catalogued resistance variants
    raw = pd.read_csv(AMR / "tem_variants_raw.csv", keep_default_na=False)
    usable = raw[(raw.status == "ok") & (raw.n_mutations > 0)].copy()

    var_rows, mut_index = [], {}
    for r in usable.to_dict("records"):
        toks = [t for t in r["mutations"].split(";") if t]
        scores = []
        for t in toks:
            wt, ambler, mut = parse_mutation(t)
            sc, pc, ent, sp = score_of(wt, ambler, mut)
            scores.append(sc)
            rec = mut_index.setdefault(t, {
                "mutation": t, "wt_aa": wt, "ambler_pos": ambler, "mut_aa": mut, "seq_pos": sp,
                "model_score": sc, "model_percentile": pc, "entropy": ent,
                "classes_seen": set(), "n_variants": 0, "example_variants": [],
            })
            rec["classes_seen"].add(r["class"])
            rec["n_variants"] += 1
            if len(rec["example_variants"]) < 3:
                rec["example_variants"].append(r["variant"])
        var_rows.append({
            "variant": r["variant"], "tem_number": r["tem_number"], "accession": r["accession"],
            "class": r["class"], "phenotype": r["phenotype"],
            "phenotype_uncertain": r["phenotype_uncertain"],
            "n_mutations": len(toks), "mutations": r["mutations"],
            "additive_score": float(np.sum(scores)), "mean_score": float(np.mean(scores)),
            "min_score": float(np.min(scores)),
            "has_signal_peptide_change": bool(r["signal_peptide_changes"]),
        })

    variants = pd.DataFrame(var_rows)
    variants["is_resistance"] = variants["class"].isin(RESISTANCE_CLASSES)
    variants.to_csv(OUT / "variants.csv", index=False)

    # ---- mutation level: one row per distinct substitution, with a documented precedence rule
    dms_lookup = singles.set_index(["seq_pos", "mut_aa"])[["DMS_score", "fitness_label"]]
    for rec in mut_index.values():
        seen = rec.pop("classes_seen")
        rec["classes_seen"] = ";".join(sorted(seen))
        rec["class"] = next((c for c in CLASS_PRECEDENCE if c in seen), "unknown")
        rec["example_variants"] = ";".join(rec["example_variants"])
        key = (rec["seq_pos"], rec["mut_aa"])
        rec["dms_score"] = float(dms_lookup.loc[key, "DMS_score"]) if key in dms_lookup.index else np.nan
        rec["fitness_label"] = dms_lookup.loc[key, "fitness_label"] if key in dms_lookup.index else "not_measured"
    mutations = pd.DataFrame(mut_index.values()).sort_values(["class", "ambler_pos"])
    mutations["is_resistance"] = mutations["class"].isin(RESISTANCE_CLASSES)
    mutations.to_csv(OUT / "mutations.csv", index=False)

    singles.drop(columns=["mutated_sequence"], errors="ignore").to_csv(OUT / "dms_labels.csv", index=False)
    (OUT / "label_thresholds.json").write_text(json.dumps(
        {**th, "lof_max": lo, "neutral_min": hi, "note": THRESHOLD_NOTE,
         "counts": singles["fitness_label"].value_counts().to_dict()}, indent=2))

    # ---- what we ended up with
    print("catalogued variants by class (usable, >=1 mutation):")
    print(variants.groupby("class").agg(variants=("variant", "size"),
                                        single_mutation=("n_mutations", lambda n: (n == 1).sum()),
                                        median_additive=("additive_score", "median")
                                        ).round(2).to_string(), "\n")
    res = mutations[mutations.is_resistance]
    print(f"distinct resistance substitutions: {len(res)}")
    print(res["class"].value_counts().to_string())
    print(f"  measured in the Stiffler assay: {(res.fitness_label != 'not_measured').sum()}/{len(res)}")
    print("  their measured fitness labels:")
    print("   ", res["fitness_label"].value_counts().to_dict(), "\n")
    print("substitutions appearing in more than one class (precedence applied):")
    multi = mutations[mutations.classes_seen.str.contains(";")]
    print(f"  {len(multi)} of {len(mutations)}; precedence order {CLASS_PRECEDENCE}\n")
    print(f"saved {OUT / 'variants.csv'}, {OUT / 'mutations.csv'}, {OUT / 'dms_labels.csv'}")


if __name__ == "__main__":
    main()
