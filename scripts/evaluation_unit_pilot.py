"""Exploratory ProteinGym pilot for substitution-count and residue-level AUC.

Uses cached ESM Cambrian 300M entropy. ProteinGym bin 0 is the lower-performing
class. Keep residues with at least five measured single substitutions and call
a residue sensitive when at least half its measured substitutions are in bin 0.
All three AUCs use this same residue set. Lower entropy ranks as more sensitive.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import DATA, PG_DIR, RESULTS, cached_logprobs
from src.score import AAS, entropy_from_logprobs

ASSAYS = {
    "TPMT abundance": "TPMT_HUMAN_Matreyek_2018",
    "CBX4 stability": "CBX4_HUMAN_Tsuboyama_2023_2K28",
    "GFP fluorescence": "GFP_AEQVI_Sarkisyan_2016",
}
METHODS = {
    "substitution": ("Substitution-counted", "#a95425"),
    "equal_residue_within_class": ("Equal residue weight within class", "#136c6b"),
    "residue_outcome": ("One outcome per residue", "#584987"),
}
SCENARIOS = {
    "one_per_residue_class": "One per residue and class",
    "random_thinning": "Random thinning",
    "score_aligned_thinning": "Score-aligned thinning",
    "score_opposed_thinning": "Score-opposed thinning",
}
AA_PATTERN = "".join(AAS)
MIN_SUBSTITUTIONS = 5


def assay_counts(assay_id, sequence, source=None):
    if source is None:
        source = PG_DIR / f"{assay_id}.csv"
    df = pd.read_csv(source, usecols=["mutant", "DMS_score_bin"])
    parts = df["mutant"].str.extract(rf"^([{AA_PATTERN}])([1-9][0-9]*)([{AA_PATTERN}])$")
    keep = parts[0].notna() & df["DMS_score_bin"].isin([0, 1])
    observed = df.loc[keep].assign(wt=parts.loc[keep, 0], pos=parts.loc[keep, 1].astype(int))
    if observed["mutant"].duplicated().any():
        raise ValueError(f"{assay_id}: duplicate single substitutions")
    if any(pos > len(sequence) or sequence[pos - 1] != wt
           for pos, wt in zip(observed["pos"], observed["wt"])):
        raise ValueError(f"{assay_id}: assay numbering disagrees with the target sequence")
    counts = pd.crosstab(observed["pos"], observed["DMS_score_bin"]).reindex(columns=[0, 1], fill_value=0)
    counts = counts[counts.sum(axis=1) >= MIN_SUBSTITUTIONS]
    return counts.index.to_numpy() - 1, counts.to_numpy(dtype=int)


def ranking_kernel(score):
    difference = score[:, None] - score[None, :]
    return (difference > 0).astype(float) + 0.5 * (difference == 0)


def weighted_auc(kernel, positive, negative):
    """AUC for row-wise weights, with half credit for tied scores."""
    numerator = np.sum((positive @ kernel) * negative, axis=-1)
    denominator = positive.sum(axis=-1) * negative.sum(axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def estimate(name, counts, kernel, rng, reps):
    pos, neg = counts.T
    sensitive = pos >= neg
    boot = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=reps)
    definitions = {
        "substitution": (pos, neg),
        "equal_residue_within_class": (pos > 0, neg > 0),
        "residue_outcome": (sensitive, ~sensitive),
    }
    points, draws = {}, {}
    for method, (positive, negative) in definitions.items():
        points[method] = float(weighted_auc(kernel, positive.astype(float), negative.astype(float)))
        draws[method] = weighted_auc(kernel, boot * positive, boot * negative)

    # A bootstrap cannot estimate variability across positives or negatives
    # when either group in the collapsed outcome contains only one residue.
    if min(sensitive.sum(), (~sensitive).sum()) < 2:
        draws["residue_outcome"][:] = np.nan

    for left, right, contrast in [
        ("substitution", "equal_residue_within_class", "counting_shift"),
        ("residue_outcome", "equal_residue_within_class", "residue_outcome_shift"),
    ]:
        points[contrast] = points[left] - points[right]
        draws[contrast] = draws[left] - draws[right]

    records = []
    for method, auc in points.items():
        valid = draws[method][np.isfinite(draws[method])]
        low, high = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
        records.append({
            "assay": name, "method": method, "estimate": auc, "ci_low": low, "ci_high": high,
            "bootstrap_draws_used": valid.size, "bootstrap_draws_requested": reps,
            "residues": len(pos), "substitutions": int(counts.sum()),
            "positive_substitutions": int(pos.sum()), "negative_substitutions": int(neg.sum()),
            "residues_with_positive_substitutions": int((pos > 0).sum()),
            "residues_with_negative_substitutions": int((neg > 0).sum()),
            "positive_residues": int(sensitive.sum()), "negative_residues": int((~sensitive).sum()),
        })
    return records


def thin_counts(count, score, rng, reps):
    """Retain one row per occupied residue/class and half the remaining rows."""
    base = (count > 0).astype(int)
    tickets = np.repeat(np.arange(len(count)), count - base)
    n_extra = len(tickets) // 2
    weights = np.zeros(len(count))
    covered = count > 0
    if np.any(covered) and np.std(score[covered]) > 0:
        weights[covered] = (score[covered] - score[covered].mean()) / score[covered].std()
    scenarios = {"one_per_residue_class": np.tile(base, (reps, 1))}
    for name, direction in [("random_thinning", 0), ("score_aligned_thinning", 1),
                            ("score_opposed_thinning", -1)]:
        draws = np.tile(base, (reps, 1))
        if n_extra:
            # Gumbel top-k samples available rows without replacement.
            priority = rng.gumbel(size=(reps, len(tickets))) + direction * weights[tickets]
            chosen = np.argpartition(priority, -n_extra, axis=1)[:, -n_extra:]
            np.add.at(draws, (np.arange(reps)[:, None], tickets[chosen]), 1)
        scenarios[name] = draws
    return scenarios


def coverage_controls(name, counts, score, kernel, rng, reps):
    pos = thin_counts(counts[:, 0], score, rng, reps)
    neg = thin_counts(counts[:, 1], -score, rng, reps)
    reference = weighted_auc(kernel, (counts[:, 0] > 0).astype(float), (counts[:, 1] > 0).astype(float))
    records = []
    for scenario in SCENARIOS:
        positive, negative = pos[scenario], neg[scenario]
        auc = weighted_auc(kernel, positive, negative)
        lo, median, hi = np.quantile(auc - reference, [0.025, 0.5, 0.975])
        records.append({
            "assay": name, "scenario": scenario, "median_auc_shift": median,
            "simulation_q025": lo, "simulation_q975": hi,
            "equal_residue_within_class_auc": float(reference),
            "retained_positive_substitutions": int(positive[0].sum()),
            "retained_negative_substitutions": int(negative[0].sum()),
            "simulation_draws": reps,
        })
    return records


def save_figure(estimates, controls, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    names = list(ASSAYS)
    locations = np.arange(len(names))
    for offset, (method, (label, color)) in zip([-.20, 0, .20], METHODS.items()):
        rows = estimates[estimates["method"] == method].set_index("assay").loc[names]
        y = locations + offset
        left.hlines(y, rows["ci_low"], rows["ci_high"], color=color, lw=1.6)
        left.scatter(rows["estimate"], y, facecolors=[color if pd.notna(lo) else "white"
                                                      for lo in rows["ci_low"]],
                     edgecolors=color, zorder=3, label=label)
    left.axvline(.5, color=".55", ls="--", lw=1)
    left.set(xlim=(0, 1.01), yticks=locations, yticklabels=names,
             xlabel="AUROC (95% residue-bootstrap interval)", title="A   Three evaluation methods")
    left.invert_yaxis()
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, fontsize=8)

    colors = ["#136c6b", "#4c6895", "#a95425", "#584987"]
    for offset, ((scenario, label), color) in zip([-.27, -.09, .09, .27], zip(SCENARIOS.items(), colors)):
        rows = controls[controls["scenario"] == scenario].set_index("assay").loc[names]
        y = locations + offset
        right.hlines(y, rows["simulation_q025"], rows["simulation_q975"], color=color, lw=1.6)
        right.scatter(rows["median_auc_shift"], y, color=color, zorder=3, label=label)
    right.axvline(0, color=".55", ls="--", lw=1)
    right.set(yticks=locations, yticklabels=names,
              xlabel="AUROC shift (95% simulation range)",
              title="B   Controlled changes in coverage")
    right.invert_yaxis()
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, fontsize=8, ncol=2)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("How substitution coverage changes entropy-based evaluation", fontweight="bold")
    fig.supxlabel("The open marker shows the GFP residue-level estimate based on one positive residue.",
                  fontsize=8)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    metadata = pd.read_csv(DATA / "DMS_substitutions.csv").set_index("DMS_id")
    rng = np.random.default_rng(0)
    estimates, controls = [], []
    for name, assay_id in ASSAYS.items():
        sequence = metadata.at[assay_id, "target_seq"]
        positions, counts = assay_counts(assay_id, sequence)
        if counts.size == 0 or (counts.sum(axis=0) == 0).any():
            raise ValueError(f"{assay_id}: insufficient measured positions or missing substitution class")
        scan = RESULTS / "logprobs" / f"{assay_id}.npy"
        if not scan.is_file():
            raise FileNotFoundError(f"Cached ESM Cambrian 300M scan required: {scan}")
        score = -entropy_from_logprobs(cached_logprobs(None, None, assay_id, sequence))[positions]
        if not np.isfinite(score).all():
            raise ValueError(f"{assay_id}: cached entropy contains non-finite values")
        kernel = ranking_kernel(score)
        estimates.extend({"assay_id": assay_id, **row} for row in estimate(name, counts, kernel, rng, args.reps))
        controls.extend({"assay_id": assay_id, **row}
                        for row in coverage_controls(name, counts, score, kernel, rng, args.reps))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(estimates)
    simulation = pd.DataFrame(controls)
    result.to_csv(args.out_dir / "evaluation_unit_pilot_estimates.csv", index=False)
    simulation.to_csv(args.out_dir / "evaluation_unit_pilot_coverage.csv", index=False)
    save_figure(result, simulation, args.out_dir / "evaluation_unit_pilot")
    print(result[["assay", "method", "estimate", "ci_low", "ci_high", "positive_residues"]].to_string(index=False))


if __name__ == "__main__":
    main()
