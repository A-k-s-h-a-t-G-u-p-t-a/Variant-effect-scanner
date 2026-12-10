"""Screen or evaluate the held-out ProteinGym v1.3 assay cohort."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices

from evaluation_unit_pilot import ASSAYS, MIN_SUBSTITUTIONS, assay_counts, estimate, plt, ranking_kernel
from src.evaluate import DATA, RESULTS
from src.model import load_model
from src.score import AAS, entropy_from_logprobs, scan_logprobs

RELEASE = "https://doi.org/10.5281/zenodo.15293562"
REFERENCE_MD5 = "c434631737013fceb56efc98056151e0"
ARCHIVE_MD5 = "ca1a4d46941ef33cc972245347118c7d"
MODEL_ID = "biohub/ESMC-300M-hf"
MODEL_REVISION = "5554e4b3ab19eb66f04d7ff8e8c2d36c69b52fa0"
MIN_RESIDUES = 30
MIN_CLASS_RESIDUES = 5
MAX_LENGTH = 512
MIN_IDENTITY = 0.30
MIN_SHORTER_COVERAGE = 0.80
BOOTSTRAPS = 1000
SEED = 0
PILOT_IDS = set(ASSAYS.values())
MATRIX = substitution_matrices.load("BLOSUM62")

PROTOCOL = {
    "release": RELEASE,
    "reference_md5": REFERENCE_MD5,
    "archive_md5": ARCHIVE_MD5,
    "selection": "Human or other eukaryotic direct abundance, folding stability, or native fluorescent protein readout",
    "excluded_pilot_assays": sorted(PILOT_IDS),
    "maximum_target_length": MAX_LENGTH,
    "family_definition": "Connected components of shared UniProt IDs or local BLOSUM62 alignment matches",
    "minimum_aligned_pair_identity": MIN_IDENTITY,
    "minimum_shorter_sequence_coverage": MIN_SHORTER_COVERAGE,
    "minimum_labelled_singles_per_residue": MIN_SUBSTITUTIONS,
    "minimum_residues_per_assay": MIN_RESIDUES,
    "minimum_residues_per_class_per_assay": MIN_CLASS_RESIDUES,
    "sensitivity_label": "ProteinGym bin 0 in at least half of measured single substitutions at the residue",
    "primary_predictor": f"Negative masked-prediction entropy from {MODEL_ID} at {MODEL_REVISION}",
    "independent_baseline": "Negative unweighted mean BLOSUM62 of all 19 alternatives to the wild-type residue",
    "primary_endpoint": "Substitution-counted AUROC minus AUROC with equal weight per residue within each class, using identical rows",
    "secondary_endpoint": "One-outcome-per-residue AUROC and its paired difference from within-class equal weighting",
    "assay_uncertainty": "Paired percentile bootstrap over residues",
    "cross_assay_summary": "Average assay shifts within each sequence family and display each equally weighted family",
    "bootstrap_draws": BOOTSTRAPS,
    "random_seed": SEED,
}


def verify_md5(path, expected):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "md5").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}: expected {expected}, got {digest}")


def selection_reason(record):
    if record.DMS_id in PILOT_IDS:
        return "pilot", "Pilot assay"
    seq = record.target_seq
    if not 1 <= len(seq) <= MAX_LENGTH or set(seq) - set(AAS):
        return "", "Target length or alphabet outside the protocol"
    if record.taxon not in {"Human", "Eukaryote"}:
        return "", "Outside the eukaryotic cohort"
    assay = str(record.selection_assay).lower()
    description = f"{assay} {record.selection_type}".lower()
    if record.coarse_selection_type == "Stability" and "display proteolysis" in description:
        return "Folding stability", ""
    if (record.coarse_selection_type == "Expression"
            and re.search(r"abundance|expression|surface trafficking", description)
            and "drug sensitivity" not in description):
        return "Protein abundance", ""
    if "fluorescent protein" in str(record.molecule_name).lower() and assay == "fluorescence":
        return "Native fluorescence", ""
    return "", "Readout outside the protocol"


def family_groups(records):
    aligner = PairwiseAligner(mode="local", substitution_matrix=MATRIX, open_gap_score=-11, extend_gap_score=-1)
    groups = {row.DMS_id: {row.DMS_id} for row in records}
    for i, a in enumerate(records):
        for b in records[:i]:
            if groups[a.DMS_id] is groups[b.DMS_id]:
                continue
            same_id = bool(a.UniProt_ID and a.UniProt_ID == b.UniProt_ID)
            if not same_id:
                alignments = aligner.align(a.target_seq, b.target_seq)
                if alignments.score <= 0:
                    continue
                counts = alignments[0].counts()
                pairs = counts.identities + counts.mismatches
                if (pairs < MIN_SHORTER_COVERAGE * min(len(a.target_seq), len(b.target_seq))
                        or counts.identities < MIN_IDENTITY * pairs):
                    continue
            merged = groups[a.DMS_id] | groups[b.DMS_id]
            for assay_id in merged:
                groups[assay_id] = merged
    return {assay_id: min(group) for assay_id, group in groups.items()}


def screen(metadata, archive):
    records = list(metadata.sort_values("DMS_id").itertuples(index=False))
    decisions = {row.DMS_id: selection_reason(row) for row in records}
    clustered = [row for row in records if decisions[row.DMS_id][0]]
    families = family_groups(clustered)
    pilot_families = {families[assay_id] for assay_id in PILOT_IDS}
    csv_members = {}
    if archive is not None:
        for member in archive.namelist():
            if member.endswith(".csv"):
                name = Path(member).name
                if name in csv_members:
                    raise ValueError(f"Duplicate assay table in release archive: {name}")
                csv_members[name] = member
    report, eligible = [], {}
    for row in records:
        assay_id = row.DMS_id
        category, reason = decisions[assay_id]
        family = families.get(assay_id, "")
        n_residues = pos_sub = neg_sub = positive = negative = n_pos_class = n_neg_class = None
        if not reason and family in pilot_families:
            reason = "Sequence family overlaps a pilot assay"
        if not reason and archive is None:
            reason = "Awaiting pinned assay archive"
        if not reason:
            filename = Path(row.DMS_filename).name
            if filename not in csv_members:
                raise ValueError(f"Pinned archive is missing {filename}")
            try:
                with archive.open(csv_members[filename]) as source:
                    positions, counts = assay_counts(assay_id, row.target_seq, source)
            except ValueError as err:
                reason = f"Assay validation failed: {err}"
            else:
                pos, neg = counts.T
                n_residues = len(positions)
                n_pos_class, n_neg_class = int((pos > 0).sum()), int((neg > 0).sum())
                positive = int((pos >= neg).sum())
                negative = n_residues - positive
                pos_sub, neg_sub = int(pos.sum()), int(neg.sum())
                if n_residues < MIN_RESIDUES:
                    reason = "Too few residues with sufficient single substitutions"
                elif min(n_pos_class, n_neg_class, positive, negative) < MIN_CLASS_RESIDUES:
                    reason = "Too few residues in at least one outcome class"
                else:
                    eligible[assay_id] = (row, positions, counts)
        report.append({
            "assay_id": assay_id, "assay_category": category, "uniprot_id": row.UniProt_ID,
            "family": family, "target_length": len(row.target_seq),
            "status": "eligible" if not reason else "pending" if reason.startswith("Awaiting") else "excluded",
            "reason": reason, "eligible_residues": n_residues,
            "positive_substitutions": pos_sub, "negative_substitutions": neg_sub,
            "residues_with_positive_substitutions": n_pos_class,
            "residues_with_negative_substitutions": n_neg_class,
            "positive_residues": positive, "negative_residues": negative,
        })
    return pd.DataFrame(report), eligible


def evaluate(eligible, report, out_dir, model_path):
    rng_seed = np.random.SeedSequence(SEED).spawn(len(eligible))
    cache = out_dir / "logprobs"
    if model_path is not None:
        if model_path.name != MODEL_REVISION:
            raise ValueError(f"Expected local model snapshot {MODEL_REVISION}")
        cache.mkdir(exist_ok=True)
    baseline = {wt: -np.mean([MATRIX[wt, alt] for alt in AAS if alt != wt]) for wt in AAS}
    tokenizer = model = None
    rows = []
    metadata = report.set_index("assay_id")
    for (assay_id, (record, positions, counts)), seed in zip(eligible.items(), rng_seed):
        sequence = record.target_seq
        wt_score = np.array([baseline[sequence[pos]] for pos in positions])
        scores = {"blosum62_wild_type": wt_score}
        path = cache / f"{assay_id}.npy"
        if model_path is not None:
            if not path.is_file():
                if tokenizer is None:
                    tokenizer, model = load_model(str(model_path))
                logprobs = scan_logprobs(tokenizer, model, sequence)
                temp_path = path.with_suffix(".tmp")
                with temp_path.open("wb") as file:
                    np.save(file, logprobs)
                os.replace(temp_path, path)
            logprobs = np.load(path)
            if logprobs.shape != (len(sequence), len(AAS)) or not np.isfinite(logprobs).all():
                raise ValueError(f"Invalid cached log-probabilities for {assay_id}")
            scores["esmc_300m_entropy"] = -entropy_from_logprobs(logprobs)[positions]
        for predictor, position_scores in scores.items():
            kernel = ranking_kernel(position_scores)
            for result in estimate(assay_id, counts, kernel, np.random.default_rng(seed), BOOTSTRAPS):
                rows.append({
                    "assay_id": assay_id, "assay_category": metadata.at[assay_id, "assay_category"],
                    "family": metadata.at[assay_id, "family"], "predictor": predictor, **result,
                })
        print(f"Evaluated {assay_id} ({len(rows)} result rows)", flush=True)
        table = pd.DataFrame(rows).drop(columns="assay")
        file_name = "benchmark_estimates.csv" if model_path is not None else "blosum62_estimates.csv"
        table.to_csv(out_dir / file_name, index=False)
        shifts = table[table["method"] == "counting_shift"]
        families = (shifts.groupby(["predictor", "family"], as_index=False)
                    .agg(assays=("assay_id", "size"), mean_counting_shift=("estimate", "mean")))
        families.to_csv(out_dir / ("family_shifts.csv" if model_path is not None
                                    else "blosum62_family_shifts.csv"), index=False)
    save_figure(table, report, out_dir, model_path is None)


def save_figure(estimates, report, out_dir, baseline_only):
    predictors = {"blosum62_wild_type": ("Wild-type BLOSUM62", "#a95425")}
    if not baseline_only:
        predictors["esmc_300m_entropy"] = ("ESM Cambrian 300M entropy", "#136c6b")
    shifts = estimates[estimates["method"] == "counting_shift"]
    ordered = report.loc[report["status"] == "eligible"].sort_values(["assay_category", "family", "assay_id"])
    names = ordered["assay_id"].tolist()
    fig, ax = plt.subplots(figsize=(9, max(5, .27 * len(names) + 1.8)), layout="constrained")
    y = np.arange(len(names))
    offsets = [0] if baseline_only else [-.16, .16]
    for offset, (key, (label, color)) in zip(offsets, predictors.items()):
        rows = shifts[shifts["predictor"] == key].set_index("assay_id").reindex(names)
        if rows["estimate"].isna().any():
            raise ValueError(f"Missing held-out estimates for {key}")
        ax.hlines(y + offset, rows["ci_low"], rows["ci_high"], color=color, alpha=.75, linewidth=1.1)
        ax.scatter(rows["estimate"], y + offset, color=color, s=15, label=label, zorder=3)
    previous = None
    for index, category in enumerate(ordered["assay_category"]):
        if previous is not None and category != previous:
            ax.axhline(index - .5, color=".8", linewidth=.8)
        if category != previous:
            ax.text(1.01, index, category, transform=ax.get_yaxis_transform(), va="center", fontsize=8)
        previous = category
    ax.axvline(0, color=".45", linestyle="--", linewidth=1)
    ax.set(yticks=y, yticklabels=names,
           xlabel="Substitution-counted AUROC minus equal-residue-weighted AUROC")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.045), ncol=2, frameon=False)
    ax.set_title("The effect of substitution counting on held-out ProteinGym assays", loc="left")
    fig.suptitle("Point estimates and paired 95% residue-bootstrap intervals", fontsize=9)
    figure = out_dir / ("blosum62_counting_shifts.pdf" if baseline_only else "benchmark_counting_shifts.pdf")
    fig.savefig(figure)
    fig.savefig(figure.with_suffix(".png"), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA / "proteingym" / "proteingym_v1_3_substitutions.zip")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "evaluation_unit_benchmark")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--model-snapshot", type=Path)
    mode.add_argument("--plot-complete", action="store_true")
    args = parser.parse_args()
    reference = DATA / "DMS_substitutions.csv"
    verify_md5(reference, REFERENCE_MD5)
    metadata = pd.read_csv(reference, keep_default_na=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2) + "\n", encoding="utf-8")
    if args.archive.is_file():
        verify_md5(args.archive, ARCHIVE_MD5)
        with ZipFile(args.archive) as archive:
            report, eligible = screen(metadata, archive)
    else:
        report, eligible = screen(metadata, None)
    report.to_csv(args.out_dir / "eligibility.csv", index=False)
    print(report.groupby(["status", "assay_category"]).size().to_string(), flush=True)
    if args.baseline or args.model_snapshot is not None:
        if not eligible:
            parser.error("evaluation requires the verified ProteinGym v1.3 assay archive and eligible assays")
        evaluate(eligible, report, args.out_dir, args.model_snapshot)
    if args.plot_complete:
        estimates = pd.read_csv(args.out_dir / "benchmark_estimates.csv")
        save_figure(estimates, report, args.out_dir, baseline_only=False)


if __name__ == "__main__":
    main()
