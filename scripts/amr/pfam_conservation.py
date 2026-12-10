"""PHASE 2.2: the alignment-conservation baseline.

A reviewer's first question about any protein language model result is whether a plain
multiple sequence alignment does the same job. This computes that baseline from the Pfam
full alignment of the class A beta-lactamase family, offline and reproducibly.

  PF13354  "Beta-lactamase enzyme family", confirmed from the InterPro API for P62593,
           not taken from memory. Covers TEM-1 residues 33-286.

Two scores, deliberately mirroring our two model readouts:

  pfam_logodds  log f(mutant) - log f(wild type) in that alignment column.
                The alignment analogue of our masked-marginal log-ratio.
  pfam_entropy  Shannon entropy of the column. The analogue of our model entropy.

Sequences are weighted by the Henikoff position-based scheme, because Pfam alignments are
heavily redundant and unweighted frequencies would simply count whichever organisms happen
to have been sequenced most.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\pfam_conservation.py
"""
import gzip
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import AMR, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS
from src.score import AAS

OUT = RESULTS / "amr"
PFAM = "PF13354"
ALIGN_URL = f"https://www.ebi.ac.uk/interpro/api/entry/pfam/{PFAM}/?annotation=alignment:full"
PSEUDOCOUNT = 1e-3
DOMAIN_START = 33          # first TEM-1 residue covered by the Pfam domain (from InterPro)


def load_alignment() -> dict[str, str]:
    path = AMR / f"{PFAM.lower()}_full.gz"
    if not path.exists():
        AMR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ALIGN_URL, timeout=300) as r:
            path.write_bytes(r.read())
    rows: dict[str, str] = {}
    for line in gzip.open(path, "rt", errors="replace"):
        line = line.rstrip("\n")
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            rows[parts[0]] = rows.get(parts[0], "") + parts[1]
    return rows


def henikoff_weights(mat: np.ndarray) -> np.ndarray:
    """Position-based sequence weights (Henikoff & Henikoff). Down-weights redundancy."""
    n, L = mat.shape
    w = np.zeros(n)
    for c in range(L):
        col = mat[:, c]
        vals, counts = np.unique(col, return_counts=True)
        keep = vals != 0                      # 0 encodes a gap
        if keep.sum() < 2:
            continue
        r = keep.sum()
        lookup = np.zeros(max(vals.max() + 1, 1))
        lookup[vals[keep]] = 1.0 / (r * counts[keep])
        contrib = np.where(col != 0, lookup[np.clip(col, 0, len(lookup) - 1)], 0.0)
        w += contrib
    return w / w.sum() * n


def main():
    seq = tem1_sequence()
    rows = load_alignment()
    width = len(next(iter(rows.values())))
    print(f"{PFAM}: {len(rows):,} sequences, {width:,} alignment positions")

    # Pfam marks insert positions with lowercase letters and '.'; keep only match columns.
    sample = np.array([list(v) for v in list(rows.values())[:2000]])
    is_insert = np.array([np.any(np.char.islower(sample[:, c])) or np.any(sample[:, c] == ".")
                          for c in range(width)])
    match_cols = np.flatnonzero(~is_insert)
    print(f"  {len(match_cols):,} match columns (insert columns dropped)")

    keys = list(rows)
    aligned = np.array([[rows[k][c] for c in match_cols] for k in keys])
    aligned = np.char.upper(aligned)

    # locate TEM-1: the Pfam alignment holds it under another accession
    domain = seq[DOMAIN_START - 1:]
    ungapped = {k: "".join(ch for ch in row if ch != "-") for k, row in zip(keys, aligned)}
    al = Align.PairwiseAligner(scoring="blastp", mode="global")
    cand = [k for k, u in ungapped.items() if 230 <= len(u) <= 275]
    best = max(cand, key=lambda k: al.score(domain, ungapped[k]))
    a = al.align(domain, ungapped[best])[0]
    ident = sum(x == y and x != "-" for x, y in zip(a[0], a[1])) / len(domain)
    print(f"  TEM-1 located as {best}: {100 * ident:.1f}% identical over {len(domain)} residues")
    assert ident > 0.95, "no near-identical row; the column mapping cannot be trusted"

    # map TEM-1 sequence positions -> match columns, through that row
    row = aligned[keys.index(best)]
    row_pos_to_col = [c for c, ch in enumerate(row) if ch != "-"]
    seq_pos_to_col = {}
    ri = si = 0
    for x, y in zip(a[0], a[1]):
        if x != "-" and y != "-":
            seq_pos_to_col[DOMAIN_START + si] = row_pos_to_col[ri]
        si += x != "-"
        ri += y != "-"
    print(f"  mapped {len(seq_pos_to_col)} of {len(seq)} TEM-1 residues onto alignment columns")

    # weighted amino acid frequencies per column
    code = {aa: i + 1 for i, aa in enumerate(AAS)}
    mat = np.zeros(aligned.shape, dtype=np.int8)
    for aa, i in code.items():
        mat[aligned == aa] = i
    print("  computing Henikoff sequence weights...")
    w = henikoff_weights(mat)
    freqs = np.zeros((aligned.shape[1], 20))
    for i in range(20):
        freqs[:, i] = ((mat == i + 1) * w[:, None]).sum(axis=0)
    gap_frac = ((mat == 0) * w[:, None]).sum(axis=0) / w.sum()
    totals = freqs.sum(axis=1, keepdims=True)
    probs = np.divide(freqs, totals, out=np.full_like(freqs, 1 / 20), where=totals > 0)
    col_entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)

    # score every substitution
    recs = []
    for pos in range(1, len(seq) + 1):
        col = seq_pos_to_col.get(pos)
        for aa in AAS:
            if aa == seq[pos - 1]:
                continue
            if col is None:
                lo, ent, gap = np.nan, np.nan, np.nan
            else:
                p = probs[col]
                lo = float(np.log(p[AAS.index(aa)] + PSEUDOCOUNT)
                           - np.log(p[AAS.index(seq[pos - 1])] + PSEUDOCOUNT))
                ent, gap = float(col_entropy[col]), float(gap_frac[col])
            recs.append({"mutation": f"{seq[pos-1]}{pos}{aa}", "seq_pos": pos, "mut_aa": aa,
                         "pfam_logodds": lo, "pfam_entropy": ent, "pfam_gap_fraction": gap})
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "pfam_conservation.csv", index=False)

    covered = df.pfam_logodds.notna()
    print(f"\nscored {covered.sum():,} of {len(df):,} substitutions "
          f"({len(seq) - len(seq_pos_to_col)} residues fall outside the Pfam domain)")
    print(f"  column entropy: median {np.nanmedian(df.pfam_entropy):.3f} nats "
          f"(model's own: 1.24)")
    print(f"  mean gap fraction in mapped columns: {np.nanmean(df.pfam_gap_fraction):.3f}")
    print(f"saved {OUT / 'pfam_conservation.csv'}")


if __name__ == "__main__":
    main()
