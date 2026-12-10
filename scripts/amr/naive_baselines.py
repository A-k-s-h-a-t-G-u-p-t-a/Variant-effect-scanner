"""PHASE 2.4: cheap baselines that establish what "no information" looks like.

None of these knows anything about this protein. They exist so that every learned score in
the comparison table has a floor to be measured against, and so that a predictor that only
captures amino acid chemistry cannot be mistaken for one that captures biology.

  blosum62        the standard substitution matrix score for wild type -> mutant
  charge_change   |formal charge change| at pH 7
  hydropathy      |Kyte-Doolittle hydropathy change|
  volume_change   |side-chain volume change|, cubic angstroms
  relative_pos    how far along the sequence the position sits -- should be pure noise,
                  and is included as a check that the evaluation harness is not inventing
                  signal where none exists

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\naive_baselines.py
"""
import sys
from pathlib import Path

import pandas as pd
from Bio.Align import substitution_matrices

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import tem1_sequence
from src.evaluate import RESULTS
from src.score import AAS

OUT = RESULTS / "amr"

# Kyte & Doolittle hydropathy
HYDROPATHY = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
              "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
              "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
# formal charge at pH 7; histidine is partially protonated, hence 0.1
CHARGE = {aa: 0.0 for aa in AAS} | {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
# side-chain volumes, cubic angstroms (Zamyatnin)
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
          "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
          "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}


def main():
    seq = tem1_sequence()
    blosum = substitution_matrices.load("BLOSUM62")
    recs = []
    for pos in range(1, len(seq) + 1):
        wt = seq[pos - 1]
        for aa in AAS:
            if aa == wt:
                continue
            recs.append({
                "mutation": f"{wt}{pos}{aa}", "seq_pos": pos, "mut_aa": aa,
                "blosum62": float(blosum[wt, aa]),
                "charge_change": abs(CHARGE[aa] - CHARGE[wt]),
                "hydropathy": abs(HYDROPATHY[aa] - HYDROPATHY[wt]),
                "volume_change": abs(VOLUME[aa] - VOLUME[wt]),
                "relative_pos": pos / len(seq),
            })
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "naive_baselines.csv", index=False)
    print(f"{len(df):,} substitutions scored by {len(df.columns) - 3} naive predictors")
    print(df[["blosum62", "charge_change", "hydropathy", "volume_change"]]
          .describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
    print(f"\nsaved {OUT / 'naive_baselines.csv'}")


if __name__ == "__main__":
    main()
