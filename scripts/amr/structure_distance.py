r"""PHASE 2b, TASK 3: proximity to the catalytic serine as a predictor.

Sequence position scored 0.593 on resistance, which means resistance substitutions are
positionally clustered. The three-dimensional version of that confound is proximity to the
active site: substitutions that change substrate specificity plausibly sit near the catalytic
machinery, and any predictor that tracks burial or active-site proximity would collect the
same free credit.

This computes, for every TEM-1 residue, the alpha-carbon distance to the alpha carbon of the
catalytic serine (Ambler 70) in 1BTL, and emits it as a predictor on the same footing as the
others. Orientation is fixed in advance on biological grounds: CLOSER to the active site is
scored as more resistance-like, so the predictor is the negated distance. If the true
relationship is the opposite, the area under the curve will come out below 0.5 and say so.

1BTL is numbered in Ambler convention, which is why Gate A's mapping is reused rather than
re-derived. Residues absent from the crystal are reported, not quietly dropped.

Usage: .\.venv\Scripts\python.exe scripts\amr\structure_distance.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import AMR, LANDMARKS, THREE_TO_ONE, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS
from src.score import AAS

OUT = RESULTS / "amr"
PDB = AMR / "1btl.pdb"
CATALYTIC = 70          # Ambler number of the catalytic serine


def ca_coords(pdb_path: Path, chain: str = "A") -> dict[int, np.ndarray]:
    """Ambler number -> alpha-carbon coordinate, first alternate conformation only."""
    out: dict[int, np.ndarray] = {}
    for line in pdb_path.read_text().splitlines():
        if not (line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain):
            continue
        if line[16] not in (" ", "A"):
            continue
        resnum = int(line[22:26])
        if resnum in out:                       # keep the first occurrence
            continue
        aa = THREE_TO_ONE.get(line[17:20])
        if aa is None:
            continue
        out[resnum] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def main():
    seq = tem1_sequence()
    coords = ca_coords(PDB)
    print(f"1BTL chain A: {len(coords)} alpha carbons, "
          f"Ambler {min(coords)}-{max(coords)}")

    assert CATALYTIC in coords, "the catalytic serine is missing from the structure"
    ser70 = coords[CATALYTIC]

    # Gate A discipline: re-assert the landmarks against the structure before trusting it.
    struct_aa = {}
    for line in PDB.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
            struct_aa.setdefault(int(line[22:26]), THREE_TO_ONE.get(line[17:20]))
    for amb, expect in LANDMARKS.items():
        got = struct_aa.get(amb)
        assert got == expect, f"landmark {amb}: structure has {got}, expected {expect}"
    print(f"  all {len(LANDMARKS)} class A landmarks confirmed in the structure")

    # Positions 1-23 are the signal peptide: cleaved off, absent from the crystal, and
    # outside Ambler numbering altogether. They get no distance rather than a wrong one.
    rows, missing, no_ambler = [], [], []
    for pos in range(1, len(seq) + 1):
        try:
            amb = seq_to_ambler(pos)
        except ValueError:
            no_ambler.append(pos)
            rows.append({"seq_pos": pos, "ambler_pos": -1, "ca_dist_ser70": np.nan})
            continue
        c = coords.get(amb)
        if c is None:
            missing.append(pos)
            d = np.nan
        else:
            d = float(np.linalg.norm(c - ser70))
        rows.append({"seq_pos": pos, "ambler_pos": amb, "ca_dist_ser70": d})
    dist = pd.DataFrame(rows)
    print(f"  {dist.ca_dist_ser70.notna().sum()} of {len(seq)} residues have coordinates")
    print(f"    {len(no_ambler)} outside Ambler numbering (signal peptide, positions "
          f"{min(no_ambler)}-{max(no_ambler)})" if no_ambler else "")
    print(f"    {len(missing)} in the mature protein but absent from the crystal: "
          f"{missing if len(missing) <= 30 else str(missing[:30]) + ' ...'}")
    print(f"  distance to Ser70 alpha carbon: "
          f"{np.nanmin(dist.ca_dist_ser70):.1f}-{np.nanmax(dist.ca_dist_ser70):.1f} angstroms, "
          f"median {np.nanmedian(dist.ca_dist_ser70):.1f}")

    recs = []
    dmap = dict(zip(dist.seq_pos, dist.ca_dist_ser70))
    for pos in range(1, len(seq) + 1):
        for aa in AAS:
            if aa == seq[pos - 1]:
                continue
            d = dmap[pos]
            recs.append({"mutation": f"{seq[pos-1]}{pos}{aa}", "seq_pos": pos, "mut_aa": aa,
                         "ca_dist_ser70": d,
                         "active_site_proximity": -d})   # oriented: closer = more resistance-like
    pd.DataFrame(recs).to_csv(OUT / "structure_distance.csv", index=False)
    print(f"saved {OUT / 'structure_distance.csv'}")


if __name__ == "__main__":
    main()
