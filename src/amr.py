"""TEM beta-lactamase: Ambler numbering and variant-table helpers.

Context: this supports a benchmarking study of where our zero-shot scorer fails. Resistance
mutations extend what an enzyme can do rather than breaking it, so a model trained to ask
"does this mutation break the protein?" is expected to miss them. Everything here reads
public clinical-surveillance catalogues; nothing designs or ranks new variants.

THE NUMBERING TRAP: the literature numbers class A beta-lactamase residues by the Ambler
structural convention, not by position in the sequence. For TEM the two differ by a shift
that CHANGES partway along the protein, because Ambler numbers 239 and 253 are not used.
Getting this wrong corrupts every downstream result silently, exactly like the haemoglobin
E6V/E7V trap. The mapping below was derived from the 1BTL crystal structure (which is
numbered in Ambler) and is re-derived and re-checked by scripts/amr/verify_numbering.py.
"""
from pathlib import Path

import pandas as pd

from src.evaluate import DATA

AMR = DATA / "amr"
TEM1_DMS_ID = "BLAT_ECOLX_Stiffler_2015"
TEM1_ACCESSION = "P62593"
STRUCTURE_PDB = "1BTL"

# Ambler numbers that do not exist in the TEM scheme (derived from 1BTL, not assumed).
AMBLER_SKIPS = (239, 253)
AMBLER_MIN, AMBLER_MAX = 26, 290

# Conserved class A landmarks, used as assertions. Ambler number -> expected amino acid.
LANDMARKS = {
    70: "S",    # catalytic serine, the nucleophile of the SxxK motif
    73: "K",    # the K of SxxK
    130: "S",   # SDN loop
    131: "D",
    132: "N",
    166: "E",   # omega loop general base
    234: "K",   # KSG box
    236: "G",
}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def auc_ci(labels, scores, n_boot: int = 2000, seed: int = 0) -> dict:
    """Area under the curve with a percentile bootstrap interval, resampling within each class.

    Shared by analyze.py and control_dms.py so that swapping the predictor changes the numbers
    and nothing else. `scores` must be oriented so that HIGHER means "more likely positive".
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores, dtype=float)
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    if len(pos) < 3 or len(neg) < 3:
        return dict(auc=float("nan"), lo=float("nan"), hi=float("nan"),
                    n_pos=len(pos), n_neg=len(neg))
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        if labels[i].all() or not labels[i].any():
            continue
        boots.append(roc_auc_score(labels[i], scores[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(auc=float(roc_auc_score(labels, scores)), lo=float(lo), hi=float(hi),
                n_pos=int(len(pos)), n_neg=int(len(neg)))


def tem1_sequence() -> str:
    """The 286-residue TEM-1 precursor (UniProt P62593). Residues 1-23 are the signal
    peptide; the mature enzyme starts at sequence position 24 = Ambler 26."""
    ref = pd.read_csv(DATA / "DMS_substitutions.csv").set_index("DMS_id")
    return ref.loc[TEM1_DMS_ID, "target_seq"]


def ambler_to_seq(ambler: int) -> int:
    """Ambler number -> 1-based position in the P62593 precursor sequence."""
    if ambler in AMBLER_SKIPS:
        raise ValueError(f"Ambler {ambler} does not exist in the TEM numbering scheme")
    if not AMBLER_MIN <= ambler <= AMBLER_MAX:
        raise ValueError(f"Ambler {ambler} outside the TEM range {AMBLER_MIN}-{AMBLER_MAX}")
    return ambler - 2 - sum(1 for s in AMBLER_SKIPS if ambler > s)


def seq_to_ambler(seq_pos: int) -> int:
    """1-based sequence position -> Ambler number. Only the mature protein is numbered."""
    if not 24 <= seq_pos <= 286:
        raise ValueError(f"sequence position {seq_pos} is outside the mature protein (24-286)")
    ambler = seq_pos + 2
    for s in AMBLER_SKIPS:
        if ambler >= s:
            ambler += 1
    return ambler


def parse_structure_residues(pdb_path: Path, chain: str = "A") -> list[tuple[int, str]]:
    """(Ambler number, amino acid) for each alpha carbon in the structure, in order."""
    out = []
    for line in Path(pdb_path).read_text().splitlines():
        if not (line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain):
            continue
        if line[16] not in (" ", "A"):          # keep only the first alternate conformation
            continue
        out.append((int(line[22:26]), THREE_TO_ONE[line[17:20]]))
    return out


def parse_mutation(token: str) -> tuple[str, int, str]:
    """'G238S' -> ('G', 238, 'S'). Raises on anything that is not a simple substitution."""
    token = token.strip().upper()
    if len(token) < 3 or not token[0].isalpha() or not token[-1].isalpha():
        raise ValueError(f"not a substitution: {token!r}")
    wt, mut, pos = token[0], token[-1], token[1:-1]
    if not pos.isdigit():
        raise ValueError(f"not a substitution: {token!r}")
    return wt, int(pos), mut
