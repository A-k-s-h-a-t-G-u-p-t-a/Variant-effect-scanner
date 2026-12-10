"""GATE A: prove the Ambler-to-sequence mapping for TEM-1 before anything else is computed.

Nothing downstream is trustworthy until this passes. The mapping is DERIVED from the 1BTL
crystal structure (numbered in the Ambler convention) and compared against the mapping that
src/amr.py hard-codes, so the constants can never drift away from the primary data.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\verify_numbering.py
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import (AMBLER_MAX, AMBLER_MIN, AMBLER_SKIPS, AMR, LANDMARKS, STRUCTURE_PDB,
                     TEM1_DMS_ID, ambler_to_seq, parse_structure_residues, seq_to_ambler,
                     tem1_sequence)
from src.evaluate import PG_DIR

MATURE_START = 24          # first residue of the mature enzyme, 1-based in the precursor


def structure_path() -> Path:
    AMR.mkdir(parents=True, exist_ok=True)
    path = AMR / f"{STRUCTURE_PDB.lower()}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{STRUCTURE_PDB}.pdb"
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def main():
    seq = tem1_sequence()
    res = parse_structure_residues(structure_path())
    print(f"TEM-1 precursor (P62593): {len(seq)} residues; mature protein starts at {MATURE_START}")
    print(f"{STRUCTURE_PDB}: {len(res)} alpha carbons, numbered {res[0][0]} to {res[-1][0]}\n")

    # --- 1. the structure must be one continuous chain matching the sequence residue for residue
    assert len(res) == len(seq) - MATURE_START + 1, "structure length != mature protein length"
    numbers = [n for n, _ in res]
    assert numbers == sorted(set(numbers)), "structure residue numbers are not strictly increasing"

    # --- 2. derive which Ambler numbers do not exist, rather than assuming them
    derived_skips = tuple(n for n in range(numbers[0], numbers[-1] + 1) if n not in set(numbers))
    print(f"Ambler numbers absent from the structure: {derived_skips}")
    assert derived_skips == AMBLER_SKIPS, f"src/amr.py says {AMBLER_SKIPS}, structure says {derived_skips}"
    assert (numbers[0], numbers[-1]) == (AMBLER_MIN, AMBLER_MAX), "Ambler range disagrees with src/amr.py"

    # --- 3. the hard-coded mapping must reproduce the structure's numbering exactly
    bad_map = [(n, ambler_to_seq(n), MATURE_START + k)
               for k, (n, _) in enumerate(res) if ambler_to_seq(n) != MATURE_START + k]
    assert not bad_map, f"ambler_to_seq disagrees with the structure at {bad_map[:5]}"
    bad_rev = [n for n, _ in res if seq_to_ambler(ambler_to_seq(n)) != n]
    assert not bad_rev, f"seq_to_ambler is not the inverse of ambler_to_seq at {bad_rev[:5]}"
    for s in AMBLER_SKIPS:
        try:
            ambler_to_seq(s)
            raise AssertionError(f"ambler_to_seq({s}) should refuse a non-existent number")
        except ValueError:
            pass
    print("mapping reproduces all 263 structure residue numbers, and inverts cleanly")

    offsets = sorted({(n - (MATURE_START + k)) for k, (n, _) in enumerate(res)})
    for off in offsets:
        span = [n for k, (n, _) in enumerate(res) if n - (MATURE_START + k) == off]
        print(f"  offset +{off}: Ambler {span[0]}-{span[-1]}  (sequence {ambler_to_seq(span[0])}-{ambler_to_seq(span[-1])})")

    # --- 4. landmark residues: the chemistry must land where the literature says it does
    print("\nconserved class A landmarks:")
    for ambler, expected in LANDMARKS.items():
        sp = ambler_to_seq(ambler)
        got = seq[sp - 1]
        print(f"  Ambler {ambler:3d} -> sequence {sp:3d}: {got}  (expect {expected})"
              f"{'' if got == expected else '   <-- MISMATCH'}")
        assert got == expected, f"landmark failed: Ambler {ambler} is {got}, expected {expected}"

    # --- 5. natural polymorphisms between the crystallised allele and the P62593 reference
    diffs = [(n, aa, seq[ambler_to_seq(n) - 1]) for n, aa in res if aa != seq[ambler_to_seq(n) - 1]]
    print(f"\nresidues where {STRUCTURE_PDB} differs from P62593 (natural TEM polymorphisms, not mapping errors):")
    for n, pdb_aa, ref_aa in diffs:
        print(f"  Ambler {n}: structure {pdb_aa}, P62593 {ref_aa}  -> curate as {ref_aa}{n}{pdb_aa}")
    assert len(diffs) <= 3, "too many differences; the alignment is probably shifted"

    # --- 6. ProteinGym uses plain sequence numbering, not Ambler: confirm, don't assume
    import pandas as pd
    df = pd.read_csv(PG_DIR / f"{TEM1_DMS_ID}.csv")
    singles = df[~df["mutant"].str.contains(":")]["mutant"]
    seq_ok = sum(seq[int(m[1:-1]) - 1] == m[0] for m in singles)
    amb_ok = 0
    for m in singles:
        try:
            amb_ok += seq[ambler_to_seq(int(m[1:-1])) - 1] == m[0]
        except ValueError:
            pass
    print(f"\nProteinGym {TEM1_DMS_ID}: {len(singles)} single mutants")
    print(f"  wild-type letter matches under SEQUENCE numbering: {seq_ok}/{len(singles)}")
    print(f"  wild-type letter matches under AMBLER numbering:   {amb_ok}/{len(singles)}")
    assert seq_ok == len(singles), "ProteinGym is not using plain sequence numbering"
    print("  -> ProteinGym positions are sequence positions; convert literature Ambler numbers before use")

    positions = sorted({int(m[1:-1]) for m in singles})
    print(f"  positions covered: sequence {positions[0]}-{positions[-1]} "
          f"= Ambler {seq_to_ambler(positions[0])}-{seq_to_ambler(positions[-1])}")

    print("\nGATE A PASSED")


if __name__ == "__main__":
    main()
