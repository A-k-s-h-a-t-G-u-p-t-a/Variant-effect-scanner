r"""PHASE 4, GATE A: derive the Ambler mapping independently for CTX-M and SHV.

The TEM mapping is NOT assumed to transfer, and nothing here is taken from the TEM work
except the method. Each family's mapping is derived from that family's own crystal
structure, which is numbered in the Ambler convention by deposition.

Why this gate blocks everything. In TEM, using the wrong convention still produced a
complete, plausible table in which 95 per cent of rows were silently mislabelled. The
offset is not even constant: it steps three times across TEM because Ambler numbers 239
and 253 do not exist in that scheme. Each family has its own insertions and deletions and
therefore its own step pattern, which has to be measured rather than assumed.

What has to pass, per family:
  1. the structure is the protein we think it is (high identity to the reference sequence)
  2. all eight conserved class A landmarks land on the right amino acid
  3. the offset pattern and any non-existent Ambler numbers are identified explicitly
  4. an external check: well-known variants of the family, whose defining substitutions are
     named in Ambler numbering in the literature, come out with those names when our
     derived mutations are mapped through this function

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_gate.py
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.amr import AMR, LANDMARKS, THREE_TO_ONE
from src.evaluate import RESULTS
from fetch_variants import fetch_bldb_table, fetch_family_sequences

OUT = RESULTS / "amr"
PDB_URL = "https://files.rcsb.org/download/{}.pdb"

FAMILIES = {
    "ctxm": {
        "label": "CTX-M",
        "prefix": "CTX-M",
        # CTX-M is five divergent subfamilies at roughly 70-80 per cent identity. Deriving
        # mutations against one reference across all of them would return phylogeny, not
        # variation, so the largest subfamily is analysed on its own.
        "subfamily": "CTX-M-1-like",
        "reference": "CTX-M-1",
        "pdb": "4HBT",            # CTX-M-15, same subfamily, deposited in Ambler numbering
        "pdb_is": "CTX-M-15",
        # Substitutions whose Ambler names are established in the literature for this family.
        "known": {"CTX-M-15": ["D240G"], "CTX-M-32": ["D240G"]},
    },
    "shv": {
        "label": "SHV",
        "prefix": "SHV",
        "subfamily": None,
        "reference": "SHV-1",
        "pdb": "1SHV",
        "pdb_is": "SHV-1",
        "known": {"SHV-2": ["G238S"], "SHV-5": ["G238S", "E240K"]},
    },
}


def pdb_ca(pdb_id: str) -> list[tuple[int, str]]:
    """(residue number, amino acid) for each alpha carbon of the first protein chain."""
    path = AMR / f"{pdb_id.lower()}.pdb"
    if not path.exists():
        with urllib.request.urlopen(PDB_URL.format(pdb_id), timeout=180) as r:
            path.write_bytes(r.read())
    chain = None
    out, seen = [], set()
    for line in path.read_text(errors="replace").splitlines():
        if not (line.startswith("ATOM") and line[12:16].strip() == "CA"):
            continue
        if line[16] not in (" ", "A"):
            continue
        if chain is None:
            chain = line[21]
        if line[21] != chain:
            continue
        num, icode = int(line[22:26]), line[26].strip()
        aa = THREE_TO_ONE.get(line[17:20])
        if aa is None or (num, icode) in seen:
            continue
        seen.add((num, icode))
        out.append((num, aa, icode))
    return out


def derive_mapping(ref_seq: str, residues: list) -> tuple[dict, dict]:
    """Align the structure onto the reference sequence and read the numbering off it."""
    struct_seq = "".join(a for _, a, _ in residues)
    al = Align.PairwiseAligner(scoring="blastp", mode="global")
    al.target_end_gap_score = al.target_internal_open_gap_score  # keep the N-terminal gap free
    aln = al.align(ref_seq, struct_seq)[0]
    ident = sum(x == y and x != "-" for x, y in zip(aln[0], aln[1]))
    seq_to_amb, si, ri = {}, 0, 0
    for x, y in zip(aln[0], aln[1]):
        if x != "-" and y != "-":
            seq_to_amb[si + 1] = residues[ri]
        si += x != "-"
        ri += y != "-"
    return seq_to_amb, {"identity_over_structure": ident / max(len(struct_seq), 1),
                        "aligned_residues": len(seq_to_amb),
                        "structure_residues": len(struct_seq),
                        "reference_length": len(ref_seq)}


def offset_profile(seq_to_amb: dict) -> tuple[list, list]:
    """Where the sequence-to-Ambler offset changes, and which Ambler numbers are skipped."""
    pos = sorted(seq_to_amb)
    runs, skips = [], []
    cur = None
    for p in pos:
        amb = seq_to_amb[p][0]
        off = amb - p
        if cur is None or off != cur["offset"]:
            cur = {"offset": int(off), "from_seq_pos": int(p), "to_seq_pos": int(p),
                   "from_ambler": int(amb), "to_ambler": int(amb)}
            runs.append(cur)
        else:
            cur["to_seq_pos"], cur["to_ambler"] = int(p), int(amb)
    for a, b in zip(pos, pos[1:]):
        if b - a != 1:
            continue                       # a break in the reference, not in the numbering
        ja, jb = seq_to_amb[a][0], seq_to_amb[b][0]
        if jb - ja > 1:
            skips.extend(range(ja + 1, jb))
    return runs, [int(s) for s in skips]


def gate(key: str, cfg: dict, table: pd.DataFrame) -> dict:
    print("\n" + "=" * 92)
    print(f"GATE A — {cfg['label']}"
          + (f"  (subfamily {cfg['subfamily']})" if cfg["subfamily"] else ""))
    print("=" * 92)

    fam = table[table["Protein name"].astype(str).str.match(
        cfg["prefix"].replace("-", r"\-") + r"-\d+$")].copy()
    if cfg["subfamily"]:
        fam = fam[fam["Subfamily"].astype(str) == cfg["subfamily"]]
    fam["variant"] = fam["Protein name"].astype(str)
    fam["accession"] = fam["GenPeptID"].astype(str).str.strip()
    print(f"{len(fam)} catalogued entries")

    seqs = fetch_family_sequences(fam["accession"].tolist(), AMR / f"{key}_sequences.fasta",
                                  AMR / f"{key}_accessions_unavailable.json")
    ref_row = fam[fam.variant == cfg["reference"]]
    assert len(ref_row) == 1, f"{cfg['reference']} not uniquely present"
    ref_acc = ref_row.accession.iloc[0]
    ref_seq = seqs.get(ref_acc, "")
    assert ref_seq, f"no sequence for {cfg['reference']} ({ref_acc})"
    print(f"reference {cfg['reference']} = {ref_acc}, {len(ref_seq)} residues")

    residues = pdb_ca(cfg["pdb"])
    seq_to_amb, stats = derive_mapping(ref_seq, residues)
    print(f"structure {cfg['pdb']} ({cfg['pdb_is']}): {stats['structure_residues']} alpha carbons, "
          f"{100 * stats['identity_over_structure']:.1f}% identical to {cfg['reference']}")
    print(f"  mapped {stats['aligned_residues']} of {len(ref_seq)} reference residues")

    icodes = sorted({ic for _, _, ic in residues if ic})
    if icodes:
        print(f"  WARNING: structure carries insertion codes {icodes}")

    runs, skips = offset_profile(seq_to_amb)
    print(f"  offset profile ({len(runs)} segment(s)):")
    for r in runs:
        print(f"    sequence {r['from_seq_pos']}-{r['to_seq_pos']}  ->  "
              f"Ambler {r['from_ambler']}-{r['to_ambler']}   offset {r['offset']:+d}")
    print(f"  Ambler numbers absent from this family's scheme: {skips if skips else 'none'}")

    amb_to_aa = {a: aa for _, (a, aa, _) in ((p, seq_to_amb[p]) for p in seq_to_amb)}
    land = {}
    for amb, expect in LANDMARKS.items():
        got = amb_to_aa.get(amb)
        land[amb] = {"expected": expect, "found": got, "ok": got == expect}
        flag = "ok" if got == expect else "MISMATCH"
        print(f"    landmark Ambler {amb:3d}: expected {expect}, found {got}   {flag}")
    all_land = all(v["ok"] for v in land.values())

    # external check: do our derived mutations reproduce the literature's Ambler names?
    amb_of = {p: seq_to_amb[p][0] for p in seq_to_amb}
    checks = []
    for variant, expected in cfg["known"].items():
        row = fam[fam.variant == variant]
        if not len(row):
            checks.append({"variant": variant, "status": "not in this subfamily"})
            continue
        s = seqs.get(row.accession.iloc[0], "")
        if not s or len(s) != len(ref_seq):
            checks.append({"variant": variant, "status": f"length {len(s)} vs {len(ref_seq)}"})
            continue
        derived_seq, derived_amb = [], []
        for i, (a, b) in enumerate(zip(ref_seq, s), start=1):
            if a != b:
                derived_seq.append(f"{a}{i}{b}")
                derived_amb.append(f"{a}{amb_of[i]}{b}" if i in amb_of else f"{a}?{b}")
        hit = all(e in derived_amb for e in expected)
        checks.append({"variant": variant, "expected": expected,
                       "derived_ambler": derived_amb, "derived_sequence": derived_seq,
                       "match": hit})
        print(f"  {variant}: literature {expected} | derived (Ambler) {derived_amb} | "
              f"sequence numbering {derived_seq}   {'MATCH' if hit else 'NO MATCH'}")

    testable = [c for c in checks if "match" in c]
    external_ok = bool(testable) and all(c["match"] for c in testable)
    passed = all_land and external_ok and stats["identity_over_structure"] > 0.90 and not icodes
    print(f"\n  landmarks: {'all 8 correct' if all_land else 'FAILED'}")
    print(f"  external check: {'passed' if external_ok else 'FAILED or untestable'} "
          f"({len(testable)} variant(s) testable)")
    print(f"  GATE A {cfg['label']}: {'PASS' if passed else 'DOES NOT PASS'}")

    return {"family": cfg["label"], "subfamily": cfg["subfamily"],
            "reference": cfg["reference"], "reference_accession": ref_acc,
            "pdb": cfg["pdb"], "pdb_is": cfg["pdb_is"], "n_catalogued": int(len(fam)),
            **stats, "insertion_codes": icodes, "offset_runs": runs,
            "ambler_numbers_absent": skips, "landmarks": land,
            "landmarks_ok": all_land, "external_checks": checks,
            "external_ok": external_ok, "passed": bool(passed),
            "seq_to_ambler": {int(p): int(seq_to_amb[p][0]) for p in seq_to_amb}}


def main():
    table = fetch_bldb_table()
    for key, cfg in FAMILIES.items():
        try:
            res = gate(key, cfg, table)
        except Exception as e:                      # a gate that cannot run has not passed
            res = {"family": cfg["label"], "passed": False, "error": f"{type(e).__name__}: {e}"}
            print(f"  GATE A {cfg['label']}: DOES NOT PASS — {type(e).__name__}: {e}")
        (OUT / f"gate_a_{key}.json").write_text(json.dumps(res, indent=2, default=str))
        print(f"  saved {OUT / f'gate_a_{key}.json'}")


if __name__ == "__main__":
    main()
