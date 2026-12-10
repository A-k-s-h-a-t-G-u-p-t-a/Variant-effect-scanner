r"""PHASE 4: build the SHV analysis set.

SHV is the one family besides TEM in the BLDB class A snapshot that has both a
narrow-spectrum baseline and an extended-spectrum set: 135 entries labelled 2b against 45
labelled 2be and 3 labelled 2ber. That contrast is what makes a resistance-versus-other
comparison possible, and its absence is why CTX-M could not be used.

Mutations are DERIVED by comparing each variant's sequence with SHV-1, never scraped, and
are then mapped to Ambler numbers through the mapping Gate A derived from 1SHV. The gate
is re-asserted here rather than trusted, so this script cannot run against a stale or
failed gate.

Labels, following the TEM study:
  resistance   substitutions appearing in any 2be or 2ber variant (extended spectrum)
  other        every other possible single substitution at a non-resistance residue

There is no deep mutational scan for SHV, so no neutral/loss-of-function labels from
measured fitness exist. The comparison is resistance against everything else, and the
replication is of the unit-of-analysis artefact, which needs no assay.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_shv_data.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.amr import AMR
from src.evaluate import RESULTS
from fetch_variants import fetch_bldb_table

OUT = RESULTS / "amr"
RESISTANCE_PHENOTYPES = {"2be", "2ber"}


def read_fasta(path: Path) -> dict[str, str]:
    out = {}
    for block in path.read_text(encoding="utf-8").split(">")[1:]:
        head, *body = block.splitlines()
        out[head.split()[0].split(".")[0]] = "".join(b.strip() for b in body)
    return out


def main():
    gate = json.loads((OUT / "gate_a_shv.json").read_text())
    assert gate["passed"], "Gate A for SHV has not passed; nothing downstream may run"
    assert gate["landmarks_ok"] and gate["external_ok"]
    amb = {int(k): int(v) for k, v in gate["seq_to_ambler"].items()}
    print(f"Gate A re-asserted: {len(amb)} residues mapped, "
          f"Ambler {min(amb.values())}-{max(amb.values())}, "
          f"absent {gate['ambler_numbers_absent']}")

    table = fetch_bldb_table()
    fam = table[table["Protein name"].astype(str).str.match(r"SHV-\d+$")].copy()
    fam["variant"] = fam["Protein name"].astype(str)
    fam["accession"] = fam["GenPeptID"].astype(str).str.strip()
    ph = fam["Phenotype"].astype(str).str.strip()
    fam["phenotype_uncertain"] = ph.str.startswith("?")
    fam["phenotype"] = ph.str.lstrip("?").replace("nan", "").fillna("").astype(str)
    seqs = read_fasta(AMR / "shv_sequences.fasta")
    ref = seqs[gate["reference_accession"]]
    print(f"{len(fam)} SHV entries; reference SHV-1 = {gate['reference_accession']}, "
          f"{len(ref)} residues")
    print("  phenotypes:", dict(fam.phenotype.value_counts().head(8)))

    rows, skipped = [], {"no sequence": 0, "length differs": 0, "identical to reference": 0}
    for r in fam.itertuples():
        s = seqs.get(r.accession, "")
        if not s:
            skipped["no sequence"] += 1
            continue
        if len(s) != len(ref):
            # indel-bearing variants cannot be described by substitutions against SHV-1
            skipped["length differs"] += 1
            continue
        diffs = [(a, i, b) for i, (a, b) in enumerate(zip(ref, s), start=1) if a != b]
        if not diffs:
            skipped["identical to reference"] += 1
            continue
        for a, i, b in diffs:
            rows.append({"variant": r.variant, "accession": r.accession,
                         "phenotype": r.phenotype,
                         "phenotype_uncertain": bool(r.phenotype_uncertain),
                         "wt_aa": a, "seq_pos": i, "mut_aa": b,
                         "ambler_pos": amb.get(i),
                         "mutation": f"{a}{amb[i]}{b}" if i in amb else None,
                         "is_resistance_variant": r.phenotype in RESISTANCE_PHENOTYPES})
    d = pd.DataFrame(rows)
    print(f"  {len(d):,} variant-substitution rows from "
          f"{d.variant.nunique()} variants; skipped {skipped}")

    unmapped = int(d.ambler_pos.isna().sum())
    if unmapped:
        print(f"  {unmapped} rows fall outside the Gate A mapping (signal peptide or "
              f"unresolved residues) and are dropped")
        d = d[d.ambler_pos.notna()].copy()
    d["ambler_pos"] = d.ambler_pos.astype(int)

    # one row per distinct substitution, carrying how it is evidenced
    g = d.groupby(["wt_aa", "seq_pos", "mut_aa", "ambler_pos", "mutation"], as_index=False)
    subs = g.agg(n_variants=("variant", "nunique"),
                 variants=("variant", lambda s: ",".join(sorted(set(s))[:6])),
                 phenotypes=("phenotype", lambda s: ",".join(sorted({str(x) for x in s if isinstance(x, str) and x}))),
                 is_resistance=("is_resistance_variant", "any"))
    subs["standalone"] = [
        any(len(d[d.variant == v]) == 1 for v in str(row.variants).split(","))
        for row in subs.itertuples()]
    subs = subs.sort_values("seq_pos").reset_index(drop=True)

    res = subs[subs.is_resistance]
    print(f"\n{len(subs)} distinct substitutions, of which {len(res)} are resistance "
          f"(from 2be/2ber variants)")
    print(f"  resistance substitutions sit at {res.seq_pos.nunique()} residues")
    print(f"  substitutions per resistance residue: "
          f"{len(res) / max(res.seq_pos.nunique(), 1):.2f}")
    print(f"  standalone-evidenced resistance substitutions: {int(res.standalone.sum())}")
    top = res.groupby("mutation").n_variants.max().sort_values(ascending=False).head(8)
    print(f"  most widely catalogued: {dict(top)}")

    subs.to_csv(OUT / "phase4_shv_substitutions.csv", index=False)
    meta = {
        "family": "SHV", "reference": "SHV-1",
        "reference_accession": gate["reference_accession"],
        "reference_length": len(ref),
        "mapped_residues": len(amb),
        "mature_range_seq": [int(min(amb)), int(max(amb))],
        "n_entries": int(len(fam)),
        "skipped": skipped,
        "n_distinct_substitutions": int(len(subs)),
        "n_resistance_substitutions": int(len(res)),
        "n_resistance_positions": int(res.seq_pos.nunique()),
        "substitutions_per_resistance_position": float(
            len(res) / max(res.seq_pos.nunique(), 1)),
        "resistance_positions": sorted(int(p) for p in res.seq_pos.unique()),
        "phenotype_counts": {k: int(v) for k, v in fam.phenotype.value_counts().items()},
    }
    (OUT / "phase4_shv_data.json").write_text(json.dumps(meta, indent=2))
    print(f"\nsaved {OUT / 'phase4_shv_substitutions.csv'} and "
          f"{OUT / 'phase4_shv_data.json'}")


if __name__ == "__main__":
    main()
