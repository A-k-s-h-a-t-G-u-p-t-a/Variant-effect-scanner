"""PHASE A: build the raw TEM variant table from public surveillance catalogues.

Sources
  BLDB (bldb.eu)  -- the Beta-Lactamase DataBase class A table: variant name, GenPept
                     accession, Bush-Jacoby phenotype class, functional notes.
  NCBI protein    -- the actual amino acid sequence behind each GenPept accession.

Mutation lists are DERIVED by comparing each variant's sequence with TEM-1, not scraped
from free text, so they cannot be corrupted by formatting quirks and are reproducible.
Positions are reported in BOTH conventions; the Ambler numbers come from the mapping
that Gate A verified against the 1BTL structure.

Run scripts/amr/verify_numbering.py first. Output: data/amr/tem_variants_raw.csv

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\fetch_variants.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import AMR, seq_to_ambler, tem1_sequence

BLDB_URL = "http://bldb.eu/BLDB.php?prot=A"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL = "variant-effect-scanner"          # NCBI asks callers to identify their software
BATCH = 100
REFERENCE = "TEM-1"

# Bush-Jacoby functional groups, as BLDB records them, mapped to the classes we analyse.
PHENOTYPE_CLASS = {
    "2b": "narrow_spectrum",     # penicillinase, the TEM-1-like baseline
    "2be": "esbl",               # extended spectrum: also hydrolyses newer cephalosporins
    "2br": "irt",                # inhibitor resistant
    "2ber": "esbl_irt",          # both
}


def fetch_bldb_table() -> pd.DataFrame:
    """The whole class A catalogue, cached. Shared by the TEM pipeline and Phase 4."""
    path = AMR / "bldb_classA.html"
    if not path.exists():
        AMR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BLDB_URL, timeout=120) as r:
            path.write_bytes(r.read())
    return max(pd.read_html(path), key=len)


def fetch_bldb() -> pd.DataFrame:
    table = fetch_bldb_table()
    tem = table[table["Protein name"].astype(str).str.match(r"TEM-\d+$")].copy()
    tem["variant"] = tem["Protein name"].astype(str)
    tem["accession"] = tem["GenPeptID"].astype(str).str.strip()
    tem["phenotype_raw"] = tem["Phenotype"].astype(str).str.strip()
    tem["functional_info"] = tem["Functional information"].astype(str).str.strip()
    # "?2be" means the curators flag the assignment as uncertain; keep the flag, not the guess.
    tem["phenotype_uncertain"] = tem["phenotype_raw"].str.startswith("?")
    tem["phenotype"] = tem["phenotype_raw"].str.lstrip("?")
    tem["variant_class"] = tem["phenotype"].map(PHENOTYPE_CLASS).fillna("unknown")
    tem["tem_number"] = tem["variant"].str.extract(r"TEM-(\d+)").astype(int)
    return tem.sort_values("tem_number").reset_index(drop=True)


def fetch_sequences(accessions: list[str]) -> dict[str, str]:
    """The TEM pipeline's sequence fetch, unchanged; see fetch_family_sequences."""
    return fetch_family_sequences(accessions, AMR / "tem_sequences.fasta",
                                  AMR / "tem_accessions_unavailable.json")


def fetch_family_sequences(accessions: list[str], path, unavailable_path) -> dict[str, str]:
    """GenPept accession -> amino acid sequence, cached as one FASTA file per family.

    Accessions that NCBI does not return (withdrawn, suppressed or protein-free records) are
    recorded so they are not re-requested on every run. Delete the json file to retry them.
    """
    path, unavailable_path = Path(path), Path(unavailable_path)
    seqs: dict[str, str] = {}
    if path.exists():
        for block in path.read_text(encoding="utf-8").split(">")[1:]:
            head, *body = block.splitlines()
            seqs[head.split()[0].split(".")[0]] = "".join(body).strip()
    unavailable = set(json.loads(unavailable_path.read_text())) if unavailable_path.exists() else set()

    wanted = [a for a in accessions if a and a.lower() != "nan"]
    missing = [a for a in wanted if a not in seqs and a not in unavailable]
    for i in range(0, len(missing), BATCH):
        chunk = missing[i:i + BATCH]
        query = urllib.parse.urlencode({"db": "protein", "id": ",".join(chunk),
                                        "rettype": "fasta", "retmode": "text", "tool": TOOL})
        print(f"  NCBI: fetching {len(chunk)} sequences ({i + len(chunk)}/{len(missing)})")
        with urllib.request.urlopen(f"{EFETCH}?{query}", timeout=180) as r:
            raw = r.read()
        # NCBI descriptions are not reliably UTF-8; the sequences themselves are plain ASCII.
        text = raw.decode("utf-8", errors="replace")
        for block in text.split(">")[1:]:
            head, *body = block.splitlines()
            seqs[head.split()[0].split(".")[0]] = "".join(b.strip() for b in body)
        unavailable.update(a for a in chunk if a not in seqs)
        time.sleep(1.0)                    # stay well inside NCBI's rate limit

    with path.open("w", encoding="utf-8") as fh:
        for acc, s in sorted(seqs.items()):
            fh.write(f">{acc}\n{s}\n")
    if unavailable:
        unavailable_path.write_text(json.dumps(sorted(unavailable), indent=1))
        print(f"  {len(unavailable)} accessions unavailable from NCBI (recorded, not retried)")
    return seqs


def derive_mutations(variant_seq: str, reference: str) -> tuple[list[str], str]:
    """Substitutions of variant_seq relative to reference, as Ambler-numbered tokens.

    Returns (mutations, status). Only equal-length sequences are compared position by
    position; anything else is flagged rather than guessed at.
    """
    if not variant_seq:
        return [], "no_sequence"
    if len(variant_seq) != len(reference):
        return [], f"length_{len(variant_seq)}"
    muts, nonstandard = [], False
    for i, (ref_aa, var_aa) in enumerate(zip(reference, variant_seq), start=1):
        if ref_aa == var_aa:
            continue
        if var_aa not in "ACDEFGHIKLMNPQRSTVWY":
            nonstandard = True
            continue
        if i < 24:
            muts.append(f"signal:{ref_aa}{i}{var_aa}")   # signal peptide, not Ambler numbered
        else:
            muts.append(f"{ref_aa}{seq_to_ambler(i)}{var_aa}")
    return muts, ("nonstandard_residue" if nonstandard else "ok")


def main():
    print("BLDB: class A beta-lactamase table")
    tem = fetch_bldb()
    print(f"  {len(tem)} TEM entries\n")

    print("NCBI: variant sequences")
    seqs = fetch_sequences(tem["accession"].tolist())
    print(f"  {len(seqs)} sequences available\n")

    reference = tem1_sequence()
    ref_acc = tem.loc[tem["variant"] == REFERENCE, "accession"].iloc[0]
    ref_seq = seqs.get(ref_acc, "")
    assert ref_seq == reference, (
        f"{REFERENCE} sequence from NCBI ({ref_acc}) does not match UniProt P62593; "
        "the reference frame is wrong, stop here")
    print(f"  {REFERENCE} ({ref_acc}) matches UniProt P62593 exactly: reference frame confirmed\n")

    rows = []
    for r in tem.itertuples():
        seq = seqs.get(r.accession, "")
        muts, status = derive_mutations(seq, reference)
        mature = [m for m in muts if not m.startswith("signal:")]
        rows.append({
            "variant": r.variant, "tem_number": r.tem_number, "accession": r.accession,
            "phenotype": r.phenotype, "phenotype_uncertain": r.phenotype_uncertain,
            "class": r.variant_class, "functional_info": r.functional_info,
            "n_mutations": len(mature), "mutations": ";".join(mature),
            "signal_peptide_changes": ";".join(m for m in muts if m.startswith("signal:")),
            "seq_length": len(seq), "status": status,
        })
    out = pd.DataFrame(rows)
    out.to_csv(AMR / "tem_variants_raw.csv", index=False)

    print("sequence retrieval status:")
    print(out["status"].value_counts().to_string(), "\n")
    print("variants by phenotype class (BLDB Bush-Jacoby group):")
    summary = out.groupby("class").agg(
        variants=("variant", "size"),
        uncertain=("phenotype_uncertain", "sum"),
        usable=("status", lambda s: (s == "ok").sum()),
        single_mutation=("n_mutations", lambda n: (n == 1).sum()),
    )
    print(summary.to_string(), "\n")

    ok = out[out["status"] == "ok"]
    print(f"mutations per variant (usable entries, n={len(ok)}):")
    print(ok["n_mutations"].value_counts().sort_index().to_string())
    print(f"\nsaved {AMR / 'tem_variants_raw.csv'}")


if __name__ == "__main__":
    main()
