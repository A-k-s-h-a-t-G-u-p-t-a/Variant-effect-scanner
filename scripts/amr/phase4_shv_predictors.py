r"""PHASE 4: every predictor for SHV-1, on the same footing as the TEM set.

Three language models in two readouts each, an alignment baseline in two readouts, four
chemical baselines, sequence index, and distance to the catalytic serine from SHV's own
crystal structure. Semantic change is handled separately because it needs a full forward
pass per mutant.

Each model's token offset is verified against its own tokenizer before scoring, exactly as
in Phase 2. Nothing is inherited from the TEM run except the method.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_shv_predictors.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import Align
from Bio.Align import substitution_matrices

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.amr import AMR, THREE_TO_ONE
from src.evaluate import RESULTS
from src.score import (AAS, TOKEN_OFFSET, entropy_from_logprobs, logratio_from_logprobs,
                       scan_logprobs)
from naive_baselines import CHARGE, HYDROPATHY, VOLUME
from pfam_conservation import PSEUDOCOUNT, henikoff_weights, load_alignment

OUT = RESULTS / "amr"
CATALYTIC_AMBLER = 70

MODELS = [
    ("ESMC-300M", "biohub/ESMC-300M-hf", "esmc300"),
    ("ESMC-600M", "biohub/ESMC-600M-hf", "esmc600"),
    ("ESM-2 650M", "facebook/esm2_t33_650M_UR50D", "esm2"),
]


def read_fasta(path: Path) -> dict[str, str]:
    out = {}
    for block in path.read_text(encoding="utf-8").split(">")[1:]:
        head, *body = block.splitlines()
        out[head.split()[0].split(".")[0]] = "".join(b.strip() for b in body)
    return out


def verify_offset(tok, seq: str) -> int:
    toks = tok.convert_ids_to_tokens(tok(seq, return_tensors="pt")["input_ids"][0])
    offset = next(i for i, t in enumerate(toks) if t == seq[0])
    for p in range(1, len(seq) + 1):
        assert toks[p - 1 + offset] == seq[p - 1], f"offset {offset} fails at residue {p}"
    return offset


def scan(name: str, repo: str, tag: str, seq: str) -> tuple[np.ndarray, np.ndarray]:
    cache = OUT / f"phase4_shv_{tag}_logprobs.npy"
    if cache.exists():
        lp = np.load(cache)
        print(f"  {name}: cached {lp.shape}", flush=True)
    else:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        print(f"  {name}: loading {repo}", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForMaskedLM.from_pretrained(repo, dtype=torch.float32).eval()
        torch.set_num_threads(4)
        off = verify_offset(tok, seq)
        assert off == TOKEN_OFFSET, f"{name} offset {off} != {TOKEN_OFFSET}"
        print(f"    offset verified: {off}; scanning {len(seq)} positions", flush=True)
        lp = scan_logprobs(tok, model, seq,
                           progress=lambda f: print(f"    {100 * f:.0f}%", flush=True))
        np.save(cache, lp)
    return logratio_from_logprobs(lp, seq), entropy_from_logprobs(lp)


def pfam_scores(seq: str) -> tuple[dict, dict]:
    """Henikoff-weighted log-odds and column entropy for SHV-1, from PF13354."""
    rows = load_alignment()
    width = len(next(iter(rows.values())))
    sample = np.array([list(v) for v in list(rows.values())[:2000]])
    is_insert = np.array([np.any(np.char.islower(sample[:, c])) or np.any(sample[:, c] == ".")
                          for c in range(width)])
    match_cols = np.flatnonzero(~is_insert)
    keys = list(rows)
    aligned = np.char.upper(np.array([[rows[k][c] for c in match_cols] for k in keys]))
    ungapped = {k: "".join(ch for ch in row if ch != "-") for k, row in zip(keys, aligned)}

    al = Align.PairwiseAligner(scoring="blastp", mode="global")
    cand = [k for k, u in ungapped.items() if 200 <= len(u) <= 290]
    best = max(cand, key=lambda k: al.score(seq, ungapped[k]))
    a = al.align(seq, ungapped[best])[0]
    ident = sum(x == y and x != "-" for x, y in zip(a[0], a[1])) / len(seq)
    print(f"  Pfam: SHV-1 located as {best}, {100 * ident:.1f}% identical")
    assert ident > 0.80, "no close row for SHV-1; the column mapping cannot be trusted"

    row = aligned[keys.index(best)]
    row_pos_to_col = [c for c, ch in enumerate(row) if ch != "-"]
    seq_to_col, ri, si = {}, 0, 0
    for x, y in zip(a[0], a[1]):
        if x != "-" and y != "-":
            seq_to_col[si + 1] = row_pos_to_col[ri]
        si += x != "-"
        ri += y != "-"

    code = {aa: i + 1 for i, aa in enumerate(AAS)}
    mat = np.zeros(aligned.shape, dtype=np.int8)
    for aa, i in code.items():
        mat[aligned == aa] = i
    w = henikoff_weights(mat)
    freqs = np.zeros((aligned.shape[1], 20))
    for i in range(20):
        freqs[:, i] = ((mat == i + 1) * w[:, None]).sum(axis=0)
    totals = freqs.sum(axis=1, keepdims=True)
    probs = np.divide(freqs, totals, out=np.full_like(freqs, 1 / 20), where=totals > 0)
    col_ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    print(f"  Pfam: mapped {len(seq_to_col)} of {len(seq)} residues")
    return seq_to_col, {"probs": probs, "entropy": col_ent}


def ca_distances(pdb_id: str, amb_of: dict) -> dict:
    """seq_pos -> alpha-carbon distance to the catalytic serine, from this family's structure."""
    path = AMR / f"{pdb_id.lower()}.pdb"
    coords, chain = {}, None
    for line in path.read_text(errors="replace").splitlines():
        if not (line.startswith("ATOM") and line[12:16].strip() == "CA"):
            continue
        if line[16] not in (" ", "A"):
            continue
        if chain is None:
            chain = line[21]
        if line[21] != chain:
            continue
        n = int(line[22:26])
        if n in coords or THREE_TO_ONE.get(line[17:20]) is None:
            continue
        coords[n] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    assert CATALYTIC_AMBLER in coords, "catalytic serine missing from the structure"
    ser = coords[CATALYTIC_AMBLER]
    return {p: float(np.linalg.norm(coords[a] - ser)) for p, a in amb_of.items() if a in coords}


def main():
    gate = json.loads((OUT / "gate_a_shv.json").read_text())
    assert gate["passed"], "Gate A for SHV has not passed"
    amb_of = {int(k): int(v) for k, v in gate["seq_to_ambler"].items()}
    seq = read_fasta(AMR / "shv_sequences.fasta")[gate["reference_accession"]]
    print(f"SHV-1: {len(seq)} residues, {len(amb_of)} mapped to Ambler numbers")

    model_out = {}
    for name, repo, tag in MODELS:
        model_out[tag] = scan(name, repo, tag, seq)

    seq_to_col, pf = pfam_scores(seq)
    dist = ca_distances(gate["pdb"], amb_of)
    print(f"  structure: {len(dist)} residues with a distance to Ser70, "
          f"{min(dist.values()):.1f}-{max(dist.values()):.1f} A")

    blosum = substitution_matrices.load("BLOSUM62")
    recs = []
    for pos in range(1, len(seq) + 1):
        if pos not in amb_of:
            continue                      # outside the mature protein / unresolved
        wt = seq[pos - 1]
        col = seq_to_col.get(pos)
        for aa in AAS:
            if aa == wt:
                continue
            r = {"seq_pos": pos, "ambler_pos": amb_of[pos], "wt_aa": wt, "mut_aa": aa,
                 "mutation": f"{wt}{amb_of[pos]}{aa}"}
            for tag, (lr, ent) in model_out.items():
                r[f"{tag}_logratio"] = float(lr[pos - 1, AAS.index(aa)])
                r[f"{tag}_entropy"] = float(ent[pos - 1])
            if col is None:
                r["pfam_logodds"] = r["pfam_entropy"] = np.nan
            else:
                p = pf["probs"][col]
                r["pfam_logodds"] = float(np.log(p[AAS.index(aa)] + PSEUDOCOUNT)
                                          - np.log(p[AAS.index(wt)] + PSEUDOCOUNT))
                r["pfam_entropy"] = float(pf["entropy"][col])
            r["blosum62"] = float(blosum[wt, aa])
            r["charge_change"] = abs(CHARGE[aa] - CHARGE[wt])
            r["hydropathy"] = abs(HYDROPATHY[aa] - HYDROPATHY[wt])
            r["volume_change"] = abs(VOLUME[aa] - VOLUME[wt])
            r["relative_pos"] = pos / len(seq)
            r["ca_dist_ser70"] = dist.get(pos, np.nan)
            recs.append(r)

    df = pd.DataFrame(recs)
    df.to_csv(OUT / "phase4_shv_predictors.csv", index=False)
    miss = df.isna().sum()
    print(f"\n{len(df):,} substitutions scored across "
          f"{len([c for c in df.columns if c not in ('seq_pos','ambler_pos','wt_aa','mut_aa','mutation')])} "
          f"predictor columns")
    for c, n in miss[miss > 0].items():
        print(f"  {c}: {n} missing")
    print(f"saved {OUT / 'phase4_shv_predictors.csv'}")


if __name__ == "__main__":
    main()
