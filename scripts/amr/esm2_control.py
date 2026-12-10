"""PHASE 2.3: does a larger model close the gap?

Our result could be dismissed as "a small-model problem". ESM-2 650M is roughly twice the
size of ESM Cambrian 300M and scores comparably on ProteinGym overall (0.470 against 0.454
on our nine assays). If the resistance gap persists at this scale, the limitation is about
what evolutionary sequence constraint encodes, not about parameter count.

GATE DISCIPLINE: the token offset is verified for THIS tokenizer before any scoring, exactly
as for the main model. Different models pad and prefix differently and an unchecked offset
would silently corrupt every number.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\esm2_control.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import tem1_sequence
from src.evaluate import RESULTS
from src.score import AAS, TOKEN_OFFSET, entropy_from_logprobs, logratio_from_logprobs, scan_logprobs

OUT = RESULTS / "amr"
MODEL = "facebook/esm2_t33_650M_UR50D"
CACHE = OUT / "esm2_650M_logprobs.npy"


def load_esm2():
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForMaskedLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    torch.set_num_threads(4)
    return tok, model


def verify_offset(tok, seq: str) -> int:
    """Derive this tokenizer's offset empirically; never assume it matches the other model."""
    toks = tok.convert_ids_to_tokens(tok(seq, return_tensors="pt")["input_ids"][0])
    offset = next(i for i, t in enumerate(toks) if t == seq[0])
    for p in range(1, len(seq) + 1):
        assert toks[p - 1 + offset] == seq[p - 1], f"offset {offset} fails at residue {p}"
    return offset


def main():
    seq = tem1_sequence()
    if CACHE.exists():
        logprobs = np.load(CACHE)
        print(f"loaded cached ESM-2 650M scan {logprobs.shape}")
    else:
        print(f"loading {MODEL} (about 2.5 GB on first run)...")
        tok, model = load_esm2()
        print(f"  {model.config.num_hidden_layers} layers, hidden size {model.config.hidden_size}")
        offset = verify_offset(tok, seq)
        print(f"  token offset verified empirically: {offset}")
        assert offset == TOKEN_OFFSET, (
            f"ESM-2 offset is {offset} but src.score is hard-coded to {TOKEN_OFFSET}; "
            "scan_logprobs would mis-index. Parameterise the offset before continuing.")
        print(f"  scanning {len(seq)} positions...")
        logprobs = scan_logprobs(tok, model, seq)
        np.save(CACHE, logprobs)

    lr = logratio_from_logprobs(logprobs, seq)
    ent = entropy_from_logprobs(logprobs)
    recs = []
    for pos in range(1, len(seq) + 1):
        for aa in AAS:
            if aa == seq[pos - 1]:
                continue
            recs.append({"mutation": f"{seq[pos-1]}{pos}{aa}", "seq_pos": pos, "mut_aa": aa,
                         "esm2_score": float(lr[pos - 1, AAS.index(aa)]),
                         "esm2_entropy": float(ent[pos - 1])})
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "esm2_650M.csv", index=False)
    print(f"\nESM-2 650M: median substitution score {df.esm2_score.median():.2f}, "
          f"mean entropy {ent[23:].mean():.3f} nats")
    print(f"  (ESM Cambrian 300M for comparison: -2.44 median on neutral, 1.242 nats)")
    print(f"saved {OUT / 'esm2_650M.csv'}")


if __name__ == "__main__":
    main()
