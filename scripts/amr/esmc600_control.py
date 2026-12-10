r"""PHASE 2b: a third scale point within one model family.

ESM-2 650M answered "is this a small-model problem?" across families. This answers it
WITHIN the ESM Cambrian family, where tokenizer, training data and objective are held
fixed and only capacity changes:

  ESMC-300M   30 layers, hidden 960
  ESMC-600M   36 layers, hidden 1152

Both readouts are produced, because the Phase 2 result is about which readout is used,
not which model.

GATE DISCIPLINE: the token offset is verified against this tokenizer before scoring.

Usage: .\.venv\Scripts\python.exe scripts\amr\esmc600_control.py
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
from src.model import load_model
from src.score import (AAS, TOKEN_OFFSET, entropy_from_logprobs, logratio_from_logprobs,
                       scan_logprobs)

OUT = RESULTS / "amr"
MODEL = "biohub/ESMC-600M-hf"
CACHE = OUT / "esmc_600M_logprobs.npy"


def verify_offset(tok, seq: str) -> int:
    toks = tok.convert_ids_to_tokens(tok(seq, return_tensors="pt")["input_ids"][0])
    offset = next(i for i, t in enumerate(toks) if t == seq[0])
    for p in range(1, len(seq) + 1):
        assert toks[p - 1 + offset] == seq[p - 1], f"offset {offset} fails at residue {p}"
    return offset


def main():
    seq = tem1_sequence()
    if CACHE.exists():
        logprobs = np.load(CACHE)
        print(f"loaded cached ESMC-600M scan {logprobs.shape}", flush=True)
    else:
        print(f"loading {MODEL} (about 2.4 GB on first run)...", flush=True)
        tok, model = load_model(MODEL)
        print(f"  {model.config.num_hidden_layers} layers, "
              f"hidden size {model.config.hidden_size}", flush=True)
        offset = verify_offset(tok, seq)
        print(f"  token offset verified empirically: {offset}", flush=True)
        assert offset == TOKEN_OFFSET, (
            f"ESMC-600M offset is {offset} but src.score is hard-coded to {TOKEN_OFFSET}")
        print(f"  scanning {len(seq)} positions...", flush=True)
        logprobs = scan_logprobs(tok, model, seq,
                                 progress=lambda f: print(f"    {100 * f:.0f}%", flush=True))
        np.save(CACHE, logprobs)

    lr = logratio_from_logprobs(logprobs, seq)
    ent = entropy_from_logprobs(logprobs)
    recs = []
    for pos in range(1, len(seq) + 1):
        for aa in AAS:
            if aa == seq[pos - 1]:
                continue
            recs.append({"mutation": f"{seq[pos-1]}{pos}{aa}", "seq_pos": pos, "mut_aa": aa,
                         "esmc600_score": float(lr[pos - 1, AAS.index(aa)]),
                         "esmc600_entropy": float(ent[pos - 1])})
    pd.DataFrame(recs).to_csv(OUT / "esmc_600M.csv", index=False)
    print(f"\nESMC-600M: mean entropy {ent.mean():.3f} nats "
          f"(ESMC-300M: 1.242)", flush=True)
    print(f"saved {OUT / 'esmc_600M.csv'}", flush=True)


if __name__ == "__main__":
    main()
