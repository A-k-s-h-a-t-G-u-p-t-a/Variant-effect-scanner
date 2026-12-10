"""PHASE 2.1: the semantic change baseline (Hie et al. 2021).

WHY THIS BASELINE MATTERS MOST. Our log-ratio score asks "how plausible is this mutant?" --
what Hie et al. call GRAMMATICALITY. They introduced a second axis, SEMANTIC CHANGE: how far
the whole-sequence embedding moves when the mutation is made. Their target was viral immune
escape, which is gain-of-function that preserves fitness -- structurally the same problem as
resistance. If any existing method should close our gap, it is this one.

  grammaticality   log P(mutant) - log P(wild type)   [we already have this]
  semantic change  || z(mutant) - z(wild type) ||     [this script]
  CSCS             rank(grammaticality) + rank(semantic change)

Each mutant needs its own full forward pass, so this is the one expensive step in the
project: ~5,400 passes, about two hours on the processor. Progress is saved every few
batches, so the script can be interrupted and resumed.

Usage: .\\.venv\\Scripts\\python.exe scripts\\amr\\semantic_change.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.amr import tem1_sequence
from src.evaluate import RESULTS
from src.score import AAS, TOKEN_OFFSET

OUT = RESULTS / "amr"
EMB_PATH = OUT / "semantic_embeddings.npy"
IDX_PATH = OUT / "semantic_index.json"
BATCH = 8
SAVE_EVERY = 10          # batches between checkpoints (~80 mutants, about 100s)


@torch.no_grad()
def embed_batch(tok, model, seqs: list[str]) -> np.ndarray:
    """Mean-pooled final-layer embedding per sequence, over real residues only."""
    enc = tok(seqs, return_tensors="pt", padding=True)
    h = model(**enc, output_hidden_states=True).hidden_states[-1]
    out = []
    for i, s in enumerate(seqs):
        out.append(h[i, TOKEN_OFFSET:TOKEN_OFFSET + len(s)].mean(dim=0).float().numpy())
    return np.stack(out)


def main():
    seq = tem1_sequence()
    mutations = [f"{seq[i]}{i + 1}{aa}" for i in range(len(seq)) for aa in AAS if aa != seq[i]]
    n = len(mutations)
    print(f"TEM-1: {len(seq)} residues -> {n:,} single substitutions to embed")

    done = 0
    if EMB_PATH.exists() and IDX_PATH.exists():
        meta = json.loads(IDX_PATH.read_text())
        if meta["mutations"] == mutations:
            emb = np.load(EMB_PATH)
            done = meta["completed"]
            print(f"resuming: {done:,} already embedded")
        else:
            print("cached index does not match; starting over")
            emb = np.zeros((n + 1, 960), dtype=np.float32)
    else:
        emb = np.zeros((n + 1, 960), dtype=np.float32)

    if done <= n:
        from src.model import load_model
        tok, model = load_model()
        if done == 0:                                  # row 0 is the wild type
            emb[0] = embed_batch(tok, model, [seq])[0]
            done = 1
        start_time, start_done, n_batches = time.time(), done, 0
        while done <= n:
            n_batches += 1
            idx = list(range(done, min(done + BATCH, n + 1)))
            seqs = []
            for r in idx:
                wt, pos, mut = mutations[r - 1][0], int(mutations[r - 1][1:-1]), mutations[r - 1][-1]
                assert seq[pos - 1] == wt, f"wild type mismatch at {mutations[r - 1]}"
                seqs.append(seq[:pos - 1] + mut + seq[pos:])
            emb[idx] = embed_batch(tok, model, seqs)
            done = idx[-1] + 1
            if n_batches % SAVE_EVERY == 0 or done > n:
                np.save(EMB_PATH, emb)
                IDX_PATH.write_text(json.dumps({"mutations": mutations, "completed": done}))
                rate = (done - start_done) / max(time.time() - start_time, 1e-9)
                left = (n + 1 - done) / max(rate, 1e-9) / 60
                print(f"  {done:,}/{n + 1:,}  ({rate:.2f}/s, ~{left:.0f} min left)", flush=True)
        np.save(EMB_PATH, emb)
        IDX_PATH.write_text(json.dumps({"mutations": mutations, "completed": done}))

    # ---- semantic change: distance from the wild-type embedding
    wt_vec = emb[0]
    delta = emb[1:] - wt_vec
    scores = {
        "semantic_l1": np.abs(delta).sum(axis=1),
        "semantic_l2": np.linalg.norm(delta, axis=1),
        "semantic_cosine": 1 - (emb[1:] @ wt_vec) /
                           (np.linalg.norm(emb[1:], axis=1) * np.linalg.norm(wt_vec)),
    }
    import pandas as pd
    df = pd.DataFrame({"mutation": mutations, **{k: v for k, v in scores.items()}})
    df["seq_pos"] = [int(m[1:-1]) for m in mutations]
    df["mut_aa"] = [m[-1] for m in mutations]
    df.to_csv(OUT / "semantic_change.csv", index=False)
    print(f"\nsemantic change (L1): median {np.median(scores['semantic_l1']):.2f}, "
          f"range {scores['semantic_l1'].min():.2f}-{scores['semantic_l1'].max():.2f}")
    print(f"saved {OUT / 'semantic_change.csv'}")


if __name__ == "__main__":
    main()
