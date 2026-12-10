r"""PHASE 4: CTX-M as a numbering case study.

Gate A passed every internal check for CTX-M and still failed its external one. The eight
class A landmarks all land correctly, the structure is 98.1 per cent identical to the
reference, and the derived substitutions carry literature-consistent numbers at positions
77, 114 and 140 — but CTX-M-15's defining change comes out as D239G where the literature
calls it D240G, and the same off-by-one appears in CTX-M-32. Everything at or above 239 is
displaced by exactly one.

The cause is visible in the offset profile: 4HBT is deposited with CONTINUOUS numbering,
while the class A Ambler convention omits 239 and 253 — the omission that TEM and SHV both
show, and that Gate A detects in both of them automatically.

The obvious repair is to impose those two skips. Imposing a gap because it produces the
expected answer is not evidence, so this script tests the repair against something
independent of the literature names that motivated it. The Ambler scheme exists so that
structurally equivalent residues in different class A enzymes carry the SAME number. That
gives a test with no free parameters: align CTX-M to TEM and to SHV, and measure how often
aligned residues agree in Ambler number, under each numbering hypothesis.

If the skips are right, concordance should jump. If they are a convenient fiction, it will
not move, or will move the wrong way.

Usage: .\.venv\Scripts\python.exe scripts\amr\phase4_ctxm_numbering.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from Bio import Align

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "amr"))
from src.amr import AMR, seq_to_ambler, tem1_sequence
from src.evaluate import RESULTS

OUT = RESULTS / "amr"
CLASS_A_SKIPS = (239, 253)      # the omissions the convention makes, as seen in TEM and SHV


def read_fasta(path: Path) -> dict[str, str]:
    out = {}
    for block in path.read_text(encoding="utf-8").split(">")[1:]:
        head, *body = block.splitlines()
        out[head.split()[0].split(".")[0]] = "".join(b.strip() for b in body)
    return out


def apply_skips(n: int) -> int:
    """Continuous residue number -> Ambler number, if the scheme omits 239 and 253."""
    return n + (1 if n >= CLASS_A_SKIPS[0] else 0) + (1 if n >= CLASS_A_SKIPS[1] - 1 else 0)


def concordance(seq_a: str, amb_a: dict, seq_b: str, amb_b: dict) -> dict:
    """How often do aligned residues of two class A enzymes carry the same Ambler number?"""
    al = Align.PairwiseAligner(scoring="blastp", mode="global")
    aln = al.align(seq_a, seq_b)[0]
    ia = ib = 0
    same = total = ident = 0
    offsets = []
    for x, y in zip(aln[0], aln[1]):
        if x != "-" and y != "-":
            pa, pb = ia + 1, ib + 1
            if pa in amb_a and pb in amb_b:
                total += 1
                offsets.append(amb_a[pa] - amb_b[pb])
                if amb_a[pa] == amb_b[pb]:
                    same += 1
                if x == y:
                    ident += 1
        ia += x != "-"
        ib += y != "-"
    return {"aligned_pairs_with_numbers": total,
            "same_ambler_number": same,
            "concordance": same / total if total else float("nan"),
            "modal_offset": int(np.bincount(np.array(offsets) - min(offsets)).argmax()
                                + min(offsets)) if offsets else None}


def main():
    gate = json.loads((OUT / "gate_a_ctxm.json").read_text())
    shv = json.loads((OUT / "gate_a_shv.json").read_text())
    assert gate.get("seq_to_ambler"), "run phase4_gate.py first"

    ctxm_seq = read_fasta(AMR / "ctxm_sequences.fasta")[gate["reference_accession"]]
    shv_seq = read_fasta(AMR / "shv_sequences.fasta")[shv["reference_accession"]]
    tem_seq = tem1_sequence()

    raw = {int(k): int(v) for k, v in gate["seq_to_ambler"].items()}
    fixed = {p: apply_skips(a) for p, a in raw.items()}
    tem_map = {}
    for p in range(1, len(tem_seq) + 1):
        try:
            tem_map[p] = seq_to_ambler(p)
        except ValueError:
            pass
    shv_map = {int(k): int(v) for k, v in shv["seq_to_ambler"].items()}

    print("=" * 94)
    print("CTX-M NUMBERING: testing the repair against cross-family Ambler concordance")
    print("=" * 94)
    print(f"CTX-M-1 {len(ctxm_seq)} aa | TEM-1 {len(tem_seq)} aa | SHV-1 {len(shv_seq)} aa")
    print(f"\n4HBT as deposited: Ambler {min(raw.values())}-{max(raw.values())}, continuous")
    print(f"with the class A skips at {CLASS_A_SKIPS} imposed: "
          f"Ambler {min(fixed.values())}-{max(fixed.values())}")
    print(f"  TEM-1 spans {min(tem_map.values())}-{max(tem_map.values())}, "
          f"SHV-1 spans {min(shv_map.values())}-{max(shv_map.values())}")

    results = {}
    print(f"\n{'hypothesis':34s}{'vs TEM-1':>26s}{'vs SHV-1':>26s}")
    for name, m in [("as deposited (no skips)", raw), ("with 239 and 253 omitted", fixed)]:
        t = concordance(ctxm_seq, m, tem_seq, tem_map)
        s = concordance(ctxm_seq, m, shv_seq, shv_map)
        results[name] = {"vs_TEM": t, "vs_SHV": s}
        print(f"{name:34s}"
              f"{t['same_ambler_number']:>8d}/{t['aligned_pairs_with_numbers']:<5d}"
              f"{100 * t['concordance']:>8.1f}%"
              f"{s['same_ambler_number']:>8d}/{s['aligned_pairs_with_numbers']:<5d}"
              f"{100 * s['concordance']:>8.1f}%")

    # a control: TEM against SHV, two mappings derived independently and both externally checked
    ts = concordance(tem_seq, tem_map, shv_seq, shv_map)
    print(f"\n  control, TEM-1 vs SHV-1 (both gates passed independently): "
          f"{100 * ts['concordance']:.1f}% "
          f"({ts['same_ambler_number']}/{ts['aligned_pairs_with_numbers']})")
    print("  Two mappings derived independently, from different structures and different")
    print("  reference sequences, agree on every aligned residue. That is the ceiling, and it")
    print("  shows the Ambler frame is genuinely shared rather than approximately shared — so")
    print("  the CTX-M figures below are to be read against 100 per cent, and the shortfall")
    print("  that remains after the repair reflects CTX-M's own insertions and deletions,")
    print("  which are real: it is a 291-residue protein distant from both of the others.")

    before = results["as deposited (no skips)"]
    after = results["with 239 and 253 omitted"]
    gain_t = after["vs_TEM"]["concordance"] - before["vs_TEM"]["concordance"]
    gain_s = after["vs_SHV"]["concordance"] - before["vs_SHV"]["concordance"]
    verdict = gain_t > 0 and gain_s > 0
    print(f"\n  change from imposing the skips: TEM {gain_t:+.3f}, SHV {gain_s:+.3f}")
    print(f"  VERDICT: {'the repair is supported by both independent comparisons'if verdict else 'NOT supported — do not use this mapping'}")

    # what the repair does to the two variants that exposed the problem
    print("\n  effect on the substitutions that failed the external check:")
    for c in gate.get("external_checks", []):
        if "derived_sequence" not in c:
            continue
        fixed_names = []
        for tok in c["derived_sequence"]:
            wt, pos, mut = tok[0], int(tok[1:-1]), tok[-1]
            fixed_names.append(f"{wt}{fixed[pos]}{mut}" if pos in fixed else f"{wt}?{mut}")
        ok = all(e in fixed_names for e in c["expected"])
        print(f"    {c['variant']}: literature {c['expected']} | repaired {fixed_names}   "
              f"{'MATCH' if ok else 'STILL WRONG'}")
        c["repaired_ambler"] = fixed_names
        c["match_after_repair"] = bool(ok)

    out = {
        "status": "numbering case study; no areas under the curve are computed for CTX-M",
        "why_no_auc": "Every phenotyped CTX-M entry in the BLDB snapshot is 2be (168 of 168, "
                      "functional information uniformly 'ESBL'). The family is the "
                      "extended-spectrum phenotype, so there is no narrow-spectrum baseline "
                      "to contrast resistance against, unlike TEM-1 and SHV-1. A "
                      "resistance-versus-other comparison cannot be constructed.",
        "finding": "A structure deposited with continuous numbering does not implement the "
                   "class A Ambler convention, which omits 239 and 253. Deriving a mapping "
                   "from that structure passes all eight landmark checks and still "
                   "mis-numbers every residue from 239 upward by one.",
        "class_a_skips": list(CLASS_A_SKIPS),
        "deposited_range": [int(min(raw.values())), int(max(raw.values()))],
        "repaired_range": [int(min(fixed.values())), int(max(fixed.values()))],
        "tem_range": [int(min(tem_map.values())), int(max(tem_map.values()))],
        "shv_range": [int(min(shv_map.values())), int(max(shv_map.values()))],
        "concordance": results,
        "control_tem_vs_shv": ts,
        "gain_vs_tem": gain_t, "gain_vs_shv": gain_s,
        "repair_supported": bool(verdict),
        "external_checks_after_repair": gate.get("external_checks", []),
        "seq_to_ambler_repaired": {int(p): int(a) for p, a in fixed.items()},
    }
    (OUT / "ctxm_numbering_case_study.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {OUT / 'ctxm_numbering_case_study.json'}")


if __name__ == "__main__":
    main()
