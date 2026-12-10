# Where the Scanner Fails: Antimicrobial Resistance in TEM and SHV Beta-Lactamases

**Working title:** Counting substitutions instead of residues inflates variant-effect evaluations, and a negative result on antimicrobial resistance in class A beta-lactamases

**Abstract.** We evaluate zero-shot protein language model readouts for detecting antibiotic resistance mutations in class A beta-lactamases. At the substitution level, per-position entropy appears to separate resistance from neutral substitutions in TEM-1 (0.647) and to outperform the standard masked-marginal log-ratio (0.528). That separation does not survive analysis at the position level, the correct unit for a predictor that assigns one value per residue: entropy falls to **0.492 [0.388, 0.595]**, and **no predictor tested separates resistance residues from the rest** — not three protein language models in two readouts each, not alignment conservation, not amino-acid chemistry, not distance to the catalytic serine, and not the laboratory assay itself. The cause is an artefact of treating substitutions that share one residue-level score as independent observations. Its magnitude is both predictor-specific and family-specific, so it cannot be tabulated as a correction factor; what is stable is its **structure**. Counting substitutions rather than residues **amplifies the spread between predictors two- to four-fold** — 2.11× in TEM, 3.67× in SHV, 2.65× for TEM on the predictor set matched to SHV — displacing each predictor away from chance in whichever direction it already leans, while the honest by-residue values cluster at chance in both families. The displacement tracks a predictor's own by-substitution value at **r = +0.881 in TEM and r = +0.965 in SHV**, and in SHV it drives all three log-ratios below chance while lifting all three entropies above it, ruling out a constant offset twice in independent families.

**Power, stated up front.** These are **no-evidence-of-discrimination results, not evidence of none.** With 39 resistance residues in TEM and 28 in SHV, the minimum detectable area under the curve is roughly 0.64 and **0.663** respectively. We predicted in advance that adding families would tighten this floor. It did not: SHV is the less well powered of the two, because its catalogued resistance substitutions concentrate on a few residues, with G238S and E240K alone accounting for much of the catalogue.

**Replication scope.** The artefact was **replicated in one independent family (SHV). A third family, CTX-M, was excluded** — it has no narrow-spectrum baseline to contrast resistance against, since every phenotyped entry in the catalogue is extended spectrum, and it additionally raised a numbering conflict that is reported separately as a methods warning rather than as coverage.

**Predictor sets are not identical across families.** SHV carries 14 predictors against TEM's 17; semantic change is absent from SHV because it costs roughly four hours of forward passes and shifted least of any predictor in TEM. TEM is therefore also reported on the matched 16-predictor set, where the correlation rises to **+0.927** and the spread ratio to **2.65×** — the matched comparison is stronger than the unmatched one, so nothing is lost by insisting on it.

**What this document is.** A record of a negative result, of the methodological error that had concealed it, and of a replication that tested the error rather than the conclusion. Successive drafts led with numbers that later controls destroyed; those numbers and the controls that caught them are in section 8, presented as a contribution rather than an apology.

**The positive control works.** Every predictor that fails on resistance succeeds on loss of function in TEM, at the same unit of analysis and after the same corrections — the log-ratio reaches 0.899 and the assay 0.999. The failure is specific to gain of function, not general incapacity.

All predictions for the replication were written down and committed to version control before any CTX-M or SHV quantity was computed. One of the four was falsified and is reported as such.

---

## 1. Why this case study exists

Our scanner asks one question of every mutation: **does this break the protein?** That question has a blind spot built into it.

A **beta-lactamase** is a bacterial enzyme that destroys penicillin-type antibiotics. **TEM-1** is the original version: it handles older drugs such as ampicillin but not newer cephalosporins. A small number of single amino acid changes convert TEM-1 into an **extended-spectrum beta-lactamase**, which also destroys the newer drugs. Those changes do not break the enzyme — they *extend what it can do*.

So we predicted the scanner would miss them, and designed the study to find out whether that is true and, more importantly, *why*.

| Mutation class | Effect on the enzyme | Predicted model score |
|---|---|---|
| Neutral | none | near zero |
| Loss of function | enzyme stops working | strongly negative |
| **Resistance** | enzyme gains a new substrate | **near zero — the blind spot** |

This matters beyond our project: variant effect predictors are increasingly proposed for clinical and surveillance use, and a predictor that is confidently uninformative about resistance is a specific, documentable hazard.

---

## 2. Biology you need

- **Beta-lactam antibiotics** (penicillin, ampicillin, cephalosporins) share a four-membered beta-lactam ring that blocks construction of the bacterial cell wall.
- **Beta-lactamase** breaks that ring, destroying the drug. TEM-1 is a *class A serine* beta-lactamase: a catalytic serine attacks the ring, assisted by a small set of conserved residues.
- **Narrow versus extended spectrum.** TEM-1 handles penicillins. Extended-spectrum variants additionally handle third-generation cephalosporins. The difference is usually one to three amino acids, typically reshaping the active-site pocket so a bulkier drug fits.
- **Inhibitor-resistant variants** resist clavulanic acid, a drug given alongside penicillin specifically to block beta-lactamase. A separate class, analysed separately here.
- **Bush–Jacoby groups** are the standard functional classification: `2b` narrow spectrum, `2be` extended spectrum, `2br` inhibitor resistant, `2ber` both. This is how the databases label variants, and how we label them.

### The Ambler numbering trap

Class A beta-lactamase residues are numbered by a **structural convention** (Ambler numbering), *not* by position in the sequence. The literature says a mutation is at position 238; that is not the 238th letter of the sequence. Get this wrong and every downstream number is garbage, silently — the same hazard as the haemoglobin E6V/E7V problem in the main project, but worse, because the offset is not even constant.

---

## 3. Gate A: proving the numbering before computing anything

**We did not take any position number on trust, from any source.** The mapping was *derived* from the 1BTL crystal structure of TEM-1, which is itself numbered in the Ambler convention.

What the derivation found:

- Ambler numbers **239 and 253 do not exist** in the TEM scheme.
- The offset from sequence position therefore **changes partway along the protein**: +2 for Ambler 26–238, **+3** for 240–252, **+4** for 254–290.
- All 263 structure residues map 1:1 with the UniProt P62593 sequence, with no insertion codes.
- All eight conserved class A landmarks land on the correct amino acid: the catalytic serine (Ambler 70), the lysine of the SxxK motif (73), the SDN loop (130–132), the omega-loop glutamate (166), and the KSG box (234, 236).

**The gate justified itself immediately.** Of the 4,996 single mutants in the Stiffler assay, **4,996 match the sequence under sequence numbering, but only 247 (5%) under Ambler numbering.** Confusing the two conventions would have mislabelled 95% of the data and produced pure noise with no error message anywhere.

Two residues differ between the crystallised allele and the P62593 reference. These are natural TEM polymorphisms, not mapping errors; they are flagged in the output so curation cannot silently inherit the wrong reference.

A second, independent confirmation arrived later: when mutation lists for 116 catalogued resistance variants were mapped through this function, **every single wild-type amino acid matched** (0 mismatches out of 58 distinct substitutions). Two unrelated data sources agree, so the mapping is correct.

`scripts/amr/verify_numbering.py` re-derives and re-checks all of this, so the constants cannot drift away from the primary data.

---

## 4. Data and curation

All external data was retrieved on **5 November 2026** and the raw responses are cached in `data/amr/`, so the analysis remains reproducible against this snapshot even if the databases are later revised.

| Source | What we took | How |
|---|---|---|
| **BLDB** (bldb.eu) | 282 TEM variants with GenPept accession, Bush–Jacoby phenotype class, functional notes | Class A table, parsed |
| **NCBI protein** | The actual amino acid sequence behind each accession | Batched `efetch`, cached |
| **ProteinGym** `BLAT_ECOLX_Stiffler_2015` | 4,996 measured single-mutant fitness values under ampicillin | Already in the project |
| **UniProt P62593** | TEM-1 reference sequence | Already in the project |
| **RCSB 1BTL** | Ambler-numbered crystal structure | For Gate A |

**Mutation lists were derived, not scraped.** Rather than parse free-text mutation strings, we fetched each variant's sequence and compared it to TEM-1 position by position. This cannot be corrupted by formatting quirks and is fully reproducible. The TEM-1 sequence returned by NCBI matches UniProt P62593 exactly, confirming the reference frame before any comparison was made.

**What we ended up with** (230 of 282 variants had retrievable sequences):

| Class | Variants | Single-mutation | Distinct positions |
|---|---|---|---|
| Extended spectrum (`2be`) | 78 | 10 | 36 |
| Inhibitor resistant (`2br`) | 30 | 11 | 11 |
| Both (`2ber`) | 8 | 0 | 13 |
| Narrow spectrum (`2b`) | 13 | 12 | 14 |
| Uncharacterised | 95 | 46 | — |

Single-mutation extended-spectrum variants numbered only 10, below the pre-set threshold of 15, so the analysis was deliberately moved to the **substitution level** (58 distinct resistance substitutions) with **additive scoring** for multi-mutation variants — the same additive method, already validated on this exact protein, that reproduced the published ProteinGym benchmark.

**All 58 distinct resistance substitutions are also measured in the Stiffler assay.** Every one therefore has both a model prediction and a laboratory fitness value. Of the 58, **38 are neutral under ampicillin** (they keep the original activity while extending to new drugs) and 20 are loss-of-function under ampicillin.

An earlier draft treated those 38 as the purest test of the blind spot. That was wrong, and section 7 explains why: because the comparison group is *also* defined as ampicillin-neutral, the two groups are identical on the only measured axis and no predictor could separate them. The 58 are used as the analysis set instead.

### The loss-of-function threshold

The fitness distribution is clearly bimodal. Rather than use a round number or the median, the boundary is the **trough of the kernel density between the two modes**, at **−0.953**. It is stable to within 0.1 across bandwidths from 0.08 to 0.20. Variants within ±0.15 of the trough are labelled ambiguous and excluded.

This yields 2,536 loss-of-function, 2,301 neutral, 159 excluded. ProteinGym's own cutoff for this assay is the median (−1.159), which falls on the slope rather than in the trough.

---

## 5. Results

### 5.1 The central result: the unit of analysis

Seven of the seventeen predictors evaluated here are **per-position**: they assign one number to a residue, which every substitution at that residue then inherits. Model entropy, alignment column entropy, distance to the catalytic serine, and sequence index are all of this kind. Every area under the curve in the earlier drafts counted **substitutions**. For a predictor that is constant within a residue, that statistic is a weighted version of the position-level one, and the weights are how many substitutions each position contributes to the comparison — a property of the variant catalogue, not of the predictor.

The weights are severely unbalanced:

- the comparison draws **53 resistance rows from 39 positions** (1.36 each) and **2,023 neutral rows from 217 positions** (9.32 each);
- every residue offers the same 19 possible substitutions, so the imbalance lies entirely in which ones carry a label;
- catalogued resistance substitutions per position correlates **−0.56 with distance to the catalytic serine (p = 0.0002)**: positions near the active site carry more catalogued variants.

Substitution-level counting therefore converts the shape of the catalogue into apparent discrimination. A position-clustered bootstrap widens the interval but cannot repair this, because the bias is in the point estimate rather than in its uncertainty.

**The corrected table.** One row per residue, 39 resistance positions against 181 neutral positions, ordinary bootstrap over positions.

| Predictor | By position | By substitution | Shift |
|---|---|---|---|
| Position in sequence \* | 0.598 [0.495, 0.702] | 0.593 | −0.006 |
| Active-site proximity \* | 0.558 [0.461, 0.656] | 0.724 | +0.165 |
| Volume change | 0.540 [0.445, 0.637] | 0.451 | −0.089 |
| ESM-2 650M entropy \* | 0.530 [0.417, 0.639] | 0.705 | +0.174 |
| ESMC-600M entropy \* | 0.528 [0.424, 0.632] | 0.698 | +0.170 |
| Hydropathy change | 0.512 [0.416, 0.606] | 0.434 | −0.078 |
| BLOSUM62 | 0.506 [0.407, 0.604] | 0.382 | −0.124 |
| Charge change | 0.495 [0.425, 0.571] | 0.495 | −0.000 |
| **ESMC-300M entropy** \* | **0.492 [0.388, 0.595]** | 0.647 | +0.155 |
| **Measured assay** | **0.491 [0.388, 0.594]** | 0.667 | +0.176 |
| ESM-2 650M log-ratio | 0.482 [0.373, 0.593] | 0.581 | +0.099 |
| CSCS (semantic + grammar) | 0.482 [0.385, 0.582] | 0.383 | −0.099 |
| Pfam conservation | 0.470 [0.365, 0.569] | 0.547 | +0.077 |
| Pfam entropy \* | 0.470 [0.370, 0.572] | 0.563 | +0.093 |
| ESMC-600M log-ratio | 0.458 [0.352, 0.565] | 0.568 | +0.110 |
| ESMC-300M log-ratio | 0.427 [0.326, 0.528] | 0.528 | +0.101 |
| Semantic change (L1) \* | 0.356 [0.260, 0.456] | 0.405 | +0.049 |

\* per-position predictor. For these the substitution-level figure is **invalid**, not merely a different question. For the rest it answers a genuinely different question — whether a predictor ranks resistance *substitutions* above neutral ones — and remains valid on its own terms; the position-level column asks instead whether the residue average identifies resistance *residues*.

**Every interval contains 0.5**, with one exception: semantic change, which is significantly *below* chance. This is the result.

### 5.2 The shift is not a constant, and that matters

It is tempting to record the artefact as a single correction factor. The data does not support that.

| | Range | Mean | Standard deviation |
|---|---|---|---|
| All 17 predictors | −0.124 to +0.176 | +0.057 | 0.104 |
| The 7 per-position predictors | −0.006 to +0.174 | +0.115 | 0.071 |

The shift correlates **+0.881 (p = 3×10⁻⁶) with the substitution-level value itself**. The mechanism is visible in the summary statistics: position-level areas under the curve cluster tightly at chance (mean 0.494, standard deviation 0.054) while substitution-level ones are spread **2.11 times more widely** (mean 0.551, standard deviation 0.113). The substitution-level analysis does not add a constant; it *pushes predictors away from chance in whichever direction they already lean*, manufacturing both apparent skill and apparent anti-skill.

Sequence index is the instructive exception, shifting by −0.006. It is per-position like the others but is not aligned with the catalogue's density pattern, so it gains nothing from the weighting — and it ends up the highest-scoring predictor in the corrected table, at 0.598 [0.495, 0.702], an interval that still includes chance.

**The practical consequence.** Any variant-effect evaluation that scores a per-position quantity — conservation, entropy, solvent accessibility, structural proximity, predicted disorder — against a substitution-level label set is exposed to this. The correction cannot be applied as a published constant; it has to be recomputed per predictor and per dataset, because its size depends on how the predictor aligns with the labelling density.

### 5.3 The positive control: loss of function

The same predictors, the same residues, the same corrections. A residue counts as loss-of-function if at least half its scored substitutions are, among residues with at least three scored substitutions and no catalogued resistance variant: 117 loss-of-function against 88 neutral residues.

| Predictor | By position | Geometry removed |
|---|---|---|
| Measured assay | 0.999 [0.996, 1.000] | 0.940 [0.900, 0.970] |
| ESMC-600M log-ratio | 0.930 [0.895, 0.962] | 0.853 [0.794, 0.900] |
| ESM-2 650M log-ratio | 0.924 [0.886, 0.960] | 0.849 [0.785, 0.901] |
| ESMC-600M entropy | 0.906 [0.863, 0.944] | 0.825 [0.763, 0.876] |
| ESMC-300M log-ratio | 0.899 [0.856, 0.941] | 0.815 [0.752, 0.870] |
| ESM-2 650M entropy | 0.892 [0.849, 0.933] | 0.810 [0.741, 0.866] |
| ESMC-300M entropy | 0.890 [0.846, 0.932] | 0.805 [0.740, 0.859] |
| Pfam entropy | 0.839 [0.784, 0.889] | 0.787 [0.725, 0.842] |
| Active-site proximity | 0.752 [0.686, 0.815] | 0.500 (by construction) |

This is the result that makes the negative one interpretable. The pipeline, the labels, the bootstrap and the corrections all detect a strong effect when one is present. **The assay failing on resistance is the decisive observation**: a direct laboratory measurement on the same residues also returns chance (0.491), which means the failure cannot be attributed to the models. Ampicillin fitness does not encode the gain of a new substrate, and no readout of it can.

Combining any model readout with structural distance adds **+0.114 to +0.186** on loss of function (all p < 0.001) and **nothing** on resistance: every increment is zero or negative, two significantly so (ESMC-300M log-ratio −0.069, p = 0.004; ESMC-600M log-ratio −0.054, p = 0.045).

### 5.4 The finding that survives

Splitting the resistance set by strength of evidence separates two populations that the aggregate had blended.

| Evidence tier | Residues | Mean distance to Ser70 | Proximity as predictor |
|---|---|---|---|
| Standalone (independent single-mutation evidence) | 10 | **11.3 Å** | **0.848 [0.759, 0.924]** |
| Co-occurring only | 32 | 18.0 Å | 0.502 [0.398, 0.608] |
| Neutral reference | 181 | 18.2 Å | — |

Enrichment inside conventional pocket radii decays with distance exactly as a genuine active-site effect should: ×2.78 within 8 Å, ×2.23 within 10 Å, ×1.39 within 12 Å, ×1.17 within 15 Å.

This was run as a test of whether proximity was predicting the **curator** rather than the biology. A curation artefact predicts the opposite pattern — distance working on the weakly-evidenced bulk — so that explanation is refuted. The reading we take is that well-evidenced resistance substitutions genuinely concentrate near the catalytic machinery, which is what reshaping a binding pocket for a bulkier drug requires.

**It rests on ten residues.** It is reported as the one surviving positive result and as a hypothesis for Phase 4, not as a predictor anyone should use.

### 5.5 The readout dissociation, and what remains of it

Across three models and two architectures, per-position entropy out-scored the log-ratio on resistance at the substitution level by a strikingly consistent margin, and lost to it on loss of function by an equally consistent one:

| Model | Resistance (entropy − log-ratio) | Loss of function |
|---|---|---|
| ESM Cambrian 300M | +0.119 | −0.071 |
| ESM Cambrian 600M | +0.129 | −0.071 |
| ESM-2 650M | +0.123 | −0.079 |

The loss-of-function half is robust: after removing the smooth dependence on structural distance it is −0.089, −0.084 and −0.094, each p = 0.001. **The resistance half is not.** Removing geometry attenuates it to +0.069 (p = 0.24), +0.081 (p = 0.13) and +0.089 (p = 0.029) — significant in one model of three — and at the position level it disappears entirely, because entropy at resistance positions (1.320 nats) and at neutral positions (1.303 nats) is indistinguishable (p = 0.953).

Scaling does not rescue the log-ratio: 300M, 600M and 650M give 0.528, 0.568 and 0.581 at the substitution level and 0.427, 0.458 and 0.482 at the position level. The readout mattered more than the model — but only inside an artefact.

### 5.6 Published alternatives, and an informative failure

Semantic change (Hie et al. 2021) was the strongest external threat to this study, having been designed for viral immune escape, which is structurally the same problem: gain of function that preserves fitness. It fails, and the direction of failure is informative. It is the only predictor significantly **below** chance at the position level (0.356 [0.260, 0.456]), and CSCS, which combines it with grammaticality, reaches 0.482.

The mechanism is visible in the raw distances travelled in embedding space:

| Class | Mean semantic change |
|---|---|
| Resistance | 0.399 |
| Neutral | 0.423 |
| Loss of function | 0.546 |

The ordering is resistance < neutral < loss of function (resistance against neutral p = 0.018; loss of function against neutral p = 9×10⁻⁹⁵). A resistance substitution must leave a working enzyme behind, so it is *conservative* in embedding space, while a loss-of-function substitution is free to be disruptive. A method built to detect large semantic shifts therefore ranks resistance below average by construction. This is the same point the rest of the study makes from a different direction: **resistance looks unremarkable to every measure designed to detect disruption.**

---

## 6. Replication in SHV

The TEM result could be a property of TEM. To find out, the whole analysis was repeated in a
second family, with predictions committed to version control first
(`results/amr/phase4_preregistration.json`, merged to the main branch before any CTX-M or SHV
quantity existed). The replication targets the **artefact**, not the biological conclusion,
and deliberately does not require a deep mutational scan — which is why it can be run at all
in a family that has none.

**Why SHV, and why only SHV.** Scanning every class A family in the catalogue with at least
25 entries, **TEM and SHV are the only two with both a narrow-spectrum baseline and an
extended-spectrum set** (SHV: 135 entries labelled 2b against 45 labelled 2be and 3 labelled
2ber). KPC, GES and IMI are carbapenemases; CARB, OKP-A, OKP-B, LEN and OXY carry no
phenotype labels. CTX-M is discussed in section 7 and contributes no areas under the curve.

SHV's comparison is resistance against everything else: positives are substitutions appearing
in a 2be or 2ber variant, negatives every other possible substitution at a residue carrying
none. Mutations were derived by sequence comparison against SHV-1, never scraped. The derived
catalogue is dominated by the textbook extended-spectrum changes — **G238S in 37 variants and
E240K in 32** — which is independent evidence that the mapping and the derivation are sound.

### 6.1 The mechanism replicates, and more strongly

The pre-registered prediction P2 was that the displacement would correlate positively with a
predictor's own by-substitution value, rather than being a constant offset.

| | TEM | SHV |
|---|---|---|
| displacement vs by-substitution value | r = +0.881 (p = 3×10⁻⁶) | **r = +0.965 (p = 2×10⁻⁸)** |
| spread: by substitution ÷ by residue | 2.11× | **3.67×** |
| mean by-residue area under the curve | 0.494 | 0.541 |

SHV supplies a confirmation TEM could not. Its six model readouts split cleanly by sign:

| Readout | By residue | By substitution | Displacement |
|---|---|---|---|
| ESMC-600M entropy | 0.585 | 0.610 | **+0.025** |
| ESM-2 650M entropy | 0.569 | 0.601 | **+0.031** |
| ESMC-300M entropy | 0.561 | 0.590 | **+0.029** |
| ESMC-600M log-ratio | 0.579 | 0.422 | **−0.157** |
| ESM-2 650M log-ratio | 0.555 | 0.402 | **−0.153** |
| ESMC-300M log-ratio | 0.541 | 0.393 | **−0.148** |

All three entropies are pushed **above** chance and all three log-ratios **below** it, from
by-residue values that are statistically indistinguishable from one another. A constant
offset cannot do that. The artefact moves a predictor away from chance in whichever direction
it already leans, and the by-substitution analysis manufactures apparent anti-skill exactly
as readily as apparent skill. That is now shown twice, in families that share nothing but a
fold and the practice of cataloguing variants by position.

**This, and not the size of the shift, is the finding that replicated.** The mean displacement
across per-residue predictors is +0.115 in TEM and only **+0.019** in SHV — six times smaller,
though still positive in 5 of 6 predictors (prediction P1, supported in direction). The
magnitude is family-specific on top of being predictor-specific, so it cannot be published as
a correction factor and must be recomputed per predictor and per dataset.

### 6.2 The null replicates

Prediction P4 was that no predictor would separate resistance residues from the rest.
**All 14 of SHV's intervals contain 0.5.** None clears chance; none falls below it. The best
is ESMC-600M entropy at **0.585 [0.471, 0.691]**.

Taken with TEM's 17, that is 31 predictor-family combinations and not one of them identifies
which residues host resistance mutations.

### 6.3 A prediction that was falsified

Prediction P3 stated that *"the shift is larger where more substitutions share a position"*,
with the falsification condition written in advance as: *"falsified if the family with the
more extreme imbalance shows the smaller mean absolute shift."*

**P3 is falsified.** SHV has the more extreme imbalance — R = 0.062 against TEM's 0.146 — and
the smaller mean shift, +0.019 against +0.115. That is precisely the condition recorded
beforehand.

The caveat belongs beside that verdict rather than in front of it: the two families' negative
sets are not defined the same way. TEM's negatives are substitutions the assay labelled
neutral (9.32 per residue); SHV has no assay, so its negatives are every possible substitution
at a non-resistance residue (19.00 per residue). R therefore does not measure the same
quantity in the two families, and with two families the comparison was never inferential — as
the pre-registration itself stated when it assigned P3 low confidence. The prediction is
recorded as failed, not rescued.

### 6.4 Power did not improve, contrary to prediction

The pre-registration expected the extra families to tighten the detectable floor. They did
not. SHV carries only **28 residues** with catalogued resistance substitutions, fewer than
TEM's 39, because its catalogue concentrates on a handful of sites. Its minimum detectable
area under the curve is **0.663** (80 per cent power, two-sided 0.05), against roughly 0.64
for TEM.

So the null is bounded in both families: effects below about 0.65 can be neither ruled in nor
out. Every statement of the negative result in this document carries that floor with it.

---

## 7. CTX-M: a numbering warning, and why it has no areas under the curve

CTX-M was intended as a second replication. It provides neither a replication nor a null, and
is reported for a different reason.

**It has no resistance contrast.** Every phenotyped CTX-M entry in the snapshot is `2be`
— 168 of 168, with functional information uniformly "ESBL". The family *is* the
extended-spectrum phenotype: these are cefotaximases by definition, and there is no
narrow-spectrum baseline within the family to contrast against. TEM and SHV work because
TEM-1 and SHV-1 are penicillinases whose variants acquire cephalosporin activity. A
resistance-versus-other comparison cannot be constructed in CTX-M, so none was.

CTX-M is also not one family but five subfamilies at roughly 70–80 per cent identity, so
mutations derived against a single reference return phylogeny rather than variation. The work
below is confined to the largest, CTX-M-1-like (137 entries).

### 7.1 A gate that passed every internal check and was still wrong

Deriving the mapping from `4HBT` (CTX-M-15) gave a structure 98.1 per cent identical to
CTX-M-1, a clean single-segment offset, and **all eight class A landmarks on the correct
residue**. It was still wrong. CTX-M-15's defining substitution came out as **D239G** where
the literature calls it **D240G**, and CTX-M-32 showed the same error. Everything from
residue 239 upward was displaced by exactly one.

The cause is that **4HBT is deposited with continuous numbering**, while the class A Ambler
convention its own literature uses omits 239 and 253 — the omission that Gate A detects
automatically in both TEM and SHV. **The error passes every landmark check because all eight
landmarks sit at or below 236.** A gate built only from landmarks would have certified it.

### 7.2 Detecting it without relying on the literature names

Imposing the two skips because they produce the expected answer is not evidence. The repair
was therefore tested against something with no free parameters. The Ambler scheme exists so
that structurally equivalent residues in different class A enzymes carry the *same* number,
which makes cross-family numbering concordance a test that does not depend on any variant
name:

| Hypothesis | vs TEM-1 | vs SHV-1 |
|---|---|---|
| 4HBT as deposited | 68.8% | 70.0% |
| with 239 and 253 omitted | **88.1%** | **80.5%** |

Both independent comparisons improve, by +0.192 and +0.105. The control sets the ceiling:
**TEM-1 against SHV-1 agrees on 263 of 263 aligned residues, 100.0 per cent** — two mappings
derived independently, from different structures and different reference sequences, with no
disagreement anywhere. The Ambler frame is therefore genuinely shared rather than
approximately shared, and CTX-M's residual shortfall after repair reflects its own real
insertions and deletions as a 291-residue protein distant from both.

After the repair, CTX-M-15 and CTX-M-32 both read D240G.

### 7.3 What to take from it

**This remains a repair we applied, not one the deposited structure supports.** The evidence
for it is strong and comes from two independent directions, but the honest statement is that
the coordinate file and the convention disagree, and we chose the convention.

The transferable warnings are three:

1. A structure deposited with continuous numbering can silently violate the numbering
   convention used by the literature about that same protein.
2. Conserved-landmark checks do not catch it when the landmarks precede the discrepancy, and
   in class A beta-lactamases they all do.
3. Cross-family numbering concordance detects it, costs nothing, and requires no literature
   lookup — if two correctly mapped relatives agree on essentially every aligned residue, a
   third that agrees on 70 per cent is mis-numbered rather than merely divergent.

---

## 8. What this means

**For these proteins.** Nothing we tested identifies which residues host resistance mutations, in either family: 31 predictor-family combinations, every interval crossing chance. That includes a deep mutational scanning assay, which is worth stating plainly because it locates the failure: the information is absent from ampicillin fitness, not merely missed by the models. Extended-spectrum activity is activity against a drug the assay never applied and the evolutionary record never saw.

**For variant-effect evaluation generally.** The unit of analysis is a design decision with a large, measurable effect, and it is easy to get wrong because the mistake usually produces *better*-looking numbers. The correction moved this study's headline from 0.647 to 0.492.

What replicated is the **structure** of the distortion, not its size. Counting substitutions rather than residues amplifies the spread between predictors two- to four-fold (2.11× in TEM, 3.67× in SHV, 2.65× for TEM on the matched set) and displaces each predictor away from chance in whichever direction it already leans — r = +0.881 and +0.965 in the two families, with SHV's log-ratios driven below chance while its entropies rise above. The magnitude is predictor-specific *and* family-specific (+0.115 against +0.019 on per-residue predictors), so it is not a correction factor anyone can look up. Three habits follow:

1. If a predictor is constant within a group, evaluate it on groups. A clustered bootstrap is not a substitute — it corrects the interval and leaves the point estimate wrong.
2. Calibrate every control against a quantity whose answer is known in advance. Our distance-matching control was invalid for four drafts because nobody asked what it returned for distance itself; when finally asked, it returned 0.622 where 0.500 was required.
3. Report the spread between predictors, not only their values. A table in which the predictors are spread two to four times more widely than the honest analysis would spread them is the visible signature of this artefact, and it is visible without recomputing anything.

**What we are not claiming.** That protein language models cannot predict resistance anywhere; that active-site proximity is useless; or that these models are weak variant-effect predictors. They are strong on loss of function in this very protein, at every unit and after every correction.

---

## 9. Five retired results, and the control that caught each

This section exists because the controls are the transferable part of the work. Each result below appeared in a draft of this document, each was destroyed by a control built afterwards, and each is recorded with the corrected number.

**Retired: "resistance keeping ampicillin activity, area under the curve 0.412."** This compared 38 resistance substitutions the assay calls neutral against ~2,263 other substitutions the assay also calls neutral. Both groups are defined as identical on the only axis the experiment measures, so no predictor could have separated them. *Caught by the assay-as-predictor control*, which scored **the measured assay itself at 0.501** on the same comparison. A comparison on which ground truth scores at chance cannot be evidence about a model. **Corrected approach:** the full 58-substitution set replaced it as the analysis set.

**Retired: "variant level, additive scoring, 0.456."** Catalogued variants often pair a destabilising resistance change with a stabilising suppressor, and summing their scores lets the two cancel. *Caught by mutation-count stratification*, which exposed a dose-response the assay does not share:

| Mutations per variant | n | Model | Measured assay |
|---|---|---|---|
| 1 | 21 | 0.643 | 0.784 |
| 2 | 34 | 0.497 | 0.863 |
| 3 or more | 61 | 0.390 | 0.860 |

The model degrades monotonically with each summed term while the assay stays flat — the signature of additive cancellation, driven largely by M182T at +6.57 appearing in 24 variants. **Corrected approach:** all analysis moved to the substitution level, where no summation occurs.

**Retired: "resistance substitutions are positionally clustered."** Sequence index scored 0.593 on resistance, which we attributed to clustering of resistance positions. *Caught by testing the claim against the right null.* Resistance positions are **not** clustered: mean nearest-neighbour spacing is 3.31 residues against 3.60 expected under uniform draws from the same frame (permutation p = 0.246), and the distributional test is also non-significant (p = 0.054). The error was in the comparison, not the arithmetic — the baseline scores resistance against **neutral**, so the relevant question was never "versus uniform". **Corrected explanation:** a *location shift*. Resistance substitutions sit on average 24 residues further along the sequence than neutral ones (p = 0.021), and a monotone index converts a location shift into area under the curve without any clustering at all.

**Retired: "entropy 0.647 and active-site proximity 0.724 separate resistance from neutral."** Both are per-position quantities scored at the substitution level. *Caught by recomputing at the position level*, where they fall to **0.492 [0.388, 0.595]** and **0.558 [0.461, 0.656]**, both spanning chance. Two supporting observations confirm it rather than merely accompany it: entropy at resistance and neutral positions is indistinguishable (1.320 against 1.303 nats, p = 0.953), and the measured assay shows the same shift (0.667 → 0.491), which a real biological signal would not. **Corrected numbers:** the position-level column of the table in section 5.1 throughout.

**Retired: "the artefact inflates area under the curve by about +0.155."** This was the headline of the draft written immediately after the position-level correction. It is true of TEM's entropy and of nothing else. *Caught by the SHV replication*, which found a mean displacement of **+0.019** across per-residue predictors where TEM gave +0.115, and by TEM's own spread within families (−0.124 to +0.176 across 17 predictors). The displacement is predictor-specific and family-specific. **Corrected claim:** the artefact is characterised by its structure — a two- to four-fold amplification of the spread between predictors, directed away from chance — and never by a single number.

### Also corrected, at the level of method rather than result

- **A leaking control.** Caliper matching on distance returned 0.622 for distance itself, where 0.500 is required; leakage was +0.020 at a 1 Å caliper, +0.122 at 3 Å and +0.170 at 5 Å, because a window centred on a residue collects more comparators from the more densely populated side. Replaced by residualisation, which is exactly calibrated and asserts it in code before any result is read.
- **Intervals that were too narrow.** Substitution-level bootstraps treated correlated observations as independent; position-clustered resampling widens the per-position predictors' intervals by 1.3–1.4×.
- **An equivalence claim that was never tested.** "Statistically indistinguishable from the assay" (p = 0.88) was replaced by a two one-sided test against a pre-specified 0.05 margin: no significant difference, **underpowered to establish equivalence**, consistent with gaps as large as 0.140.
- **A direction asserted rather than read.** A draft script claimed resistance positions carry lower entropy while printing numbers showing the opposite; the direction is now computed from the data.

---

## 10. Limitations, stated plainly

1. **Two protein families, not three.** TEM and SHV. CTX-M was excluded because it has no narrow-spectrum baseline, and the catalogue contains no substitute: TEM and SHV are the only class A families in the snapshot with both phenotype classes. The artefact is therefore replicated once, in one independent family, and the CTX-M work is a numbering warning rather than coverage.
2. **Small positive sets, and the floor did not improve.** 39 resistance residues in TEM, 28 in SHV. The minimum detectable area under the curve is roughly 0.64 and 0.663 respectively, so these are **no evidence of discrimination, not evidence of none**. We predicted in advance that a second family would tighten the floor; it did not, because SHV's catalogue concentrates on a few residues. This belongs beside the headline, not in a footnote.
3. **Mismatched evidence types.** Resistance labels come from curated databases; neutral and loss-of-function labels come from one assay under one selection condition.
4. **Possible curation circularity.** Database annotations may in part derive from predictors rather than measured phenotype. The evidence-tier split in section 5.4 addresses this for the structural finding and refutes it there, but cannot exclude it generally.
5. **No cephalosporin fitness measurement.** The single most valuable addition would be a deep mutational scan under cephalosporin selection. Every negative result here is consistent with the information simply being absent from the data we have.
6. **The surviving positive finding rests on ten residues.**
7. **SHV's predictor set is smaller.** 14 against TEM's 17; semantic change was not run for SHV because it needs roughly four hours of forward passes and displaced least of any TEM predictor. TEM is reported on the matched 16-predictor set alongside the full one, and the matched figures are the stronger of the two.
8. **One repair we applied ourselves.** CTX-M's numbering was corrected by imposing a convention the deposited structure does not implement. The evidence is strong and independent of the names that motivated it, but it is a choice, not a reading.
9. **Gap invariance is now a narrower claim.** The earlier finding that a predictor's shortfall against the assay is more stable than its absolute score was computed at the substitution level across all predictors. For the seven per-position predictors those gaps inherit the same weighting bias, so the claim is restricted to per-substitution predictors, where it still holds. It is not allowed to escape the correction that retired the others.

---

## 11. Files

```
scripts/amr/
├── verify_numbering.py    Gate A: derives and checks the Ambler mapping from 1BTL
├── fetch_variants.py      BLDB + NCBI -> derived mutation lists
├── build_labels.py        fitness threshold, labels, model scores
├── analyze.py             the three original hypotheses, bootstrap intervals
├── control_dms.py         the assay-as-predictor control   <- retired 0.412
├── gap_test.py            paired and unpaired significance tests on the gaps
├── stratify.py            mutation-count stratification    <- retired 0.456
├── passenger_check.py     standalone vs co-occurring evidence split
├── suppressors.py         the stability finding and the protein-wide top-20 list
├── semantic_change.py     Hie et al. semantic change, 5,434 full forward passes
├── pfam_conservation.py   PF13354 baseline, Henikoff-weighted
├── esm2_control.py        ESM-2 650M, a second architecture
├── esmc600_control.py     ESM Cambrian 600M, a third scale point
├── naive_baselines.py     BLOSUM62, charge, hydropathy, volume, sequence index
├── structure_distance.py  alpha-carbon distance to the catalytic serine from 1BTL
├── comparison_table.py    all predictors, all comparisons, the generalised gap
├── table_followup.py      circularity, alignment-only dissociation, gap ratios
├── phase2b.py             clustered bootstrap, matching, stratification, equivalence
├── phase2c.py             evidence tiers, geometry everywhere, model-over-structure
├── phase2d.py             the calibrated structural control  <- retired the caliper
├── phase2e.py             the position-level correction      <- retired 0.647 / 0.724
├── figures.py             the original figure set
├── figures_phase2b.py     the corrected figure set
├── phase4_gate.py         Gate A for CTX-M and SHV, derived per family  <- blocking
├── phase4_ctxm_numbering.py  cross-family concordance test and the CTX-M repair
├── phase4_shv_data.py     SHV variants -> derived substitutions -> labels
├── phase4_shv_predictors.py  three model scans plus every baseline for SHV-1
├── phase4_shv_analyze.py  the SHV paired table
├── phase4_synthesis.py    cross-family synthesis and the pre-registered verdicts
└── figures_phase4.py      the cross-family figure
src/amr.py                 mapping, landmarks, parsing, the shared bootstrap
src/cluster_stats.py       clustered bootstrap, matching, residualisation, equivalence
results/amr/
├── phase2e.json              THE RESULT: position-level areas under the curve
├── phase2e_resistance.csv    the central table in machine-readable form
├── phase2d.json              control calibration and geometry-removed values
├── phase2c.json              the three decision checks
├── phase2b.json              every cell with both interval types
├── comparison_table.csv      substitution-level table (superseded for per-position)
├── structure_distance.csv    distance to Ser70 for every residue
├── semantic_change.csv       semantic change for all 5,434 substitutions
├── esmc_600M.csv, esm2_650M.csv, pfam_conservation.csv, naive_baselines.csv
├── phase4_preregistration.json  committed to main BEFORE any Phase 4 number existed
├── gate_a_shv.json, gate_a_ctxm.json   per-family numbering gates
├── ctxm_numbering_case_study.json      the concordance test and the repair
├── phase4_shv_table.csv, phase4_shv.json   the SHV paired table
├── phase4_synthesis.json        cross-family synthesis and P1-P4 verdicts
├── fig_cross_family.png         the replication figure
├── fig_unit_of_analysis.png     MAIN FIGURE
├── fig_resistance_vs_lof.png     the dissociation
├── fig_evidence_tiers.png        the surviving finding
└── fig_positional_clustering.png why the sequence index scored 0.593
```

Run order — Gate A first, always; each step is cached:

```powershell
.\.venv\Scripts\python.exe scripts\amr\verify_numbering.py
.\.venv\Scripts\python.exe scripts\amr\fetch_variants.py
.\.venv\Scripts\python.exe scripts\amr\build_labels.py
.\.venv\Scripts\python.exe scripts\amr\structure_distance.py
.\.venv\Scripts\python.exe scripts\amr\naive_baselines.py
.\.venv\Scripts\python.exe scripts\amr\pfam_conservation.py
.\.venv\Scripts\python.exe scripts\amr\esm2_control.py
.\.venv\Scripts\python.exe scripts\amr\esmc600_control.py
.\.venv\Scripts\python.exe scripts\amr\semantic_change.py     # ~2.5 hours, resumable
.\.venv\Scripts\python.exe scripts\amr\comparison_table.py
.\.venv\Scripts\python.exe scripts\amr\phase2b.py
.\.venv\Scripts\python.exe scripts\amr\phase2c.py
.\.venv\Scripts\python.exe scripts\amr\phase2d.py
.\.venv\Scripts\python.exe scripts\amr\phase2e.py             # the corrected result
.\.venv\Scripts\python.exe scripts\amr\figures_phase2b.py
```

Phase 4, the replication. Gate A blocks everything after it:

```powershell
.\.venv\Scripts\python.exe scripts\amr\phase4_gate.py              # must pass first
.\.venv\Scripts\python.exe scripts\amr\phase4_ctxm_numbering.py
.\.venv\Scripts\python.exe scripts\amr\phase4_shv_data.py
.\.venv\Scripts\python.exe scripts\amr\phase4_shv_predictors.py    # three model scans
.\.venv\Scripts\python.exe scripts\amr\phase4_shv_analyze.py
.\.venv\Scripts\python.exe scripts\amr\phase4_synthesis.py
.\.venv\Scripts\python.exe scripts\amr\figures_phase4.py
```

Only `semantic_change.py`, `esm2_control.py` and `esmc600_control.py` run a model; everything else reads cached scores.

---

## 12. In the web application

The case study is the third view in the sidebar of `app.py`: **"Case study: where the scanner fails"**. It reads the saved tables, so it opens instantly and needs no model run.

| Tab | What it shows |
|---|---|
| **The blind spot** | Leads with the unit-of-analysis artefact: the paired table of all 17 predictors by position and by substitution, the corrected headline, and the expandable record of all four retired results |
| **Score by class** | Model predictions beside laboratory measurements for the same four groups, with the threshold choice explained |
| **The mechanism** | The entropy landscape by residue, with catalytic and resistance positions marked, and the position-level test that shows entropy does not separate them |
| **Stability finding** | The suppressor result, which is a substitution-level observation and is unaffected by the correction |
| **Catalogued variants** | BLDB variants with additive scores, filterable by phenotype class |
| **The numbering gate** | Gate A, plus a live Ambler converter that refuses 239 and 253 and flags catalytic residues |

No inflated figure appears anywhere in the application outside its retirement note. The page is framed throughout as evidence about predictors, not as a resistance lookup, and carries the project's standard research-tool notice.

---

## 13. Figures

**`fig_unit_of_analysis.png` — the main figure.** All seventeen predictors, substitution-level value against corrected position-level value with its interval. The point is visual: the blue points spread across the axis, the red ones collapse onto chance, and the per-position predictors carry the largest shifts. The uniformity the eye looks for is absent, which is itself the finding — the displacement scales with how far from chance the substitution-level value sat.

**`fig_resistance_vs_lof.png` — the dissociation.** Each predictor placed by its resistance area under the curve against its loss-of-function value, both at the position level. Nothing rises above chance horizontally; almost everything is strong vertically. The six language-model readouts are ringed as one group rather than labelled individually, because they land on top of one another.

**`fig_evidence_tiers.png` — the surviving finding.** Left: every resistance residue's distance to the catalytic serine, split by evidence tier against the neutral reference — ten standalone residues sit low, thirty-two co-occurring residues are distributed exactly like the 181 neutral ones. Right: the two areas under the curve with intervals, annotated with the residue counts so the fragility is visible rather than stated.

**`fig_cross_family.png` — the replication.** TEM and SHV side by side, every predictor
shown twice: blue for the by-substitution value, red with its interval for the honest
by-residue one. The shape is the same in both panels — blue scattered widely, red collapsed
onto chance — and SHV's panel adds the sign split, with log-ratios pulled left of chance and
entropies pushed right. CTX-M has no panel, and the figure says why on its face rather than
leaving a reader to assume three families were covered.

**`fig_positional_clustering.png` — the retired clustering claim.** Left: the cumulative distributions showing the location shift that actually drives the positional baseline. Right: the permutation null for nearest-neighbour spacing, with the observed value sitting inside it.

The original figure set (`fig_roc_curves.png`, `fig_score_by_class.png`, `fig_entropy_landscape.png`, `fig_suppressors.png`, `fig_mutation_count.png`) is retained. The first three display substitution-level quantities superseded by section 5.1 and are kept as the record of the retired analysis; `fig_mutation_count.png` remains the evidence for the second retirement.
