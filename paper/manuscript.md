# Counting substitutions instead of residues inflates variant-effect evaluations: a replicated artefact, and a negative result on antimicrobial resistance in class A beta-lactamases

---

## 1. Abstract

Variant effect predictors are increasingly proposed for antimicrobial resistance surveillance
and clinical triage. We evaluate zero-shot protein language model readouts on this task in
class A beta-lactamases and report two results: a methodological artefact that inflates such
evaluations, and a negative result that only becomes visible once the artefact is removed.

Seven of the seventeen predictors we test assign **one value per residue** — model entropy,
alignment column entropy, sequence index, distance to the catalytic serine. Scored per
*substitution*, as is conventional, these appeared to work: per-position entropy separated
resistance from neutral substitutions in TEM-1 at 0.647 and outperformed the standard
masked-marginal log-ratio at 0.528. Recomputed per *residue*, the correct unit for a score
constant within a residue, entropy falls to **0.492 [0.388, 0.595]** and **no predictor
separates resistance residues from the rest** — not three protein language models in two
readouts each, not alignment conservation, not amino-acid chemistry, not structural
proximity, and not a deep mutational scanning assay.

The artefact's magnitude is predictor-specific and family-specific, so it cannot be published
as a correction factor. What is stable, and what replicated, is its **structure**: counting
substitutions **amplifies the spread between predictors two- to four-fold** — 2.11× in TEM,
3.67× in SHV, 2.65× for TEM on the predictor set matched to SHV — displacing each predictor
away from chance in whichever direction it already leans, while the honest by-residue values
cluster at chance in both families (means 0.494 and 0.541). The displacement tracks a
predictor's own by-substitution value at r = +0.881 in TEM and **r = +0.965 in SHV**, where it
drives all three log-ratios below chance and lifts all three entropies above it — ruling out a
constant offset twice, in independent families.

**Scope.** The artefact was replicated in **one** independent family (SHV), with predictions
committed to version control beforehand; one of four pre-registered predictions was falsified
and is reported as such. A third family, CTX-M, was excluded: it has no narrow-spectrum
baseline, and it raised a numbering conflict reported separately as a methods warning rather
than as coverage.

**Power.** These are **no-evidence-of-discrimination results, not evidence of none.** With 39
resistance residues in TEM and 28 in SHV, the minimum detectable area under the curve is
roughly 0.64 and 0.663. We predicted in advance that a second family would tighten this
floor; it did not.

**Recommendation.** A reader who takes one thing from this paper should take this: **when a
predictor is constant within a residue, evaluate it on residues, and split
cross-validation folds by residue rather than by substitution.** A position-clustered
bootstrap is not a substitute — it widens the interval and leaves the point estimate wrong.

---

## 2. Introduction

Antimicrobial resistance is among the largest infectious-disease burdens in global health,
and beta-lactams — penicillins and cephalosporins — remain the most prescribed antibiotic
class. Resistance to them is driven chiefly by beta-lactamases, bacterial enzymes that
hydrolyse the drug's four-membered beta-lactam ring. TEM-1, the archetype, handles
penicillins; a small number of amino-acid substitutions convert it into an extended-spectrum
beta-lactamase that also destroys third-generation cephalosporins. Those substitutions do not
break the enzyme. They extend what it can do.

That distinction is the problem this paper is about. Zero-shot variant effect predictors —
protein language models scored without task-specific training — are now proposed for
surveillance and triage, on the strength of strong benchmark performance. But the question
such a model answers is *how unlikely is this sequence under evolution?*, which is a proxy
for *does this break the protein?* Gain of a new substrate is a different question, and
there is no reason in principle why evolutionary likelihood should answer it.

Testing that empirically requires care, because the data has a shape that invites a specific
mistake. Resistance substitutions are catalogued by clinical surveillance databases, which
record them unevenly: a handful of residues accumulate many catalogued variants while most
accumulate none. Meanwhile several of the most natural predictors — conservation, entropy,
solvent accessibility, distance to an active site — are properties of a **residue**, not of a
substitution. Evaluating a per-residue score against a per-substitution label set weights each
residue by how many catalogued variants it happens to have, which is a property of the
catalogue rather than of the predictor.

We show that this inflates evaluations substantially, that its structure replicates across
two independent protein families, and that removing it eliminates the apparent ability of any
predictor we tested — including a laboratory assay — to identify which residues host
resistance mutations. We lead with the artefact rather than the null because the artefact
transfers: it applies to any variant-effect study that scores a position-level quantity
against substitution-level labels, in any organism.

---

## 3. Related work

### 3.1 Protein language models applied to drug resistance

The framework we test descends from Hie et al.'s treatment of protein evolution as language,
in which a mutation is scored on two axes: **grammaticality**, the model's likelihood for the
mutant, and **semantic change**, the distance the whole-sequence embedding moves. Their
combined score, CSCS, ranks a candidate highly when it is both plausible and semantically
distant. It was introduced for viral immune escape — gain of function that preserves fitness,
structurally the same problem as acquiring a new antibiotic substrate.

The most direct precedent for our study is Tso's MEng thesis, *Language Models Predict Drug
Resistance from Complex Sequence Variation* (MIT EECS, June 2021, advised by Bonnie Berger).
It extends the same semantics-and-grammar framing from viral escape to drug resistance and
reports validation against known resistance mutations in HIV-1 protease, HIV-1 reverse
transcriptase and *Escherichia coli* beta-lactamase. It is a **positive** result on the same
protein family on which we report a negative one, using a method whose second axis we test
directly.

Three things distinguish our study. We give them in order of the weight they carry.

**First, the unit of analysis.** This is the methodological subject of our paper and it bears
on how any such validation should be read. An evaluation that scores a per-residue quantity
against catalogued resistance substitutions, counting substitutions as independent
observations, is exposed to the artefact characterised in section 5, because catalogued
variants cluster unevenly across residues. We were unable to retrieve the thesis's full text
to determine whether its evaluation meets that condition. The repository record reports only
that predictions were validated against known resistance mutations; the PDF itself could not
be obtained, with four requests across two URL forms returning HTTP 429 rate-limit responses
from DSpace (November 2026). We therefore make **no claim** about this specific
work, and record the disagreement as unresolved rather than settled in our favour. We note
only that per-mutant semantic change is not itself a per-residue quantity, though
substitutions at one residue remain strongly correlated under it.

**Second, the readout.** We do not treat the model as a single score. We separate the
masked-marginal log-ratio from per-position entropy and evaluate them independently, which
matters: in TEM they dissociate, the log-ratio stronger on loss of function and entropy
apparently stronger on resistance. That dissociation is what first looked like a finding and
later proved to be an artefact — but it is visible at all only if the readouts are separated.

**Third, a direct test of the semantic-change axis.** Semantic change is the axis the CSCS
framework adds to likelihood, and the one most plausibly suited to gain of function. We
compute it for all 5,434 single substitutions of TEM-1 and find it **below chance**: 0.405
counting substitutions, 0.356 counting residues — the only predictor in our study whose
interval excludes 0.5 from below. CSCS reaches 0.383. The direction is interpretable rather
than merely negative. Resistance substitutions must leave a working enzyme behind and are
therefore conservative in embedding space (mean semantic change 0.399, against 0.423 for
neutral and 0.546 for loss-of-function substitutions; resistance against neutral p = 0.018),
so a method built to detect large semantic shifts ranks them below average by construction.

### 3.2 Variant effect predictors underperform on gain of function

Our negative result is not isolated. A consistent literature finds predictors doing worse on
gain-of-function and dominant-negative variants than on loss of function — the same asymmetry
we observe within a single bacterial enzyme.

Gerasimavicius, Livesey and Marsh (MRC Human Genetics Unit, Edinburgh) benchmarked 41
predictors across ClinVar and gnomAD variants and reported a **nearly universal
underperformance on non-loss-of-function mutations**; for the stability predictor FoldX,
loss-of-function areas under the curve exceed non-loss-of-function ones by 0.10 to 0.15.
Their 2025 preprint pushes further with a deliberately knowledge-based baseline: **SPDV**,
the spatial distance from a residue to the nearest known pathogenic variant in the AlphaFold2
structure. Benchmarked against 72 predictors over 849 autosomal dominant disease genes, SPDV
is strongest exactly where learned methods are weakest, reaching a 67.5 per cent mean win
rate on gain-of-function genes against 51 per cent on loss-of-function genes.

That result is a close methodological cousin of ours and deserves to be stated as such. A
geometric measure requiring no model competes with 72 predictors on gain of function, much as
distance to the catalytic serine outscored every language-model readout in our
substitution-level analysis — before falling from 0.724 to 0.558 under the correct unit.

**SPDV satisfies the per-residue half of our exposure condition, by the authors' own
description.** They state that "as a position-level metric, all variants at a given position
are annotated with the same SPDV value, regardless of underlying classification", and
evaluate by per-gene ROC analysis over individual variants. That is structurally the same
configuration as our entropy: a position-level score scored at the variant level. The second
half of the condition — uneven clustering of the positive class across residues — is not
something we can verify in their data, but it is close to the premise of the metric itself,
which exists because pathogenic variants concentrate in three-dimensional hotspots. The
authors do address a related concern, excluding a scored position from its own distance
calculation so that positions are "not influenced by their own classification", which handles
circularity but is a different issue from the weighting we describe.

We therefore do **not** assert that their result is affected. We state that the structural
condition for exposure is met and that the question is worth their checking.

The pharmacogenomics literature supplies the sharpest parallel, and we think it has not been
named. In an evaluation of star alleles, distinguishing increased-function from
normal-function alleles was the weakest task of all, at a mean area under the curve of
**0.413** — *below chance*. Our semantic change result is 0.356, also below chance. Two
independent fields, with unrelated data and unrelated predictors, find gain-of-function
prediction pointing **backwards** rather than merely failing. That is a stronger and more
specific claim than "underperformance", and it suggests the methods are not uninformative
about gain of function but systematically anti-correlated with it — plausibly because every
such method is calibrated on disruption, and gain of function requires its absence.

The APF2 benchmark of 28 predictors over 530 pharmacogenetic missense variants makes the
limitation explicit in its design, predicting quantitative effects only for reduced function.
Gene-specific supervised models do far better where they exist: GABA-A receptor models reach
0.863–0.946 for gain- and loss-of-function classification where genome-wide predictors manage
0.495 for LoGoFunc and 0.559–0.755 for evo2.

Our contribution relative to this literature is threefold. The setting is orthogonal — a
bacterial enzyme with labels from clinical surveillance catalogues rather than human disease
genes with labels from ClinVar — so the asymmetry does not depend on human variant curation.
We include a **laboratory assay as a predictor**, which also fails (0.491 by residue),
locating the failure in the information available rather than in the models. And we show that
an unknown fraction of reported performance in evaluations of this shape can be a counting
artefact rather than signal.

### 3.3 Supervised phenotype prediction on beta-lactamases

Supervised models trained on labelled beta-lactamase variants perform well. This does not
threaten our claim; it sharpens it.

Sequence-based supervised prediction of TEM phenotype has a long history, from Abriata et
al.'s nearest-neighbour predictor over 182 annotated TEM variants to network models of TEM
mutations coevolving under antibiotic selection, which assigned a single major phenotype class
to 380 of 405 natural and laboratory-evolved TEM sequences, 201 of them extended spectrum.
Clinical machine learning on susceptibility data reaches higher, with XGBoost reported at an
area under the curve of 0.97 and accuracy 0.93 for extended-spectrum confirmation — a
different task on different data, predicting from measured phenotype rather than sequence.

*A caveat on two works we could not verify.* We were unable to locate either a sequence-based
TEM phenotype classifier reporting 97.6 per cent accuracy or a LoRA-fine-tuned ESM-2 model for
TEM-52 in any indexed source. Both may exist in venues our search did not reach. We do not
cite them, and the comparison below is made against supervised work we could retrieve.

The distinction that matters is between **learning a catalogue** and **reading evolutionary
constraint**. A supervised model trained on annotated TEM variants can reach high accuracy by
learning which residues and which substitutions appear in extended-spectrum variants — a
legitimate and useful capability. A zero-shot evolutionary score has no access to the
catalogue and must infer phenotype from sequence constraint alone. Our result says the
constraint does not contain it, and — through the assay's equal failure — that ampicillin
fitness does not contain it either.

Supervised work is also where our warning applies most sharply. A classifier trained and
evaluated on catalogued resistance substitutions inherits the same uneven distribution across
residues that produced our artefact: in TEM, resistance residues contribute 1.36 labelled
substitutions each against 9.32 for the comparison class, and the count per residue correlates
−0.56 with distance to the catalytic serine (p = 0.0002). Any evaluation treating those
substitutions as independent — including cross-validation that splits on substitutions rather
than residues — measures partly the shape of the catalogue.

### 3.4 Interpretability, and where this work could go next

Our results are behavioural: they say what the readouts do, not why. Sparse autoencoders offer
the most promising route to the missing explanation. InterPLM (Simon and Zou, *Nature Methods*
2025) trains sparse autoencoders on ESM-2 embeddings and recovers thousands of interpretable
features corresponding to binding sites, structural motifs and functional domains, and related
work shows such features can steer generation toward specific structural motifs.

Work applying this to beta-lactamases exists but is early. A recent preprint and accompanying
San José State University thesis apply an InterPLM sparse autoencoder and ProtoMech
cross-layer transcoders to ESM-2 (8M parameters), asking whether features separate class A
from class B beta-lactamases. They report the class A concept **distributed across nodes in
layers 4 and 6 rather than localised to one**, and propose a validation framework under which
several individually strong nodes fail, so that no single node defines class A. The authors
note the 8M model is small and larger models may yield cleaner features.

---

## 4. Methods

### 4.1 Overview

All scoring is zero-shot masked-marginal. For a sequence of length *L*, each position is
masked in turn and the model's log-probabilities over the twenty amino acids are recorded,
giving an *L* × 20 matrix from which two readouts are derived: the **log-ratio**
log *P*(mutant) − log *P*(wild type), per substitution, and the **Shannon entropy** of the
position's distribution, per residue. Models: ESM Cambrian 300M and 600M, and ESM-2 650M —
three models across two architectures. Each model's token offset is verified empirically
against its own tokenizer before any scoring, by asserting that every residue of the sequence
appears at the expected index; an unchecked offset corrupts every number silently.

Baselines: Pfam PF13354 conservation and column entropy (Henikoff position-based weights, to
prevent redundant sequencing effort from dominating the frequencies); BLOSUM62; absolute
change in formal charge, Kyte–Doolittle hydropathy and side-chain volume; sequence index; and
alpha-carbon distance to the catalytic serine. Semantic change (L1 displacement of the
mean-pooled final-layer embedding) and CSCS were computed for TEM across all 5,434
substitutions, requiring one full forward pass each.

### 4.2 Gate A: proving the residue numbering before computing anything

Class A beta-lactamase residues are numbered by a **structural convention** (Ambler
numbering), not by sequence position, and the offset is not constant. This is a contribution
rather than a preliminary, because getting it wrong fails silently.

For each family independently, the mapping is **derived** from that family's own crystal
structure, which is deposited in the Ambler convention, and is never inherited:

1. the structure is aligned to the family's reference sequence and must be near-identical;
2. all eight conserved class A landmarks must land on the correct amino acid — the catalytic
   serine (70), the lysine of the SxxK motif (73), the SDN loop (130–132), the omega-loop
   glutamate (166) and the KSG box (234, 236);
3. Ambler numbers absent from that family's scheme are identified explicitly;
4. an external check: variants whose defining substitutions are named in Ambler numbering in
   the literature must come out with those names when our derived mutations are mapped.

**TEM.** Numbers 239 and 253 do not exist; the offset steps +2 / +3 / +4. The gate justified
itself immediately: of 4,996 single mutants in the deep mutational scan, **4,996 match under
sequence numbering but only 247 (5 per cent) under Ambler numbering**. The wrong convention
would have produced a complete, plausible table with 95 per cent of rows mislabelled and no
error anywhere.

**SHV.** Derived from 1SHV, which is **100.0 per cent identical** to SHV-1 over 265 alpha
carbons. Numbers 239 and 253 are again absent, but the offsets are **+4 / +5 / +6** (sequence
22–234 → Ambler 26–238; 235–247 → 240–252; 248–286 → 254–292) — different from TEM's, so
reusing the TEM mapping would have displaced every SHV residue by two. All eight landmarks
pass. The external check passes: SHV-2 derives as **G238S** and SHV-5 as **G238S + E240K**,
matching the literature. In sequence numbering those same changes are G234S and G234S/E235K.

### 4.3 CTX-M: a numbering case study

CTX-M was intended as a second replication and provides neither a replication nor a null.

It has **no resistance contrast**: every phenotyped CTX-M entry in the snapshot is `2be`
(168 of 168, functional information uniformly "ESBL"). The family *is* the extended-spectrum
phenotype, so no narrow-spectrum baseline exists within it. It is also five subfamilies at
roughly 70–80 per cent identity, so mutations derived against one reference return phylogeny;
work was confined to CTX-M-1-like (137 entries).

Its gate failed instructively. Deriving from 4HBT gave a structure 98.1 per cent identical to
CTX-M-1, a clean single-segment offset and **all eight landmarks correct** — and CTX-M-15's
defining substitution came out as D239G where the literature says D240G, with CTX-M-32
identical. Everything from residue 239 upward was displaced by one, because **4HBT is
deposited with continuous numbering** while the convention omits 239 and 253. The error passes
every landmark check because all eight landmarks sit at or below residue 236.

Imposing the skips because they produce the expected answer is not evidence, so the repair was
tested against a criterion with no free parameters. The Ambler scheme exists so that
equivalent residues across class A enzymes carry the same number, making cross-family
numbering concordance a test independent of any variant name:

| Hypothesis | vs TEM-1 | vs SHV-1 |
|---|---|---|
| 4HBT as deposited | 68.8% | 70.0% |
| with 239 and 253 omitted | **88.1%** | **80.5%** |

Both independent comparisons improve (+0.192, +0.105). The control establishes the ceiling:
**TEM-1 against SHV-1 agrees on 263 of 263 aligned residues (100.0 per cent)**, two mappings
derived independently from different structures and reference sequences. After repair,
CTX-M-15 and CTX-M-32 both read D240G. **This remains a repair we applied, not one the
deposited structure supports.**

### 4.4 Curation and label derivation

Resistance variants come from the Beta-Lactamase DataBase class A catalogue, cached as a
dated snapshot so the analysis is reproducible against it. **Mutation lists are derived by
comparing each variant's amino-acid sequence with the family reference, never scraped**, and
then mapped through the family's Gate A function. Variants whose length differs from the
reference carry indels and cannot be described as substitutions; they are counted and
excluded. Phenotypes follow Bush–Jacoby groups, with curator uncertainty flags preserved
rather than resolved. Resistance is `2be` or `2ber`.

For TEM, neutral and loss-of-function labels come from the Stiffler deep mutational scan.
The boundary is the **trough of the kernel density between the two modes of the fitness
distribution**, at −0.953 — not the median and not a round number — stable to within 0.1
across bandwidths 0.08 to 0.20; substitutions within ±0.15 of the trough are labelled
ambiguous and excluded, giving 2,536 loss-of-function, 2,301 neutral and 159 excluded.

SHV has no equivalent assay, so its comparison is resistance against all other residues. This
is deliberate: the artefact concerns the unit of analysis and does not require an assay, so
the replication can run in a family that has none.

### 4.5 Pre-registration

Predictions P1–P4 with explicit falsification conditions were written to
`results/amr/phase4_preregistration.json` and **committed before any CTX-M or SHV quantity
was computed** (commit `98a4943`, merged to the main branch). One prediction was falsified and
is reported as falsified.

### 4.6 Controls

- **Assay-as-predictor.** Every comparison is re-run with measured laboratory fitness in
  place of the model score, same labels and same code. A comparison on which ground truth
  scores at chance cannot be evidence about a model.
- **Position-clustered bootstrap.** Substitutions at one residue are not independent;
  resampling residues rather than substitutions widens per-residue predictors' intervals by
  1.3–1.4×. It corrects the interval and **not** the point estimate — which is why it does
  not address the artefact.
- **Position matching and sequence-block stratification**, restricting comparisons to nearby
  or co-located residues.
- **Calibrated structural control.** Caliper matching on distance proved invalid: it returned
  0.622 for distance against itself where 0.500 is required, leaking +0.020 at 1 Å, +0.122 at
  3 Å and +0.170 at 5 Å, because a window centred on a residue draws more comparators from the
  more densely populated side. It was replaced by **residualisation** — fitting and removing
  the smooth dependence on distance, using no labels — which returns exactly 0.500 for
  distance and any monotone function of it, asserted in code before any result is read.
- **Evidence tiering.** Resistance substitutions are split into those with independent
  single-mutation evidence and those seen only alongside other mutations.
- **Equivalence testing.** Non-significant differences are reported as two one-sided tests
  against a pre-specified 0.05 margin rather than as equivalence.
- **Paired gap statistic.** Differences against the assay are computed on identical samples
  with a paired bootstrap.

---

## 5. Results

### 5.1 The central exhibit: the same predictors, two units

Every predictor is scored twice on the same data. **By substitution**: positives are
catalogued resistance substitutions, negatives every other substitution at a residue carrying
none. **By residue**: positives are residues carrying at least one catalogued resistance
substitution, negatives every other residue. For a predictor constant within a residue the
first is a curation-weighted version of the second; for a genuinely per-substitution predictor
the two answer different questions, and both cases are marked.

**TEM-1** — 39 resistance residues against 181 others:

| Predictor | By residue | By substitution | Shift |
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

\* per-residue predictor; for these the by-substitution figure is **invalid**, not merely a
different question.

**Every interval contains 0.5**, except semantic change, which is significantly below it.

**SHV-1** — 28 resistance residues against 221 others:

| Predictor | By residue | By substitution | Shift |
|---|---|---|---|
| ESMC-600M entropy \* | 0.585 [0.471, 0.691] | 0.610 | +0.025 |
| ESMC-600M log-ratio | 0.579 [0.459, 0.692] | 0.422 | −0.157 |
| ESM-2 650M entropy \* | 0.569 [0.463, 0.674] | 0.601 | +0.031 |
| ESMC-300M entropy \* | 0.561 [0.457, 0.663] | 0.590 | +0.029 |
| ESM-2 650M log-ratio | 0.555 [0.433, 0.675] | 0.402 | −0.153 |
| Active-site proximity \* | 0.553 [0.437, 0.664] | 0.591 | +0.037 |
| ESMC-300M log-ratio | 0.541 [0.428, 0.650] | 0.393 | −0.148 |
| Hydropathy change | 0.539 [0.425, 0.653] | 0.400 | −0.139 |
| Pfam entropy \* | 0.534 [0.420, 0.648] | 0.518 | −0.016 |
| Charge change | 0.527 [0.437, 0.618] | 0.585 | +0.058 |
| BLOSUM62 | 0.522 [0.409, 0.626] | 0.320 | −0.202 |
| Position in sequence \* | 0.518 [0.388, 0.643] | 0.527 | +0.009 |
| Pfam conservation | 0.500 [0.374, 0.626] | 0.377 | −0.124 |
| Volume change | 0.486 [0.372, 0.602] | 0.354 | −0.132 |

**All 14 intervals contain 0.5.** Across both families that is 31 predictor-family
combinations, none of which identifies which residues host resistance mutations.

### 5.2 Why the weighting does this

For a per-residue predictor, the by-substitution statistic is the by-residue one weighted by
how many labelled substitutions each residue contributes. Those weights are unbalanced and
not random. In TEM, resistance residues contribute **1.36** labelled substitutions each and
the comparison class **9.32**, while every residue offers the same 19 possible substitutions —
so the imbalance lies entirely in which are labelled. Crucially the count per resistance
residue correlates **−0.562 with distance to the catalytic serine (p = 0.0002)**: residues
near the active site carry more catalogued variants, so substitution-level counting converts
the shape of the catalogue into apparent discrimination for any distance-like predictor. SHV
shows the same structure, 1.18 against 19.00.

### 5.3 Cross-family synthesis

| | TEM (17) | TEM matched (16) | SHV (14) |
|---|---|---|---|
| displacement vs by-substitution value | r = +0.881 (p = 3×10⁻⁶) | r = +0.927 (p = 2×10⁻⁷) | **r = +0.965 (p = 2×10⁻⁸)** |
| spread: by substitution ÷ by residue | 2.11× | 2.65× | **3.67×** |
| mean by-residue area under the curve | 0.494 | 0.502 | 0.541 |
| mean shift, per-residue predictors | +0.115 | +0.125 | **+0.019** |

Two things follow, and they point in opposite directions.

**The mechanism replicates, and more strongly.** SHV supplies a confirmation TEM could not:
its six model readouts split cleanly by sign. All three entropies are pushed **above** chance
by the by-substitution analysis (0.561 → 0.590, 0.569 → 0.601, 0.585 → 0.610) and all three
log-ratios **below** it (0.541 → 0.393, 0.555 → 0.402, 0.579 → 0.422), from by-residue values
that are statistically indistinguishable from one another. A constant offset cannot produce
that. The artefact manufactures apparent anti-skill exactly as readily as apparent skill.

**The magnitude does not replicate.** The mean displacement across per-residue predictors is
+0.115 in TEM and only +0.019 in SHV. It is family-specific on top of being predictor-specific
(TEM's own range is −0.124 to +0.176), so it cannot be published as a correction factor and
must be recomputed per predictor and per dataset.

### 5.4 The positive control

The same predictors, same residues, same corrections, on loss of function in TEM (117
loss-of-function residues against 88 neutral): the measured assay reaches **0.999**, the
ESMC-300M log-ratio **0.899** and its entropy **0.890**, and all survive removal of structural
geometry (0.940, 0.815, 0.805). Combining any readout with distance adds +0.114 to +0.186 on
loss of function and nothing on resistance.

This is what makes the negative result interpretable. The pipeline, labels, bootstrap and
corrections all detect a strong effect when one is present. **The assay's failure on
resistance is the decisive observation**: a direct laboratory measurement on the same residues
also returns chance (0.491), so the failure cannot be attributed to the models. Ampicillin
fitness does not encode the gain of a new substrate.

### 5.5 Pre-registered verdicts

- **P1 — supported in direction, far weaker than TEM.** Mean shift across per-residue
  predictors +0.019 (SD 0.020, 5 of 6 positive) against TEM's +0.115.
- **P2 — supported, and stronger than in TEM.** r = +0.965 (p = 2×10⁻⁸), with the sign split
  above.
- **P3 — falsified.** The prediction was that the shift is larger where more substitutions
  share a position, with the condition recorded in advance: *falsified if the family with the
  more extreme imbalance shows the smaller mean absolute shift.* SHV has the more extreme
  imbalance (R = 0.062 against 0.146) and the smaller shift. The caveat, which does not rescue
  it: the families' negative sets are defined differently — assay-labelled neutral
  substitutions in TEM, all possible substitutions in SHV — so R does not measure the same
  quantity in both, and with two families the comparison was never inferential.
- **P4 — supported.** All 14 SHV intervals contain 0.5; best is ESMC-600M entropy at
  0.585 [0.471, 0.691].

### 5.6 What survives

One positive finding survives every correction. Splitting TEM's resistance residues by
evidence tier separates two populations the aggregate had blended: residues with independent
single-mutation evidence sit genuinely close to the catalytic serine (**11.3 Å** against
18.2 Å for neutral residues, area under the curve **0.848 [0.759, 0.924]**, n = 10), while
residues seen only alongside other mutations do not (18.0 Å, **0.502 [0.398, 0.608]**, n = 32).
Pocket enrichment decays with distance as a genuine active-site effect should: ×2.78 within
8 Å, ×2.23 within 10 Å, ×1.39 within 12 Å, ×1.17 within 15 Å.

This was run as a test of whether proximity predicted the **curator** rather than the biology.
A curation artefact predicts the opposite pattern, so that explanation is refuted. It rests on
ten residues and is reported as a hypothesis, not a predictor.

---

## 6. Discussion

**The unit of analysis is a design decision with a large, measurable effect, and the mistake
makes results look better.** That asymmetry is why it survives review. A study that
accidentally splits by substitution reports higher numbers than one that splits by residue,
and nothing in the output signals the difference. In our case it moved a headline from 0.647
to 0.492 and created an apparent dissociation between two model readouts that does not exist
at the residue level.

**What to do about it, concretely.** If a predictor assigns one value per residue —
conservation, entropy, solvent accessibility, predicted disorder, structural proximity,
distance to a functional site — then:

1. **Evaluate it on residues.** Aggregate labels to the residue and compute the statistic
   there.
2. **Split cross-validation folds by residue**, never by substitution, so that no residue
   appears in both training and test. We recommend residue-level splits as the default in
   this setting, with substitution-level splits treated as the choice requiring
   justification rather than the other way round.
3. **Do not rely on a clustered bootstrap to fix it.** Clustering corrects the interval and
   leaves the point estimate wrong; the bias is in the estimate.
4. **Report the spread between predictors.** A table whose predictors are spread two to four
   times more widely than the residue-level analysis would spread them is the visible
   signature of this artefact, and it is visible without recomputing anything.
5. **Calibrate every control against a quantity whose answer is known in advance.** Our
   distance-matching control was wrong for four drafts because nobody asked what it returned
   for distance itself.

**Gain-of-function prediction may be inverted, not merely weak.** The literature describes
predictors "underperforming" on gain of function. Two independent lines of evidence suggest
something more specific. In pharmacogenomics, distinguishing increased-function from
normal-function alleles reaches a mean area under the curve of **0.413**. In our study,
semantic change — the axis explicitly designed to detect functional change — reaches **0.356**
by residue, its interval excluding chance from below. Different organisms, different label
sources, different predictors, same direction. The mechanism we can observe directly in our
data supports a simple explanation: resistance substitutions are *less* disruptive than
average (mean semantic change 0.399 against 0.423 for neutral and 0.546 for loss of function),
because a resistance mutation that breaks the enzyme confers nothing. Every method calibrated
on disruption will therefore rank gain-of-function variants below average by construction, and
a predictor that is reliably backwards is a different object from one that is uninformative —
it has usable information in it, with the sign reversed, and it is more dangerous deployed
naively.

**A reason for the SPDV literature to check its own exposure.** SPDV is, by its authors'
description, a position-level metric evaluated per variant, which is the structural condition
we identify. Its strongest results are on gain-of-function genes, which is where our
equivalent measure also looked strongest before correction. We cannot inspect their data and
make no claim about their result. We note that the check is cheap: recompute per residue and
see whether the win rate holds.

**What we are not claiming.** That protein language models cannot predict resistance anywhere;
that structural proximity is useless; that these models are weak variant effect predictors.
They are strong on loss of function in this very protein, at every unit and after every
correction. The failure is specific to gain of function.

---

## 7. Limitations

1. **Two families, replicated once.** TEM and SHV. CTX-M was excluded and the catalogue
   contains no substitute: these are the only two class A families in the snapshot with both
   phenotype classes. The CTX-M work is a numbering warning, not coverage.
2. **Small positive sets, and the floor did not improve.** 39 resistance residues in TEM, 28
   in SHV; minimum detectable areas under the curve roughly 0.64 and 0.663. We predicted a
   second family would tighten this and it did not, because SHV's catalogue concentrates on a
   few residues. Every null here is bounded by that floor.
3. **Mismatched evidence types.** Resistance labels come from curated surveillance databases;
   neutral and loss-of-function labels come from one assay under one selection condition.
4. **Possible curation circularity.** Database annotations may partly derive from predictors
   rather than measured phenotype. The evidence-tier split addresses this for the structural
   finding and refutes it there, but cannot exclude it generally.
5. **No cephalosporin fitness measurement.** The single most valuable addition would be a deep
   mutational scan under cephalosporin selection. Every negative result here is consistent
   with the information simply being absent from the data available.
6. **The CTX-M repair is ours.** We imposed a convention the deposited structure does not
   implement. The evidence is strong and independent of the names that motivated it, but it is
   a choice, not a reading.
7. **Predictor sets differ across families.** 14 for SHV against 17 for TEM; semantic change
   was not computed for SHV. TEM is reported on the matched 16-predictor set alongside, where
   the figures are stronger.
8. **Equivalence is not established anywhere.** Non-significant differences are reported as
   underpowered; entropy's gap to the assay is consistent with differences as large as 0.140.

---

## 8. Future work

The results here are behavioural. They establish that the log-ratio and per-position entropy
behave differently on loss of function, that neither carries residue-level information about
resistance, and that entropy tracks distance from the active site (Spearman +0.54). They do
not say what the model is representing.

Sparse autoencoders are the natural next instrument, and the beta-lactamase work already done
with them contains the right caution. Applying InterPLM sparse autoencoders and cross-layer
transcoders to ESM-2 8M, that work finds the class A concept **distributed across layers
rather than localised to a single node**, and proposes a validation framework under which
several individually strong candidate nodes fail. Any feature-level account of our result must
clear that bar rather than reporting the first node that correlates.

The specific questions we would ask of such an account are three. What is entropy reading when
it tracks active-site distance — burial, catalytic constraint, or something else? Does any
feature respond to substrate specificity at all, as opposed to fold stability? And does the
sign inversion we observe in semantic change have a feature-level signature, which would turn
a behavioural curiosity into a mechanism.

A complementary and cheaper direction is a deep mutational scan of TEM-1 under cephalosporin
selection. Our strongest claim is that the information is absent from the data rather than
missed by the models, and that claim is directly testable by supplying the data.

---

### Sources consulted

- Tso, A. *Language Models Predict Drug Resistance from Complex Sequence Variation.* MEng thesis, MIT EECS, June 2021 (advisor B. Berger). <https://dspace.mit.edu/handle/1721.1/139217>
- Gerasimavicius, L., Livesey, B. J., Marsh, J. A. *Loss-of-function, gain-of-function and dominant-negative mutations have profoundly different effects on protein structure.* <https://www.biorxiv.org/content/10.1101/2021.10.23.465554v1.full>; *Nat. Commun.* 13 (2022) <https://www.nature.com/articles/s41467-022-31686-6>
- Gerasimavicius, L., Marsh, J. A. *A knowledge-based distance metric highlights underperformance of variant effect predictors on gain-of-function missense variants.* bioRxiv 2025. <https://www.biorxiv.org/content/10.1101/2025.07.23.666325v1.full>
- *Computational variant predictors for pharmacogenomics.* <https://pmc.ncbi.nlm.nih.gov/articles/PMC12971486/>
- *APF2: an improved ensemble method for pharmacogenomic variant effect prediction.* <https://www.nature.com/articles/s41397-024-00338-x>
- *Accurate prediction of gain- and loss-of-function variants in GABA-A receptors.* <https://www.medrxiv.org/content/10.64898/2025.12.03.25341551v1.full>
- *Homology-based variant-effect predictors break down on cytochrome P450 pharmacogenes.* <https://pmc.ncbi.nlm.nih.gov/articles/PMC13484531/>
- Abriata, L. A. et al. *Sequence–function–stability relationships in proteins: the case of TEM beta-lactamases.* FEBS Lett. 2012. <https://febs.onlinelibrary.wiley.com/doi/10.1016/j.febslet.2012.07.010>
- *Network models of TEM beta-lactamase mutations coevolving under antibiotic selection.* PLoS Comput. Biol. 2011. <https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1002184>
- *Rapid extended-spectrum beta-lactamase confirmation using machine learning on routine susceptibility results.* <https://pmc.ncbi.nlm.nih.gov/articles/PMC12075368/>
- Simon, E., Zou, J. *InterPLM: discovering interpretable features in protein language models via sparse autoencoders.* *Nat. Methods* 2025. <https://www.nature.com/articles/s41592-025-02836-7>
- *Towards mechanistic interpretability of antimicrobial resistance proteins using sparse autoencoders and cross-layer transcoders.* SJSU 2025. <https://scholarworks.sjsu.edu/etd_projects/1757/>
- *Mechanistic interpretability for protein language models: a validation framework.* bioRxiv. <https://www.biorxiv.org/content/10.64898/2026.05.29.727021v1.full>
