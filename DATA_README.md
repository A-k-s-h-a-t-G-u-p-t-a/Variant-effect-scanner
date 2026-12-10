# Variant Effect Scanner: Data Package

This package contains the data collected and produced for the project **"Zero-Shot Variant Effect Prediction and Exhaustive Mutational Scanning with Protein Language Models"**. All data was obtained from public sources between 9 and 11 October 2026. No model was trained; the protein language model was used as published.

## Summary

| Item | Amount |
|---|---|
| Proteins scanned | 35 proteins, 7,971 residues |
| Mutation effect predictions | 151,449 (every single amino acid substitution at every position) |
| Laboratory measurements used for validation | 9 ProteinGym experiments, 74,213 measured variants |
| Enzymes with experimentally proven functional sites | 25 proteins, 126 site residues |
| Predicted three-dimensional structures | 35 (AlphaFold) |
| Protein pairs compared | 595 |

## Data sources

| Source | What we took from it | How it was obtained | Licence and citation |
|---|---|---|---|
| **ProteinGym, version 1.3** | Laboratory fitness measurements for 9 deep mutational scanning experiments; the reference table of experiments and target sequences; the published per-experiment Spearman results for comparison | Data: https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip. Reference table and published results: https://github.com/OATML-Markslab/ProteinGym (`reference_files/DMS_substitutions.csv`, `benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv`) | Notin et al., "ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design", NeurIPS 2023. Each experiment should also be credited to its original study (listed below). |
| **UniProt** (reviewed section, Swiss-Prot) | Protein sequences; experimentally supported active-site and binding-site annotations; protein names, organisms; Pfam and InterPro family cross-references | UniProt REST interface, https://rest.uniprot.org. Functional-site proteins: query `reviewed:true AND organism_id:9606 AND ft_act_site_exp:* AND length:[100 TO 350]` (149 matches; 25 sampled at random with seed 0) | Creative Commons Attribution 4.0. The UniProt Consortium, "UniProt: the Universal Protein Knowledgebase", Nucleic Acids Research. |
| **AlphaFold Protein Structure Database** | Predicted structures (PDB format) for all 35 proteins, with per-residue confidence (pLDDT) | https://alphafold.ebi.ac.uk/api/prediction/{accession}, then the file address that the interface returns (model version 6) | Creative Commons Attribution 4.0. Jumper et al., Nature 2021; Varadi et al., Nucleic Acids Research 2024. |
| **ESM Cambrian 300M** protein language model | Used to compute all predictions, entropies and embeddings (not included in this package) | Hugging Face: `biohub/ESMC-300M-hf` | See the model card on Hugging Face for licence terms. EvolutionaryScale, "ESM Cambrian", 2024. |

### The nine ProteinGym experiments

| Experiment identifier | Protein | Measurement | Variants |
|---|---|---|---|
| SUMO1_HUMAN_Weile_2017 | SUMO1, human | Organism fitness | 1,700 |
| CALM1_HUMAN_Weile_2017 | Calmodulin 1, human | Organism fitness | 1,813 |
| UBC9_HUMAN_Weile_2017 | UBC9, human | Organism fitness | 2,563 |
| DYR_ECOLI_Thompson_2019 | Dihydrofolate reductase, *E. coli* | Organism fitness | 2,363 |
| RASH_HUMAN_Bandaru_2017 | HRas, human | Activity | 3,134 |
| GFP_AEQVI_Sarkisyan_2016 | Green fluorescent protein, jellyfish | Activity (brightness) | 51,714 |
| TPMT_HUMAN_Matreyek_2018 | Thiopurine methyltransferase, human | Expression | 3,648 |
| BLAT_ECOLX_Stiffler_2015 | Beta-lactamase, *E. coli* | Organism fitness | 4,996 |
| CBX4_HUMAN_Tsuboyama_2023_2K28 | CBX4 domain, human | Stability | 2,282 |

The first author and year of each original study are part of the identifier.

## Files

### `data/`: collected from the sources above

| File | Contents |
|---|---|
| `P68871.fasta` | Haemoglobin beta sequence (UniProt P68871), the worked example |
| `DMS_substitutions.csv` | ProteinGym reference table: every experiment's identifier, UniProt entry, target sequence and metadata (217 experiments) |
| `proteingym/DMS_ProteinGym_substitutions/*.csv` | The 9 experiments used. Columns: `mutant` (for example `A24T`; multi-mutants joined by `:`), `mutated_sequence`, `DMS_score` (laboratory fitness; higher is fitter), `DMS_score_bin` |
| `pg_spearman.csv` | ProteinGym's published Spearman correlation for every model on every experiment |
| `annotated_proteins.json` | The 25 enzymes: accession, name, sequence, experimentally proven site positions (`sites`), and positions annotated only by similarity (`excluded` from evaluation) |
| `protein_metadata.csv` | UniProt accession, name, organism, length, Pfam and InterPro entries for all 35 proteins |
| `structures/{accession}.pdb` | AlphaFold predicted structure; per-residue confidence is in the B-factor column |
| `structures/{accession}.json` | AlphaFold entry identifier, file address and mean confidence for that structure |

### `results/`: produced by the project

| File | Contents |
|---|---|
| `logprobs/{key}.npy` | **The core output.** For each of the 35 proteins, a NumPy array of shape (length, 20): the model's log probability of each amino acid at each masked position. Columns are in the order `ACDEFGHIKLMNPQRSTVWY`. The key is the ProteinGym identifier, or the UniProt accession for haemoglobin and the enzymes. |
| `scan_P68871.npy` | Haemoglobin beta mutation scores, shape (147, 20): log-ratio of mutant against wild type (negative means predicted damaging) |
| `entropy_P68871.npy` | Haemoglobin beta per-position entropy |
| `heatmap_P68871_*.png` | Mutation heatmaps for haemoglobin beta |
| `proteingym_spearman.csv` | Our Spearman correlation per experiment, next to the published values for the same model, ESM-2 650M and ESM-1v |
| `entropy_sites_per_protein.csv` | Functional-site result per enzyme (area under the curve for entropy and for mean log-ratio) |
| `entropy_sites_residues.csv` | Per residue for all 25 enzymes: position, whether it is an experimental site, entropy, mean log-ratio |
| `entropy_P30043.png` | Entropy along biliverdin reductase B with experimental sites marked |
| `embeddings.npz` | 960-number embedding for each of the 35 proteins (keyed as in `logprobs/`) |
| `alignment.npz` | 35 × 35 matrices of local-alignment percent identity and shuffle z-score |
| `protein_pairs.csv` | All 595 protein pairs: alignment z-score, identity, embedding and substitution-grammar similarity and rank, shared Pfam and InterPro entries |
| `graph.json` | Similarity graph: nodes, edges and layout for both views, as used by the web application |
| `thumbnails/{accession}.png` | Backbone pictures of each structure |

### Reading the arrays in Python

```python
import numpy as np
logprobs = np.load("results/logprobs/P68871.npy")        # (147, 20)
AAS = list("ACDEFGHIKLMNPQRSTVWY")
seq = "".join(l.strip() for l in open("data/P68871.fasta") if not l.startswith(">"))
wt = logprobs[np.arange(len(seq)), [AAS.index(a) for a in seq]]
scores = logprobs - wt[:, None]                            # mutation scores; wild type = 0
print(scores[93 - 1, AAS.index("Y")])                       # H93Y: about -11.94
```

## Important notes

- **Position numbering** starts at 1 with the first residue of the sequence given. For haemoglobin, UniProt counts the starting Methionine, so the sickle cell mutation known clinically as E6V is **E7V** here.
- **ProteinGym sequences may be a region** of the full protein (for example, the CBX4 experiment covers a 50-residue domain), while the AlphaFold structures cover the full UniProt protein.
- **Not included:** the full ProteinGym download (217 experiments, about 1 GB), which can be fetched from the address above, and the model weights (about 1.2 GB, downloaded automatically from Hugging Face).
- **Code** to reproduce everything is in the project repository: https://github.com/A-k-s-h-a-t-G-u-p-t-a/Variant-effect-scanner
