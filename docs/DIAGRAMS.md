# Design Diagrams: Variant Effect Scanner

Five diagrams describe the project at increasing levels of detail. Each has a high-resolution PNG for slides and reports. The two flowcharts also have an SVG, which stays sharp at any size.

| # | Diagram | Answers the question | Files |
|---|---|---|---|
| 1 | Conceptual design | *Why* does the approach work, and what did we test? | `diagrams/4_conceptual_design.png` / `.svg` |
| 2 | Block diagram | *What* are the main parts and how does data move between them? | `diagrams/1_block_diagram.png` |
| 3 | System architecture | *How* is the software organised? | `diagrams/3_system_architecture.png` |
| 4 | Flow diagram: research workflow | In what order was the project built and checked? | `diagrams/2a_research_workflow.png` / `.svg` |
| 5 | Flow diagram: scan and lookup | What happens, step by step, when someone uses the application? | `diagrams/2b_scan_and_lookup_flow.png` / `.svg` |

---

## 1. Conceptual design

![Conceptual design](diagrams/4_conceptual_design.png)

**The idea:** evolution removes harmful mutations, so natural protein sequences carry a record of which changes proteins tolerate. A protein language model trained on hundreds of millions of sequences has absorbed that record. We query the frozen model, without any training, by hiding one position at a time. That gives three readouts, each tied to a hypothesis:

| Readout | Hypothesis | Outcome |
|---|---|---|
| How plausible is the mutant compared with the original? (mutation effect score) | Scores predict laboratory fitness | **Supported:** Spearman 0.455 on 9 experiments, matching the published 0.454 |
| How sure is the model about this position? (entropy) | Confident positions are functional sites | **Supported:** area under the curve 0.844; 0.843 when comparing only residues of the same amino acid |
| What is this protein like, and how does it tolerate change? (embedding, substitution grammar) | The model links relatives that alignment misses | **Not supported in this set:** the one remote pair was missed; substitution grammar did rank both known relative pairs in the top 5% |

---

## 2. Block diagram

![Block diagram](diagrams/1_block_diagram.png)

Five stages, left to right:
1. **Input:** a protein sequence (one of 35 presets, or pasted).
2. **Core engine:** the tokenizer adds start and end tokens and checks positions; masking hides one position in each of 8 copies; ESM Cambrian 300M (weights from Hugging Face) predicts the hidden amino acid. The result is a length × 20 log-probability matrix, saved to disk.
3. **Derived quantities:** mutation scores, position entropy, protein embedding and substitution grammar, all computed from the saved scan without rerunning the model (except the embedding, which reads the model's internal vectors).
4. **Analysis modules:** each one combines derived quantities with **reference data** (ProteinGym, UniProt, AlphaFold).
5. **Outputs:** the web application and the report figures and tables.

---

## 3. System architecture

![System architecture](diagrams/3_system_architecture.png)

**Five layers serve the interactive application:**
1. **Presentation:** Streamlit pages (`app.py`, `graph_page.py`) with Plotly charts and the py3Dmol structure viewer.
2. **Caching:** the model is loaded once per server (`st.cache_resource`), computed results are kept in memory (`st.cache_data`), and every scan is saved as a `.npy` file, so no protein is scanned twice.
3. **Service:** the `src/` modules, which hold all scientific logic. They are shared by the application and the batch scripts, so both always compute identical numbers.
4. **Model:** ESM Cambrian 300M through Hugging Face Transformers and PyTorch, processor only, 32-bit.
5. **Data:** plain files in `data/` (inputs) and `results/` (outputs). No database is needed.

**Alongside the layers:**
- **Offline batch pipeline:** the `scripts/` programs that produced every result (the four gates, the functional-site study, the similarity graph).
- **External services:** Hugging Face, UniProt, AlphaFold, ProteinGym and the 3Dmol.js script. They are contacted only on first run or during a build.

---

## 4. Flow diagram: research workflow

![Research workflow](diagrams/2a_research_workflow.png)

The project was built behind **four gates**, each a check that must pass before continuing, so that a silent bug cannot contaminate later results. Each gate shows its failure loop (red) and the actual value that passed it:
1. **Token offset:** every residue at its expected token index (offset 1).
2. **Sign check:** H93Y scores −11.94 and the conservative swap K9R scores −0.27.
3. **Heatmap structure:** conserved columns and a damaging Proline row are visible.
4. **Benchmark:** mean Spearman 0.455 against the published 0.454.

After the gates come the functional-site study with its control, the web application, the similarity graph and the report.

---

## 5. Flow diagram: scan and lookup

![Scan and lookup flow](diagrams/2b_scan_and_lookup_flow.png)

**What happens when someone uses the application:**
1. **Choosing a protein:** a preset, or a pasted sequence that is first validated.
2. **Scanning:** a saved scan is loaded instantly. Otherwise the scan loop runs (orange): take 8 positions, mask each in its own copy, one forward pass, keep the 20 amino acid probabilities, repeat, then save.
3. **Displaying results:** scores, entropy and percentiles are computed and shown in the tabs.
4. **Looking up a mutation:** three checks run in turn (format, position range, wild-type letter). The last one suggests nearby positions when the numbering is off by the starting Methionine, as with the sickle cell mutation, written E6V clinically but E7V here.

---

## Editing the diagrams

- **Flowcharts and conceptual design** (`.mmd` files) are written in Mermaid, a text format. Paste a file into https://mermaid.live to edit it and export a new PNG or SVG. VS Code and GitHub also display Mermaid.
- **Block diagram and system architecture** (`.html` files) are plain web pages. Edit the text, open the file in a browser and take a screenshot, or print to PDF for a vector version.
- **Colours are consistent across all five:**
  - blue: inputs and external data;
  - orange: model computation;
  - yellow: derived quantities and decisions;
  - green: analyses and supported results;
  - red: failure paths and unsupported results;
  - grey: outputs.
