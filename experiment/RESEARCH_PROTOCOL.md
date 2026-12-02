# Research Protocol: Cross-Modality Chemical Phenocopying of Undruggable Oncogenes via CellGemma

## 1. Scientific Objective
Most major cancer drivers—such as non-G12C `KRAS` mutants (`KRAS` p.G12S), master transcription factors (`MYC`, `NFE2L2`/NRF2, `YAP1`/`WWTR1`, `STAT3`, `CTNNB1`), and SWI/SNF synthetic-lethal paralogs (`SMARCA2` in `SMARCA4`-null tumors)—remain pharmacologically "undruggable."

Because Google DeepMind's **CellGemma** (`google/cellgemma-e4b`) embeds **CRISPR genetic perturbations** (single and combinatorial knockdowns) and **small-molecule drugs** (SMILES + dose) into the **same 20,000-gene residual token space** on the same baseline single-cell state, we test whether CellGemma enables **in silico genetic-to-chemical translation**: discovering FDA-approved drugs that transcriptionally phenocopy knocking out undruggable drivers or synthetic-lethal gene pairs.

### Clinically Refractory Model Context (`tahoe` A549)
From [cell_line_metadata.csv](file:///d:/gemini/CellGemma/data/tahoe_metadata/cell_line_metadata.csv), A549 carries one of the most treatment-refractory non-small-cell lung cancer (NSCLC) genotypes:
- **`KRAS` p.G12S** (homozygous GoF — insensitive to KRAS G12C inhibitors)
- **`STK11` (LKB1) p.Q37\*** (homozygous LoF — primary resistance driver to anti-PD-1 immunotherapy)
- **`SMARCA4` p.Q729fs** (homozygous LoF — creates synthetic-lethal vulnerability to `SMARCA2` and `EZH2`)
- **`CDKN2A` / `CDKN2B`** homozygous deletion, plus constitutive NRF2 (`NFE2L2`) pathway activation.

---

## 2. Experimental Design (`study_manifest.json`)

### Drug Library ([fda_drug_panel_245.csv](file:///d:/gemini/CellGemma/experiment/fda_drug_panel_245.csv))
- **245 deduplicated human-approved drugs** with validated canonical SMILES, target annotations, and MoAs curated from Tahoe-100M (every compound has real experimental Tahoe-100M profiles available for Stage 4 external validation).

### CRISPR Target Panel (32 Perturbations)
1. **16 Positive-Control Druggable Targets** (for unbiased cross-modality calibration):
   - **15 Inhibitor targets:** `MAP2K1`, `EGFR`, `HDAC1`, `HDAC2`, `HDAC6`, `DNMT1`, `PSMB5`, `CDK4`, `CDK6`, `MTOR`, `TOP2A`, `TOP1`, `XPO1`, `TYMS`, `PARP1`
   - **1 Agonist vs. Antagonist Sign-Flip Control (`NR3C1`):** Knockdown of the glucocorticoid receptor (`NR3C1`) should correlate **positively** with the antagonist (`Mifepristone`) and **negatively** with glucocorticoid agonists (`Dexamethasone`, `Betamethasone`, `Budesonide`, `Methylprednisolone`, `Triamcinolone`).
2. **12 Undruggable Single-Gene Drivers:** `KRAS`, `MYC`, `NFE2L2`, `SMARCA2`, `YAP1`, `WWTR1`, `TEAD1`, `STAT3`, `CTNNB1`, `PTPN11`, `EZH2`, `BRD4`.
3. **4 Synthetic-Lethal Dual-Gene Knockdowns:** `KRAS+PTPN11`, `MYC+DNMT1`, `YAP1+WWTR1`, `SMARCA2+EZH2`.

---

## 3. Staged Workflow & Confounding Safeguards

### Stage 0 — 2-Minute Biological Sanity Gate
Before running the 277-perturbation screen, verify that cross-modality CRISPR prompting on the A549 medoid cell (`cell_idx=23`) represses canonical downstream regulons (`NFE2L2` → `NQO1`/`AKR1C2`/`TXNRD1`/`SLC7A11`; `MAP2K1` → `DUSP5`/`EGR1`/`FOSL1`) and compare `tahoe` mean-shift vs. zero-shift baseline for CRISPR prompts.

### Stage 1 — Full Batched & Checkpointed Screen (L4 GPU, ~15–22 min)
Run all **32 CRISPR perturbations** + **245 FDA-approved drugs** (`0.5 uM`) on the A549 medoid cell (`cell_idx=23`), saving every batch incrementally to Google Drive (`/content/drive/MyDrive/CellGemma/results/phenocopy_v1/`).

### Stage 2 — Quantitative Calibration, Discovery & Immune Pareto Analysis
Compute **3 orthogonal phenocopy metrics** for every `(CRISPR target, Drug)` pair:
1. **`rank_connectivity`** *(Decoder-free, Stage 1 only)*: Signed rank-weighted gene-set connectivity score directly on `+GENE`/`-GENE` token outputs.
2. **`residual_cosine`** *(Stage 2, mean-shift removed)*: Cosine similarity on Stage 2 residual vectors (`pred_expr - baseline`), avoiding dataset mean-shift inflation.
3. **`zscore_specific_corr`** *(Cytotoxicity/stress-corrected)*: Pearson correlation after gene-wise z-scoring across all 245 drugs and across all 32 CRISPR knockdowns—removing shared generic stress/cell-cycle arrest axes to isolate **target-specific regulon phenocopies**.

**Evaluations produced automatically:**
- **Positive-Control Calibration:** Per-target AUROC, Top-5 / Top-10 recovery, global AUROC across all target–drug pairs, and `NR3C1` sign-flip separation.
- **Undruggable Phenocopy Discovery:** Top FDA-approved drugs per undruggable target & dual pair, annotated with **regulon-specific suppression scores** (NRF2, MYC, YAP/TAZ, MAPK regulons).
- **Bonus Immuno-Oncology Objective (Same Screen):** Pareto-optimal FDA drugs in `STK11`-null A549 that elevate antigen presentation / immunogenic cell death (`B2M`, `HLA-A/B/C`, `TAP1/2`, `PSMB8/9`, `CALR`, `ICAM1`, `NLRC5`, `GPNMB`) while suppressing immune-evasion / EMT shields (`CD274`, `SERPINE1`, `SMAD3`, `VIM`, `FN1`, `CA12`, `MDM2`).

### Stage 3 — Single-Cell Persister Tail, Dose-Response & Cross-Lineage Validation
For the Top-10 discovered phenocopy hits and Top-5 targets:
- Evaluate across **20 stratified single A549 cells** (`cells.tahoe.stratified_20_idxs`) to measure penetrance and identify non-responding persister subpopulations.
- Test **dose-response monotonicity** (`0.05`, `0.5`, `5.0 uM`).
- Cross-check lineage specificity on **K562 leukemia medoid cell (`cell_idx=18`)**.

### Stage 4 — Independent External Validation (Run Locally in Antigravity)
Once Stage 1–3 CSV/JSONL results are saved back to `d:\gemini\CellGemma\COLAB RUN\`, we validate the top hits outside CellGemma using:
- **Reactome / QuickGO / STRING** (TF regulon & pathway concordance)
- **ChEMBL / PubChem / OpenTargets** (known/off-target polypharmacology, IC50s, target tractability)
- **PubMed / ClinicalTrials.gov** (novelty check & translational positioning)
- **Tahoe-100M / Replogle ground truth** (wet-lab transcriptional confirmation).
