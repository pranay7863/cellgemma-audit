# Empirical Audit & Translational Discovery Report: CellGemma (`google/cellgemma-e4b`)

**Dataset scope:** 480 single-cell CellGemma simulations executed on Google Colab (NVIDIA L4, `bfloat16`) spanning:
- Stage 0: 4 cross-modality sanity-gate runs (`stage0_sanity_a549.jsonl`)
- Stage 1: 32 CRISPR knockdowns (16 positive controls, 12 undruggable drivers, 4 synthetic-lethal dual pairs) + 245 deduplicated FDA-approved drugs (`0.5 uM`) on A549 medoid cell `23` (`a549_crispr_predictions.jsonl`, `a549_drug_predictions.jsonl`)
- Stage 3: 150 single-cell heterogeneity runs across 10 stratified A549 cells (`stage3_persister_a549.jsonl`), 30 dose-response runs across `0.05 / 0.5 / 5.0 uM` (`stage3_dose_response_a549.jsonl`), and 19 cross-lineage runs on K562 medoid cell `18` (`stage3_cross_lineage_k562.jsonl`).

---

## Executive Summary

Our positive-control benchmark uncovered a **major foundational property of CellGemma**:

> **The Modality Siloing Paradox:** Within-modality small-molecule pharmacology on A549 is genuinely accurate for core oncology classes (mTOR inhibitor AUROC = `0.9624`, MEK = `0.8560`, CDK4/6 = `0.8186`, DNMT = `0.7782`), and within-modality CRISPRi on K562 captures textbook target biology (`PSMB5`, `MYC`, `DNMT1`). Yet **zero-shot cross-modality genetic-to-chemical phenocopying collapses to random chance globally** (inhibitor target-recovery AUROC = `0.5026` Stage 1 rank, `0.5156` Stage 2 residual, `0.4914` stress-corrected Z), accompanied by **agonist–antagonist sign blindness** (`NR3C1`), **non-monotonic dose-response behavior** (`2/10` monotonic), and **assay–lineage entanglement**.

Simultaneously, where CellGemma **is in-distribution** (small-molecule screening in `KRAS` G12S / `STK11`-null / `SMARCA4`-null A549), filtering strictly for Stage-1 actively driven residual genes yields **clean, zero-trade-off FDA-approved immunotherapy-sensitizing candidates** (`Tucatinib`, `Pitavastatin`, `Ropivacaine`/`Levobupivacaine`, `Belinostat`, `Homoharringtonine`) plus a mechanistic CAR T trade-off (`Temsirolimus` is the sole `GPNMB`-inducing drug out of 245, while repressing `TAP1`).

---

## Finding 1 — The Modality Siloing Paradox (Intra-Modal Fidelity vs. Cross-Modal Failure)

### 1A. Strong Intra-Modal Drug Pharmacology on A549 (245 FDA-Approved Drugs)
Using stress-corrected z-score cosine similarity (`DD_z`) across all 245 drugs:
- Overall shared-target drug–drug AUROC: **`0.5951`** (`n_pos = 208`, `15,225` pairs); shared-MoA AUROC: **`0.5496`** (`n_pos = 491`).
- Core oncology classes cluster tightly:

| Drug Mechanism of Action (MoA) | Drugs (`n`) | Intra-Class `z_spec` | Inter-Class `z_spec` | Intra-Modal AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **mTOR inhibitor** (`Everolimus`, `Rapamycin`, `Temsirolimus`) | 3 | `+0.101` | `-0.012` | **`0.9624`** |
| **MEK inhibitor** (`Trametinib`, `Cobimetinib`) | 2 | `+0.024` | `-0.009` | **`0.8560`** |
| **CDK4/6 inhibitor** (`Palbociclib`, `Abemaciclib`, `Ribociclib`) | 3 | `+0.069` | `-0.002` | **`0.8186`** |
| **DNMT inhibitor** (`5-Azacytidine`, `Decitabine`, `Procainamide`) | 3 | `+0.043` | `+0.000` | **`0.7782`** |
| **Retinoic receptor agonist** | 3 | `+0.035` | `-0.003` | **`0.7658`** |
| **Multi-TK inhibitor** | 7 | `+0.051` | `-0.002` | **`0.7639`** |
| **Microtubule inhibitor** | 5 | `+0.184` | `-0.018` | **`0.7371`** |
| **RAF inhibitor** | 3 | `+0.047` | `-0.001` | **`0.6970`** |
| **Proteasome inhibitor** (`Bortezomib`, `Ixazomib`) | 2 | `+0.014` | `+0.006` | **`0.6379`** |

### 1B. Cross-Modality CRISPR → Drug Alignment Collapses Globally, Driven by Essential-Gene Training Bias
Global AUROC across the 15 druggable inhibitor targets:
- Stage 1 Rank Connectivity: **`0.5026`**
- Stage 2 Residual Cosine: **`0.5156`**
- Stress-Corrected Z-Correlation: **`0.4914`**

Per-target dichotomy reveals **why**:

| Target | Intra-Modal Drug AUROC | Cross-Modal AUROC (`rank` / `res` / `zspec`) | Best Drug Rank (`/245`) | Mechanistic Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **`KD_XPO1`** | n=1 | **`0.9590` / `0.9795` / `0.9713`** | **#8** (`Selinexor`) | Core essential gene; 71/100 UP & 29/100 DN exact overlap, 0 opposite |
| **`KD_PSMB5`** | `0.6379` | **`0.7778` / `0.7469` / `0.5679`** | #49 | Core essential Replogle CRISPRi gene |
| **`KD_CDK4`** | `0.8186` | **`0.7548` / `0.6667` / `0.5978`** | #77 | Core cell-cycle gene |
| **`KD_DNMT1`** | `0.7782` | **`0.6736` / `0.5978` / `0.6543`** | #24 | Strong Replogle CRISPRi phenotype |
| **`KD_TYMS`** | mixed | **`0.6171` / `0.6267` / `0.6501`** | **#1** (`5-Fluorouracil`) | Essential nucleotide-synthesis enzyme |
| **`KD_PARP1`** | n=2 | **`0.5988` / `0.6667` / `0.5864`** | #88 | DNA repair |
| **`KD_MTOR`** | **`0.9624`** | **`0.0964` / `0.2052` / `0.4656`** | #114 | **Severe disconnect:** Drugs share `OSMR`/`SP100`/`ZFP36L1` DN; `KD_MTOR` misses them & opposes `Temsirolimus` on ribosomal genes |
| **`KD_MAP2K1`** | **`0.8560`** | **`0.2410` / `0.2066` / `0.3678`** | #104 | **Target parsed (`MAP2K1` #1 DN), downstream pathway missed:** `Trametinib` hits `+TXNRD1`/`-STC1`/`-LRP1`; `KD_MAP2K1` collapses to generic ribosomal/mito residual |
| **`KD_HDAC1/2/6`** | `0.5266` | **`0.216–0.356` / `0.278–0.321` / `0.171–0.313`** | #151–#169 | `Panobinostat`/`Belinostat` hit `-MDM2` #1 DN; `KD_HDAC1` misses `-MDM2` |

### 1C. Direct Proof of Lineage–Assay Entanglement (A549 vs. K562)
- **On A549 (trained on drugs, OOD for CRISPRi):**
  - Only **5/36** targeted genes (`13.9%`: `MAP2K1` #1, `NR3C1` #3, `EGFR` #42, `SMARCA2` #155/#140) were downregulated in their own knockdown.
  - `KD_NFE2L2` (NRF2) actually *upregulated* canonical NRF2 targets (`FTL`, `NQO1`, `TXNRD1`) under both `tahoe` mean-shift and zero-shift prompts.
  - The average A549 CRISPR signature collapsed onto the average A549 drug manifold: **`cos(mean_CRISPR, mean_DRUG) = 0.8327`**.
- **On K562 (trained on CRISPRi, OOD for drugs):**
  - Native CRISPRi nailed textbook biology: `KD_PSMB5` (`+PSMC5` #1, `+HSPA1A` #2, `+HSP90AA1` #3, `-PSMB5`), `KD_MYC` (`+BTG1` #1, `+GYPB` #2), `KD_DNMT1` (`+DHRS2` #1, `+BLVRB` #3, `-RRP9` #3).
  - Cross-modal `CRISPR ↔ Drug` similarity dropped **3×** below intra-modal similarity (`0.0689` vs. `0.1741` CRISPR–CRISPR and `0.2272` Drug–Drug).

---

## Finding 2 — Agonist–Antagonist Sign Blindness (`NR3C1` Control)

Even when CellGemma explicitly knocked down `NR3C1` (**#3 DOWN** in `KD_NR3C1` on A549), its predicted knockdown profile correlated **positively** with glucocorticoid receptor **agonists** and ranked them ahead of the **antagonist**:

| Drug | Pharmacological Role | Expected Sign vs `KD_NR3C1` | Observed `zspec` (Rank `/245`) | Observed `residual_cos` (Rank `/245`) | Observed `rank_conn` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Mifepristone` | **Antagonist** | Positive (`+`) | `+0.0024` (#97) | `+0.2317` (#77) | `+0.2629` |
| `Dexamethasone` | **Agonist** | Negative (`-`) | `+0.0074` (#73) | **`+0.3032` (#15)** | **`+0.3843`** |
| `Triamcinolone` | **Agonist** | Negative (`-`) | `+0.0148` (#35) | **`+0.2902` (#22)** | **`+0.3204`** |
| `Budesonide` | **Agonist** | Negative (`-`) | **`+0.0281` (#11)** | `+0.2158` (#92) | `+0.2685` |
| `Betamethasone dipropionate` | **Agonist** | Negative (`-`) | `-0.0051` (#134) | `+0.2428` (#67) | `+0.2723` |
| `Methylprednisolone succinate` | **Agonist** | Negative (`-`) | `-0.0072` (#153) | `+0.0126` (#243) | `+0.0162` |

---

## Finding 3 — Non-Monotonic Dose-Response & Low-Dose Regime Shift (`0.05 → 0.5 → 5.0 uM`)

Across 10 drugs tested over a 100-fold concentration span on A549 medoid cell `23`:
- Only **2/10** (`Entrectinib`, `Pasireotide`) showed monotonic DEG-count scaling (`n(0.05) <= n(0.5) <= n(5.0)`).
- Several drugs showed high concordance between `0.5 uM` and `5.0 uM` (`Drospirenone cos=0.746`, `Altretamine 0.644`, `Omeprazole 0.492`, `Pasireotide 0.453`, `Dexamethasone 0.395`) yet collapsed between `0.05 uM` and `5.0 uM` (`0.031–0.134`), indicating a discontinuous low-dose instability rather than smooth pharmacological Hill scaling.

---

## Finding 4 — Single-Cell Stability Gap, Persister Tail & Combinatorial Dual CRISPR

- **Modality stability across 10 stratified A549 single cells:**
  - In-distribution drugs: high pairwise cell-to-cell cosine (**`0.596 – 0.761`**).
  - OOD CRISPR knockdowns on the exact same 10 cells: substantially noisier (**`0.436 – 0.611`**, reaching `min = -0.100` for `KD_YAP1_WWTR1`).
- **Single-cell persister escape:** For **`Homoharringtonine`**, collapse of the EMT/immune shield `SERPINE1` occurred in only **5/10** individual A549 cells (outlier cell `76`, `sim_to_consensus = 0.629`), demonstrating real single-cell response heterogeneity invisible to single-prototype screening.
- **Combinatorial dual CRISPR:** Dual knockdowns were largely additive/dominant (`cos(AB, A+B) = 0.522 – 0.746`), with `KD_MYC_DNMT1` producing the highest emergent non-additive shift (`14` emergent top-50 UP / `11` emergent top-50 DOWN genes).

---

## Finding 5 — Clean, In-Distribution Immuno-Oncology Candidates in `STK11`-Null A549

Filtering strictly for **Stage-1 actively driven residual genes** (eliminating constant `mean_delta_global.json` baseline inheritance) across all 245 FDA-approved drugs—where **0/245 drugs upregulated PD-L1 (`CD274`)**:

### Zero-Trade-Off Pareto Champions (`BAD_IMM_DN = []`, `BAD_ESC_UP = []`)
| Drug | Class / Target | Stage-1 Immune UP (Rank) | Stage-1 Evasion/EMT DOWN (Rank) | Stage-2 Key LFCs |
| :--- | :--- | :--- | :--- | :--- |
| **`Tucatinib`** | HER2/ERBB2 TKI | `B2M` (#124) | `SERPINE1` (**#1**), `CA12` (#178) | `B2M +0.121`, `SERPINE1 -0.434` |
| **`Pitavastatin (Calcium)`** | HMGCR statin | `B2M` (**#5**) | `CA12` (#17) | `B2M +0.299` |
| **`Ropivacaine`** | Amide local anesthetic | `CALR` (**#14**) | `SMAD3` (**#2**) | `CALR +0.215` |
| **`Levobupivacaine`** | Amide local anesthetic *(class replicate!)* | `CALR` (#39) | `SMAD3` (#11) | `CALR +0.135` |
| **`Belinostat`** | HDAC6 inhibitor | `CALR` (#46) | `MDM2` (**#1**) | `CALR +0.141` |
| **`Homoharringtonine`** | Protein synthesis inhibitor | — | `SERPINE1` (**#1**), `CA12` (#11), `VEGFA` (#337) | `SERPINE1 -0.434` *(5/10 cells)* |

### High-Signal Mechanistic Hits With Explicit Trade-Offs Caught by Multi-Objective Scoring
- **`Temsirolimus` (mTORi):** The **only 1 of 245 FDA drugs** to induce the CAR T surface beacon **`GPNMB` (#45 UP)** (consistent with mTORC1 → TFEB/TFE3 activation), *but* simultaneously repressed `TAP1` (#23), `CALR` (#274), `HLA-C` (#369) and elevated `VEGFA` (#84).
- **`Glasdegib` (SMO/Hedgehog inhibitor):** Induced **4 antigen/ICD genes** (`HLA-C` #26, `B2M` #40, `CALR` #207, `HLA-A` #214) with zero immune-down flags, *but* elevated `VEGFA` (#2 UP).
- **`Trametinib` (MEK1/2i):** Induced `B2M` (#85, `+0.156`), was the **sole drug inducing `TAP2`** (#282), and repressed `TGFB1` (#81), with minor `MDM2` (#317) up.
- **`Panobinostat` (pan-HDACi):** Strong `CALR` (#56, `+0.168`) and `MDM2` (#1 DOWN), *but* repressed `TAP1` (#72), `PSMB9` (#118), and `HLA-B` (#243)—making selective HDAC6i `Belinostat` cleaner on antigen presentation.
- **`Lopinavir` (HIV protease inhibitor):** Ranked **#2 UP globally for `B2M`** (`LFC = +0.250`), with `VEGFA` (#135) up.
