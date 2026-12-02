# Modality Siloing, Linear Subspace Rescue, and Multi-Cell Immuno-Sensitizing Drug Repurposing in CellGemma

**Author:** Pranay Nitin Mane  
**Affiliation:** Stylomo AI Technologies Private Limited, Dhule, Maharashtra, India (`https://stylomo.com` · `hello@stylomo.com`)  
**Date:** December 2, 2026 · **DOI:** [`10.5281/zenodo.24750051`](https://doi.org/10.5281/zenodo.24750051) · **License:** CC BY 4.0 (Preprint) / Apache 2.0 (Code)  
**Model Evaluated:** `google/cellgemma-e4b` (Google DeepMind, Apache 2.0) · **Code:** `https://github.com/pranay7863/cellgemma-audit`

---

## Abstract

Foundation models of cellular perturbation promise unified *in silico* translation between genetic knockouts and small-molecule pharmacology. Here we present the first systematic diagnostic stress-test, cross-lineage verification, and translational discovery audit of Google DeepMind's open-weights single-cell perturbation model **CellGemma** (`google/cellgemma-e4b`), comprising **665 single-cell simulations** across small molecules, single and combinatorial CRISPR knockdowns, dose-response curves, multi-cell heterogeneity panels, reverse-domain cross-lineage controls, and autoregressive sampling controls in `KRAS` p.G12S / `STK11`-null / `SMARCA4`-null lung adenocarcinoma (A549) and chronic myeloid leukemia (K562). We uncover a **Modality Siloing Paradox**: within A549's drug-trained domain, small-molecule pharmacology is robust for major oncology mechanisms (mTOR inhibitor AUROC = `0.9624`, MEK = `0.8560`, CDK4/6 = `0.8186`, DNMT = `0.7782`; global shared-target AUROC = `0.5951`, 95% CI `[0.5535, 0.6326]`, *p* = `1.18 × 10⁻⁶`), yet **zero-shot cross-modality CRISPR-to-drug target recovery collapses to random chance in both lineages** (A549 AUROC = `0.5026` Stage-1 rank / `0.5156` Stage-2 residual, *p* = `0.718`; K562 AUROC = `0.5169`, *p* = `0.702`), accompanied by reproducible **agonist–antagonist polarity blindness** (`NR3C1` agonists outranking antagonist `Mifepristone` in both A549 and K562) and **discontinuous low-dose instability** (`2/10` monotonic across `0.05–5.0 uM`; Wilcoxon *p* = `0.0137`). Three-seed sampling controls (`temp = 0.7` mean cosine `0.873`; vs. greedy `0.891`) rule out sampling noise as the driver of low-dose collapse (`0.194`) and reveal that 3-seed instability serves as a **zero-label epistemic uncertainty detector** flagging out-of-distribution failure (`KD_MTOR` `0.647` vs. core essential `KD_XPO1` `0.833`). Crucially, while unsupervised centroid subtraction (`0.4825`) and gene-wise z-scoring (`0.4914`) fail, a **12×12 supervised linear Ridge rotation** evaluated under **strict zero-overlap Leave-One-Pathway-Out (LOPO)** cross-validation rescues unseen pathway recovery in A549 to **`0.6519`** (500-permutation *p* = `0.0040`), lifting held-out `MTOR` (`0.096 → 0.842`), `HDAC1` (`0.216 → 0.883`), `HDAC2` (`0.356 → 0.951`), `DNMT1` (`0.674 → 0.877`), and `CDK4` (`0.755 → 0.851`) and flipping glucocorticoid agonist `Dexamethasone` against `KD_NR3C1` from Rank #15 (`+0.303`) to Rank #234/245 (`-0.665`). Reverse-domain validation in K562 establishes the **necessary condition for linear subspace rescue**: because drugs are out-of-distribution in K562 (intra-modal drug AUROC = `0.5314`, *p* = `0.175`, n.s.), linear rotation cannot rescue retrieval into an unstructured target drug manifold (`0.4617`). Finally, operating strictly inside CellGemma's validated in-distribution A549 drug domain—after correcting a **`mean_delta_global` inflation trap** (`44%` of naive top-25 Stage-2 hits had zero Stage-1 immune genes)—we screen **245 FDA-approved drugs** and verify leads across **10 stratified single A549 cells**. Multi-cell penetrance confirms **`10/10` (100%) single-cell reproducibility** with zero PD-L1 (`CD274`), `VEGFA`, or `TAP1`-loss trade-offs for **`Pitavastatin`** (`B2M`↑ `10/10`, `CA12`↓ `10/10`; 0 IO clinical trials), the replicated amide local anesthetic class **`Ropivacaine`/`Levobupivacaine`** (`CALR`↑ `20/20`, `SMAD3`↓ `20/20`; 0 IO trials), and **`Trametinib`** (`B2M`↑ `10/10`, `TGFB1`↓ `10/10`, `TAP2`↑ `5/10`), alongside **`Tucatinib`** (`B2M`↑ `9/10`, `CA12`↓ `9/10`, `SERPINE1`↓ `6/10` and Rank #1 across 4/4 seeds), while exposing a 1-seed stochastic `GPNMB` artifact (`0/10` replication) and reproducible `TAP1`↓ (`7/10`) / `VEGFA`↑ (`10/10`) liability for **`Temsirolimus`**.

---

## 1. Introduction

Foundation models of single-cell perturbation aim to unify chemical pharmacology and functional genomics inside a shared transcriptomic latent space. Google DeepMind's **CellGemma** (`google/cellgemma-e4b`, Apache 2.0) introduces a lightweight, single-GPU open model built on Gemma 4 E4B (~4.5B effective / 8B total parameters) with ~20,000 dedicated human protein-coding gene tokens, pre-trained on >564M human single-cell profiles and fine-tuned across 10 public perturbation datasets spanning small-molecule screens (`tahoe`, `sciplex`, `l1000`, `emeraldbay`), single and combinatorial CRISPR Perturb-seq (`nadig/replogle`, `norman`, `vcc`), cytokines (`parse`, `dong`), and clinical tumor microenvironments (`tisch`). CellGemma operates as a two-stage residual architecture: Stage 1 autoregressively emits ranked residual differentially expressed genes (`+GENE` / `-GENE`) relative to a dataset-wide mean-shift baseline (`mean_delta_global`), and Stage 2 (`ExpressionDecoder`) maps those tokens into continuous expression and log-fold change (LFC) vectors.

Because one checkpoint encodes both small molecules (SMILES + concentration) and CRISPR knockdowns (knowledge-graph sentences) in the same 20,000-gene residual vocabulary, a high-impact question immediately emerges: **does CellGemma enable zero-shot genetic-to-chemical "chemical phenocopying"—matching FDA-approved small molecules to knockdowns of historically undruggable oncogenes (`KRAS` G12S, `MYC`, `NFE2L2`, `SMARCA2`, `YAP1`/`WWTR1`, `STAT3`, `CTNNB1`) on the same single tumor cells?**

Before making de novo discovery claims, rigorous validation requires unbiased positive controls, agonist–antagonist polarity controls, reverse-domain second-lineage replication, multi-cell penetrance verification, and autoregressive sampling controls. Executing this **665-simulation audit** reveals both the exact geometric failure modes of zero-shot CellGemma, a lightweight linear adapter that unlocks cross-modal retrieval when the target drug manifold is well-structured, and 100%-penetrant FDA-approved immuno-sensitizing candidates in `STK11`-null lung adenocarcinoma.

---

## 2. Methods

### 2.1 Cell Lineages, Perturbation Panels & Simulation Scope (`n = 665`)
* **Inference Protocol:** `google/cellgemma-e4b` (`bfloat16`, NVIDIA L4 23.7 GB VRAM) with the official Gemma 4 turn format (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`, `add_special_tokens=False`), verbatim `PREAMBLE`, `do_sample=True`, `temperature=0.7`, `max_new_tokens=1536`, and official Stage-2 `ExpressionDecoder` weights (`decoders/tahoe/`, `decoders/k562/`).
* **Baseline Single Cells:** Euclidean medoid cells closest to population mean expression in `controls_sample.json` for **A549** (`tahoe`, `cell_idx=23`, `10,006` expressed genes; homozygous `KRAS` p.G12S GoF, `STK11` p.Q37\* LoF, `SMARCA4` p.Q729fs LoF, `CDKN2A/B` deletion per `cell_line_metadata.csv`) and **K562** (`k562`, `cell_idx=18`, `6,948` expressed genes), plus **10 quantile-stratified single A549 cells** spanning baseline transcriptional diversity.
* **Curated FDA-Approved Drug Library (`n = 245`):** Deduplicated human-approved Tahoe-100M compounds with validated canonical SMILES (`fda_drug_panel_245.csv`), screened at `0.5 uM`.
* **CRISPR Panel (`n = 32`):** Formatted via `Gene knockdown: {kg_sentences[gene]}` (`kg_sentences.json`): **15 druggable inhibitor positive controls** (`MAP2K1`, `EGFR`, `HDAC1`, `HDAC2`, `HDAC6`, `DNMT1`, `PSMB5`, `CDK4`, `CDK6`, `MTOR`, `TOP2A`, `TOP1`, `XPO1`, `TYMS`, `PARP1`) unbiasedly mapped to their annotated FDA drugs, **1 polarity control** (`NR3C1`: antagonist `Mifepristone` vs. 5 glucocorticoid agonists), **12 undruggable drivers**, and **4 synthetic-lethal dual knockdowns** (`KRAS+PTPN11`, `MYC+DNMT1`, `YAP1+WWTR1`, `SMARCA2+EZH2`).
* **Verification Pass (`n = 185` additional simulations):** (Block A) 8 lead immuno-oncology drugs × 10 stratified A549 cells (`80` runs); (Block B) all 16 positive-control CRISPR knockdowns + 69 FDA drugs (all 44 expected target drugs + 25 deterministic background drugs) on K562 medoid cell `18` (`85` runs); (Block C) 5 anchor perturbations (`Pitavastatin`, `Tucatinib`, `Panobinostat`, `KD_XPO1`, `KD_MTOR`) × 3 random seeds (`temp = 0.7`) + 1 deterministic greedy decode (`do_sample = False`) (`20` runs).

### 2.2 Similarity Metrics, Strict Zero-Overlap LOPO Alignment & External Validation
Perturbations were embedded using (1) **Stage-1 signed reciprocal-rank vectors** ($v_g = \pm 1/\sqrt{\text{rank}_g}$, decoder-free), (2) **Stage-2 residual vectors** ($\hat{y} - \text{baseline}$), and (3) **gene-wise z-scored vectors** within each modality. Exact Mann-Whitney U AUROCs and 1,000-resample bootstrap 95% CIs were computed via `run_stage4_stats.py`.

To test geometric subspace rotation, centered Stage-1 rank vectors were projected into their shared top-12 SVD subspace ($k=12$) and aligned via ridge regression $W = (X_{\text{tr}}^\top X_{\text{tr}} + \lambda I)^{-1} X_{\text{tr}}^\top Y_{\text{tr}}$ ($\lambda = 10$) under **strict zero-overlap Leave-One-Pathway-Out (LOPO)** cross-validation—excluding entire paralog families (`HDAC1/2/6`, `CDK4/6`, `TOP1/2A`) and any target sharing an annotated drug with the held-out target. Significance was assessed against a **500-permutation null** shuffling drug labels across the full LOPO loop. External validation queried **Reactome** (`FDR <= 0.05`), **ClinicalTrials.gov APIv2**, and **Europe PMC** open-access primary literature.

---

## 3. Results

### 3.1 The Modality Siloing Paradox and Linear Subspace Rescue (Figure 1)
Inside A549's drug-trained domain, CellGemma recovers shared-target drug pharmacology robustly (**global shared-target AUROC = `0.5951`**, 95% CI `[0.5535, 0.6326]`, ***p* = `1.18 × 10⁻⁶`**) and clusters major oncology mechanisms tightly (**Fig. 1a**): **mTOR inhibitors (`0.9624`)**, **MEK inhibitors (`0.8560`)**, **CDK4/6 inhibitors (`0.8186`)**, **DNMT inhibitors (`0.7782`)**, **retinoic receptor agonists (`0.7658`)**, **multi-TKIs (`0.7639`)**, **microtubule inhibitors (`0.7371`)**, **RAF inhibitors (`0.6970`)**, and **proteasome inhibitors (`0.6379`)**.

Yet **zero-shot cross-modality CRISPR-to-drug recovery collapses globally to chance**: Stage-1 rank AUROC = **`0.5026`**, Stage-2 residual AUROC = **`0.5156`** (95% CI `[0.4381, 0.5943]`, *p* = `0.718`), and stress-corrected Z AUROC = **`0.4914`**. Performance bifurcates sharply by gene essentiality (**Fig. 1b**): core essential Replogle targets achieve mean Stage-2 AUROC = **`0.7004`** (`KD_XPO1`↔Selinexor = **`0.9795`**, Rank #8/245, 71 UP + 29 DOWN exact top-100 overlaps, zero inversions; `KD_PSMB5` = `0.7778`; `KD_CDK4` = `0.7548`; `KD_DNMT1` = `0.6736`; `KD_TYMS` ranking **`5-Fluorouracil` #1/245**), whereas signaling/context targets drop to **`0.3499`** (Mann-Whitney ***p* = `7.23 × 10⁻⁴`**). Notably, **mTOR** plunges from `0.9624` intra-modal to **`0.0964`** cross-modal (Reactome confirms `Temsirolimus` represses translation elongation `R-HSA-156902`, FDR `4.60 × 10⁻⁶`, opposing `KD_MTOR` on ribosomal genes despite shared mitochondrial RNA repression `R-HSA-9837092`), and **`MAP2K1`** drops from `0.8560` to **`0.2410`** even though CellGemma correctly placed `MAP2K1` at **#1 DOWN**.

In A549 (drug domain, OOD for CRISPRi), only **5/36 (`13.9%`)** CRISPR knockdowns downregulated their own target gene, `KD_NFE2L2` upregulated canonical NRF2 targets (`FTL`, `NQO1`, `TXNRD1`), and mean CRISPR output collapsed onto the A549 drug manifold (`cos = 0.8327`; **Fig. 1c**). While unsupervised centroid subtraction (`0.4825`) and z-scoring (`0.4914`) fail, **strict zero-overlap LOPO 12×12 Ridge rotation** rescues unseen pathway AUROC from **`0.5026` to `0.6519`** (500-permutation null = `0.5034 ± 0.0561`, ***p* = `0.0040`**; **Fig. 1b**), lifting held-out **`MTOR` (`0.096 → 0.842`)**, **`HDAC1` (`0.216 → 0.883`)**, **`HDAC2` (`0.356 → 0.951`)**, **`DNMT1` (`0.674 → 0.877`)**, **`CDK4` (`0.755 → 0.851`)**, **`PARP1` (`0.599 → 0.753`)**, and **`EGFR` (`0.515 → 0.637`)**.

![Figure 1: The Modality Siloing Paradox and Subspace Rescue in CellGemma](figures/fig1_modality_siloing.png)

---

### 3.2 Polarity Blindness, Dose Fragility, Single-Cell Stability & Dual-CRISPR Additivity (Figure 2)
* **Agonist–Antagonist Polarity Blindness (Fig. 2a):** Despite knocking down `NR3C1` (#3 DOWN), `KD_NR3C1` in A549 correlated **positively** with glucocorticoid **agonists** (`Dexamethasone` #15/245, `res = +0.303`; `Triamcinolone` #22, `+0.290`; `Betamethasone` #67; `Budesonide` z-rank #11), outranking the antagonist **`Mifepristone`** (#77, `+0.232`). Applying the calibrated 12-D cross-modal adapter flipped **`Dexamethasone`** from Rank #15 (`+0.303`) to **Rank #234/245 (`-0.665`)**.
* **Dose-Response Instability (Fig. 2b):** Across 10 drugs at `0.05`, `0.5`, and `5.0 uM`, only **`2/10`** (`Entrectinib`, `Pasireotide`) showed monotonic DEG-count scaling (`median DEGs: 636 → 616 → 731`). Same-drug consistency was significantly higher for `0.5 vs 5.0 uM` (`mean cos = 0.4125`) than `0.05 vs 5.0 uM` (`0.1935`; Wilcoxon ***p* = `0.0137`**).
* **Single-Cell Stability Gap & Persister Escape (Fig. 2c):** Across 10 stratified A549 cells, in-distribution drugs showed high cell–cell consistency (`mean cos = 0.6767`) compared to OOD CRISPR (`0.4994`, dipping to `-0.100` for `KD_YAP1_WWTR1`; MWU ***p* = `2.70 × 10⁻⁴⁶`**). **`Homoharringtonine`** collapsed `SERPINE1` selectively in `5/10` high-`SERPINE1` cells (`baseline = 1.852` vs. `0.922` in `5/10` escapers; ***p* = `0.0159`**).
* **Combinatorial Dual-CRISPR Additivity (Fig. 2d):** Dual knockdowns tracked additive/dominant unions (`cos(AB, A+B) = 0.522–0.746`), with `KD_MYC_DNMT1` yielding `25` emergent top-50 DEGs.

![Figure 2: Polarity Blindness, Dose Fragility, Single-Cell Stability, and Combinatorial Dual-CRISPR](figures/fig2_polarity_dose_persister.png)

---

### 3.3 In-Distribution Immuno-Oncology Discovery in `STK11`-Null A549 (Figure 3)
Within CellGemma's validated A549 drug domain, we first identified a **`mean_delta_global` Inflation Trap**: **`11/25 (44%)`** of naive top-25 Stage-2 immune Pareto drugs emitted **zero** Stage-1 immune-upregulation genes, scoring purely from constant dataset mean-shifts (`B2M +0.0577`, `CALR +0.0472`). Filtering strictly for Stage-1 active residual tokens across all **245 FDA-approved drugs** (with **0/245** inducing PD-L1 `CD274`) prioritized 8 lead candidates (**Fig. 3a–b**) for multi-cell verification and external validation.

![Figure 3: Stage-1 Active Immuno-Sensitizing Pareto Screen in STK11-Null A549](figures/fig3_immuno_discovery.png)

---

### 3.4 Multi-Cell Penetrance, Reverse-Domain Symmetry (`K562`), and Sampling-Noise Controls (Figure 4)

#### Multi-Cell Single-Cell Penetrance in `STK11`-Null A549 (Block A, 80 runs; Fig. 4a & Table 1)
Evaluating all 8 lead drugs across **10 quantile-stratified single A549 cells** sharply separated **100%-penetrant biological hits** from single-seed stochastic artifacts:

| Drug Candidate | Class | 10-Cell Active Penetrance (`x/10` A549 Cells) | Reproducible Trade-Offs (`x/10`) | NSCLC / IO Trials | External Validation (Reactome / Europe PMC) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`Pitavastatin`** *(Tier 1)* | HMGCR statin | **`B2M`↑ `10/10`** (med rank #15.5), **`CA12`↓ `10/10`** | **None (`0/10` PD-L1, `0/10` VEGFA, `0/10` TAP1↓)** | 1 NSCLC (`NCT07351565`) / **0 IO** | **Untapped clinical white space**; statin immune remodeling in tumors (PMID `42620550`); Reactome NMD/translation (`R-HSA-975956`, FDR `4.67 × 10⁻⁸`) |
| **`Ropivacaine`** & **`Levobupivacaine`** *(Tier 1, class rep.)* | Amide local anesthetics | **`CALR`↑ `10/10` & `10/10`** (med #35 & #12.5), **`SMAD3`↓ `10/10` & `10/10`** | **None (`0/20` PD-L1, `0/20` VEGFA, `0/20` TAP1↓)** | 1 NSCLC (`NCT05172739`) / **0 IO** | **20/20 cross-drug class replication**; Reactome nuclear-receptor suppression (`R-HSA-383280`, FDR `1.17 × 10⁻²`); antitumor hydrogel & perioperative immunomodulation (PMIDs `37153743`, `29347949`, `32606749`) |
| **`Trametinib`** *(Tier 1)* | MEK1/2i | **`B2M`↑ `10/10`**, **`TGFB1`↓ `10/10`**, `TAP2`↑ `5/10` | **None (`0/10` PD-L1, `0/10` VEGFA, `0/10` TAP1↓)** | 39 NSCLC / 51 IO | Confirmed by Phase 1/1b Pembrolizumab + Trametinib trial in KRAS NSCLC (PMID `40486486`); Reactome IGF2BP downregulation (`R-HSA-428359`, FDR `3.55 × 10⁻²`) |
| **`Tucatinib`** *(Tier 2)* | HER2/ERBB2 TKI | **`B2M`↑ `9/10`**, **`CA12`↓ `9/10`**, **`SERPINE1`↓ `6/10`** | `TAP1`↓ `1/10`, `0/10` PD-L1, `0/10` VEGFA | 5 NSCLC / 9 IO *(0 `STK11`-null)* | Breast-cancer IO precedent (`NCT04789096`); `SERPINE1` = **#1 DOWN across 4/4 seeds** on medoid cell; 4/10 persister tail |
| **`Belinostat`** *(Trade-off)* | HDAC6i | **`CALR`↑ `10/10`** (med #22.5), `CA12`↓ `4/10`, `MDM2`↓ `2/10` | `VEGFA`↑ `6/10`, `TAP1`↓ `2/10` | 5 NSCLC / 3 IO (`NCT05154994`) | Completed solid-tumor dual-ICI + Belinostat precedent; reproducible `CALR`↑ with partial `VEGFA` trade-off |
| **`Glasdegib`** *(Trade-off)* | SMO inhibitor | **`B2M`↑ `10/10`, `HLA-A`↑ `10/10`, `HLA-C`↑ `10/10`**, `CALR`↑ `8/10` | **`VEGFA`↑ `10/10`** | — | Striking 100%-penetrant triple MHC-I upregulation offset by universal `VEGFA` induction |
| **`Temsirolimus`** *(Artifact caught)* | mTORC1i | **`GPNMB`↑ `0/10`** *(1-seed medoid draw did NOT replicate!)* | **`TAP1`↓ `7/10`**, **`VEGFA`↑ `10/10`** | 27 NSCLC / 16 IO | Despite mTORC1/TFEB→GPNMB literature (PMIDs `41258504`, `41779042`, `42386964`), multi-cell QC exposes `GPNMB` as a 1-seed artifact while confirming reproducible `TAP1` loss |

#### Mirror-Domain Symmetry Proof in K562 (Block B, 85 runs; Fig. 4b)
Evaluating all 16 positive-control CRISPR knockdowns + 69 FDA drugs in **K562** (the *reverse* domain: native CRISPRi training, OOD drugs) established three general laws:
1. **On-target CRISPR fidelity doubles in the native CRISPRi domain** (`31.2%` [5/16] in K562 vs. `13.9%` in A549), cleanly knocking down the exact Replogle essentials (`XPO1` #1, `PSMB5` #2, `PARP1` #5, `TYMS` #9, `CDK4` #359).
2. **Modality Siloing and Polarity Blindness replicate identically across lineages:** K562 intra-modal cosine (`CC = 0.251`, `DD = 0.197`) exceeds cross-modal (`CD = 0.111`, MWU ***p* = `6.31 × 10⁻⁸²`**), zero-shot cross-modal inhibitor AUROC remains at chance (**`0.5169`**, *p* = `0.702`), and `KD_NR3C1` again ranks agonists **`Dexamethasone` (#14/69)**, **`Triamcinolone` (#16/69)**, and **`Betamethasone` (#26/69)** ahead of antagonist **`Mifepristone` (#34/69)**.
3. **Necessary Condition for Linear Subspace Rescue:** In K562, because drugs are OOD, intra-modal drug–drug shared-target AUROC collapses to chance (**`0.5314`**, *p* = `0.175`, n.s.)—and correspondingly, strict LOPO Ridge alignment fails across all $(k, \lambda)$ settings (`0.353–0.504`, `0.4617` at $k=12,\lambda=10$). Thus, linear subspace rotation rescues unseen cross-modal pathways **if and only if the target pharmacological manifold is itself in-distribution and structured** (as in A549, `0.5951`, *p* = `1.18 × 10⁻⁶`).

#### Autoregressive Sampling-Noise Control & Epistemic Uncertainty (Block C, 20 runs; Fig. 4c)
Across 3 independent random seeds (`temp = 0.7`) plus deterministic greedy decoding on A549 medoid cell `23`:
* **In-distribution drugs are highly reproducible:** seed-to-seed cosine = **`0.850`** (`Pitavastatin`), **`0.894`** (`Tucatinib`), **`0.874`** (`Panobinostat`) (mean **`0.873`**; vs. greedy **`0.891`**), reproducing key hits **4/4 times** (`Tucatinib` `SERPINE1` #1 DOWN `4/4` & `B2M` UP `4/4`; `Pitavastatin` `B2M` UP `4/4`; `Panobinostat` `MDM2` DOWN `4/4` & `CALR` UP `4/4`).
* This **rules out sampling noise** as the cause of both the low-dose collapse (`0.05 vs 5.0 uM` cosine `0.194`—**4.5× lower** than sampling noise `0.873`) and across-cell heterogeneity (`0.677`).
* **Zero-Label Epistemic Uncertainty Detector:** Core essential `KD_XPO1` (which achieved `0.980` cross-modal AUROC) matched drug stability (`seed cos = 0.833`, vs. greedy `0.893`), whereas OOD signaling `KD_MTOR` (which failed at `0.096`) plunged to **`seed cos = 0.647`** (vs. greedy **`0.615`**)—providing an immediate, label-free reliability check before wet-lab follow-up.

![Figure 4: Multi-Cell Immuno Penetrance, Reverse-Domain K562 Validation, and Sampling-Noise Controls](figures/fig4_reviewer_verification.png)

---

## 4. Practical Guidelines for Deploying CellGemma

1. **Audit target-manifold structure before cross-modal alignment:** Zero-shot CRISPR↔Drug matching fails in both A549 (`0.503`) and K562 (`0.517`). When the drug domain is in-distribution (`intra-modal AUROC > 0.59`), a lightweight 12×12 linear subspace adapter rescues unseen pathways (`0.652`, *p* = `0.004`); when drugs are OOD, train/fine-tune natively first.
2. **Use 3-seed sampling consensus as an epistemic uncertainty gate:** Perturbations with `3-seed cosine < 0.75` (e.g., OOD `KD_MTOR` at `0.647`) indicate high predictive entropy and should be down-weighted.
3. **Require multi-cell penetrance and Stage-1 active-token filtering:** Filtering Stage-1 tokens eliminates the `44%` `mean_delta_global` inflation trap, and 10-cell penetrance eliminates 1-seed artifacts (`Temsirolimus` `GPNMB` `0/10`) while isolating 100%-penetrant translational leads (`Pitavastatin`, `Ropivacaine`/`Levobupivacaine`, `Trametinib`, `Tucatinib`).
4. **Prospective wet-lab validation remains mandatory:** All candidates represent *in silico* hypotheses requiring flow cytometry (`B2M`/`HLA-I`, surface `CALR`), `SERPINE1`/`SMAD3` qPCR/Western blots, and T-cell co-culture assays in `KRAS` G12S / `STK11`-null NSCLC models.

---

## 5. Data & External Literature Sources

* **Model & Decoders:** `google/cellgemma-e4b` (Apache 2.0, Hugging Face).
* **Pathway Enrichment:** Reactome Analysis Service (https://reactome.org/).
* **Clinical Trial Registry:** ClinicalTrials.gov APIv2 (https://clinicaltrials.gov/): `NCT04789096`, `NCT07351565`, `NCT05172739`, `NCT05154994`.
* **Europe PMC Open-Access Primary Literature:**
  1. Dual tumour-myeloid targeting of glioblastoma with GPNMB CAR-T cells (*Nature*, 2026) — https://europepmc.org/article/MED/42386964
  2. Immunohistochemical expression of GPNMB in TFEB-rearranged and TFEB-amplified renal cell carcinomas (*Virchows Archiv*, 2026) — https://europepmc.org/article/MED/41779042
  3. Macrophages lacking TSC2 have mTORC1-dependent increased GPNMB (*Scientific Reports*, 2025) — https://europepmc.org/article/MED/41258504
  4. A Phase 1/1B Trial of Pembrolizumab and Trametinib in Advanced NSCLC Enriched for KRAS Mutations (*JTO Clinical and Research Reports*, 2025) — https://europepmc.org/article/MED/40486486
  5. Inflammatory immune remodeling and statin sensitivity in glioblastoma (*Frontiers in Oncology*, 2026) — https://europepmc.org/article/MED/42620550
  6. Analgesic and potentiated photothermal therapy with ropivacaine-loaded hydrogels (*Theranostics*, 2023) — https://europepmc.org/article/MED/37153743
  7. Ropivacaine inhibits growth, migration and invasion of gastric cancer (*OncoTargets and Therapy*, 2020) — https://europepmc.org/article/MED/32606749
  8. Effects of surgery and anesthetic choice on immunosuppression and cancer recurrence (2018) — https://europepmc.org/article/MED/29347949
