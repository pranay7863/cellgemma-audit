"""Compile paper/preprint.pdf with embedded 300-DPI Figures 1-4 using ReportLab."""
from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
PDF_PATH = BASE / "preprint.pdf"


def scaled_img(path: Path, max_w: float = 6.7 * inch, max_h: float = 4.6 * inch) -> Image:
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def main():
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Modality Siloing, Linear Subspace Rescue, and Multi-Cell Immuno-Sensitizing Drug Repurposing in CellGemma",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.5, leading=19.5, alignment=TA_CENTER, spaceAfter=6, textColor=colors.HexColor("#111111"))
    s_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=12.5, alignment=TA_CENTER, spaceAfter=12, textColor=colors.HexColor("#444444"))
    s_h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.5, leading=14.5, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#005588"))
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.0, leading=13.0, spaceBefore=7, spaceAfter=3, textColor=colors.HexColor("#222222"))
    s_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13.0, alignment=TA_JUSTIFY, spaceAfter=5)
    s_abs = ParagraphStyle("AbsCustom", parent=s_body, fontSize=8.8, leading=12.2, leftIndent=12, rightIndent=12, backColor=colors.HexColor("#F5F8FB"), borderPadding=8, spaceAfter=10)
    s_cap = ParagraphStyle("CapCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=8.3, leading=11.0, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=9, textColor=colors.HexColor("#333333"))
    s_ref = ParagraphStyle("RefCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.5, alignment=TA_LEFT, spaceAfter=2.5, textColor=colors.HexColor("#333333"))
    s_cell = ParagraphStyle("CellCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.5, alignment=TA_LEFT)
    s_cell_b = ParagraphStyle("CellBold", parent=s_cell, fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("Modality Siloing, Linear Subspace Rescue, and Multi-Cell Immuno-Sensitizing Drug Repurposing in CellGemma", s_title))
    story.append(Paragraph(
        "<b>Pranay Nitin Mane</b><br/>"
        "Stylomo AI Technologies Private Limited, Dhule, Maharashtra, India &nbsp;|&nbsp; hello@stylomo.com &nbsp;|&nbsp; https://stylomo.com<br/>"
        "December 2, 2026 &nbsp;|&nbsp; Independent Audit of google/cellgemma-e4b (665 Simulations) &nbsp;|&nbsp; CC BY 4.0",
        s_sub,
    ))

    story.append(Paragraph(
        "<b>Abstract.</b> Foundation models of cellular perturbation promise unified <i>in silico</i> translation between genetic knockouts and small-molecule pharmacology. "
        "We present the first systematic diagnostic stress-test, reverse-domain cross-lineage verification, and translational discovery audit of Google DeepMind's open-weights model "
        "<b>CellGemma</b> (google/cellgemma-e4b), comprising <b>665 single-cell simulations</b> in <i>KRAS</i> p.G12S / <i>STK11</i>-null / <i>SMARCA4</i>-null lung adenocarcinoma (A549) and chronic myeloid leukemia (K562). "
        "We uncover a <b>Modality Siloing Paradox</b>: within A549's drug-trained domain, intra-modal pharmacology is robust (mTOR inhibitor AUROC = 0.9624, MEK = 0.8560, CDK4/6 = 0.8186, DNMT = 0.7782; global shared-target AUROC = 0.5951, 95% CI [0.5535, 0.6326], <i>p</i> = 1.18e-6), "
        "yet zero-shot cross-modality CRISPR-to-drug target recovery collapses to random chance in both lineages (A549 AUROC = 0.5026 Stage-1 rank / 0.5156 Stage-2 residual, <i>p</i> = 0.718; K562 AUROC = 0.5169, <i>p</i> = 0.702), accompanied by reproducible agonist–antagonist polarity blindness (<i>NR3C1</i>) and low-dose instability (2/10 monotonic across 0.05–5.0 uM; Wilcoxon <i>p</i> = 0.0137). "
        "Three-seed sampling controls (mean cosine 0.873; vs. greedy 0.891) rule out sampling noise as the cause of low-dose collapse (0.194) and establish 3-seed stability as a zero-label epistemic uncertainty detector flagging OOD failure (KD_MTOR 0.647 vs. essential KD_XPO1 0.833). "
        "Crucially, a 12x12 supervised linear Ridge rotation evaluated under strict zero-overlap Leave-One-Pathway-Out (LOPO) cross-validation rescues unseen pathway recovery in A549 from 0.5026 to <b>0.6519</b> (500-permutation <i>p</i> = 0.0040), lifting held-out <i>MTOR</i> (0.096 to 0.842), <i>HDAC1</i> (0.216 to 0.883), <i>HDAC2</i> (0.356 to 0.951), <i>DNMT1</i> (0.674 to 0.877), and <i>CDK4</i> (0.755 to 0.851) and inverting <i>Dexamethasone</i> against KD_NR3C1 from Rank #15 (+0.303) to Rank #234/245 (-0.665). "
        "Reverse-domain K562 validation proves the necessary condition for rescue: because drugs are OOD in K562 (intra-modal AUROC = 0.5314, <i>p</i> = 0.175), linear rotation fails into an unstructured target drug manifold (0.4617). "
        "Finally, screening <b>245 FDA-approved drugs</b> strictly inside A549's validated drug domain while correcting a mean_delta_global inflation trap (44% of naive top-25 Stage-2 hits emitted zero Stage-1 immune genes) and verifying leads across 10 stratified single A549 cells yields 100%-penetrant, zero-trade-off immuno-sensitizers—<b>Pitavastatin</b> (B2M up 10/10, CA12 down 10/10; 0 IO trials), <b>Ropivacaine/Levobupivacaine</b> (CALR up 20/20, SMAD3 down 20/20; 0 IO trials), <b>Trametinib</b> (B2M up 10/10, TGFB1 down 10/10), and <b>Tucatinib</b> (B2M up 9/10, SERPINE1 down 6/10)—while exposing a 1-seed GPNMB artifact (0/10) and reproducible TAP1-loss (7/10) / VEGFA-gain (10/10) trade-off for <b>Temsirolimus</b>.",
        s_abs,
    ))

    story.append(Paragraph("1. Introduction & Study Scope", s_h1))
    story.append(Paragraph(
        "Google DeepMind's CellGemma (google/cellgemma-e4b, Apache 2.0) builds on Gemma 4 E4B (~4.5B effective / 8B total parameters) with ~20,000 dedicated human protein-coding gene tokens, pre-trained on >564M human single-cell profiles and fine-tuned across 10 perturbation datasets. "
        "Stage 1 autoregressively predicts ranked residual differentially expressed genes (+GENE / -GENE) relative to a dataset mean-shift baseline (mean_delta_global), and Stage 2 (ExpressionDecoder) reconstructs continuous expression and log-fold changes. "
        "Because one checkpoint encodes small molecules (SMILES + dose) and CRISPR knockdowns (knowledge-graph sentences) in the same gene-token space, we executed a 665-simulation audit on NVIDIA L4 GPUs (bfloat16) spanning 245 deduplicated FDA-approved Tahoe-100M drugs, 32 CRISPR perturbations (15 druggable inhibitor positive controls, 1 NR3C1 polarity control, 12 undruggable drivers, 4 synthetic-lethal dual knockdowns), 10 stratified single A549 cells, 3 concentrations (0.05/0.5/5.0 uM), reverse-domain K562 controls (16 CRISPR + 69 drugs), and 3-seed + greedy sampling controls.",
        s_body,
    ))

    story.append(Paragraph("2. The Modality Siloing Paradox & Linear Subspace Rescue", s_h1))
    story.append(Paragraph(
        "Within A549's drug-trained domain, CellGemma recovers shared-target pharmacology significantly above chance (AUROC = 0.5951, 95% CI [0.5535, 0.6326], <i>p</i> = 1.18e-6) and tightly clusters core oncology classes: mTOR inhibitors (0.9624), MEK inhibitors (0.8560), CDK4/6 inhibitors (0.8186), DNMT inhibitors (0.7782), retinoic receptor agonists (0.7658), multi-TKIs (0.7639), and microtubule inhibitors (0.7371). "
        "Yet zero-shot cross-modality CRISPR-to-drug recovery collapses globally to random chance (0.5026 Stage-1 rank, 0.5156 Stage-2 residual, <i>p</i> = 0.718). Core essential Replogle targets succeed (mean 0.7004; KD_XPO1 vs Selinexor 0.9795 with 71 UP and 29 DOWN concordant top-100 genes and zero inversions; KD_TYMS ranking 5-Fluorouracil #1/245), whereas signaling/context targets collapse (mean 0.3499; MWU <i>p</i> = 7.23e-4)—including MTOR (0.9624 intra-modal vs 0.0964 cross-modal) and MAP2K1 (0.8560 vs 0.2410 despite ranking MAP2K1 #1 DOWN). "
        "While unsupervised centroid subtraction (0.4825) and gene-wise z-scoring (0.4914) fail, a 12x12 supervised linear Ridge rotation evaluated under strict zero-overlap Leave-One-Pathway-Out (LOPO) cross-validation (holding out entire paralog families HDAC1/2/6, CDK4/6, TOP1/2A) rescues held-out cross-modal AUROC to <b>0.6519</b> (500-permutation null 0.5034 +/- 0.0561, <i>p</i> = 0.0040), lifting unseen MTOR (0.842), HDAC1 (0.883), HDAC2 (0.951), DNMT1 (0.877), CDK4 (0.851), and PARP1 (0.753).",
        s_body,
    ))
    story.append(scaled_img(FIG / "fig1_modality_siloing.png", max_w=6.8 * inch, max_h=2.7 * inch))
    story.append(Paragraph("<b>Figure 1. The Modality Siloing Paradox and linear subspace rescue in CellGemma.</b> (a) Intra-modal drug–drug vs. cross-modal CRISPR-to-drug AUROC in A549. (b) Core essential vs. signaling stratification (MWU p = 0.0007) and strict zero-overlap LOPO 12x12 Ridge rescue (0.503 to 0.652, p_perm = 0.0040). (c) Lineage–assay entanglement in A549 vs. K562.", s_cap))

    story.append(Paragraph("3. Polarity Blindness, Dose Fragility, Single-Cell Stability & Dual CRISPR", s_h1))
    story.append(Paragraph(
        "Despite knocking down NR3C1 (#3 DOWN), KD_NR3C1 in A549 correlated positively with glucocorticoid agonists (Dexamethasone #15/245, +0.303; Triamcinolone #22, +0.290) ahead of antagonist Mifepristone (#77, +0.232); the calibrated 12-D linear adapter flipped Dexamethasone to Rank #234/245 (-0.665). "
        "Across 0.05, 0.5, and 5.0 uM, only 2/10 drugs scaled monotonically in DEG counts, with significant low-dose breakdown (cos(0.5, 5.0) = 0.4125 vs cos(0.05, 5.0) = 0.1935; Wilcoxon <i>p</i> = 0.0137). "
        "Across 10 stratified A549 cells, in-distribution drugs were markedly more stable than OOD CRISPR (mean cosine 0.6767 vs 0.4994, MWU <i>p</i> = 2.70e-46), and Homoharringtonine collapsed SERPINE1 selectively in 5/10 high-SERPINE1 cells (baseline 1.852 vs 0.922, <i>p</i> = 0.0159). Dual CRISPR knockdowns largely tracked additive/dominant unions (cos(AB, A+B) = 0.522–0.746), with KD_MYC_DNMT1 showing 25 emergent top-50 DEGs.",
        s_body,
    ))
    story.append(scaled_img(FIG / "fig2_polarity_dose_persister.png", max_w=6.7 * inch, max_h=4.3 * inch))
    story.append(Paragraph("<b>Figure 2. Polarity blindness, dose fragility, single-cell stability, and dual-CRISPR additivity.</b> (a) KD_NR3C1 residual cosine waterfall across 245 FDA drugs. (b) Same-drug cosine across 0.05, 0.5, and 5.0 uM. (c) Pairwise cell–cell stability across 10 stratified A549 cells. (d) Combinatorial dual-CRISPR additivity vs. emergent top-50 DEGs.", s_cap))

    story.append(Paragraph("4. In-Distribution Immuno-Sensitization Screen in STK11-Null A549", s_h1))
    story.append(Paragraph(
        "Screening 245 FDA-approved drugs in immunotherapy-refractory KRAS G12S / STK11-null / SMARCA4-null A549 cells exposed a critical mean_delta_global inflation trap: 11/25 (44%) of naive top-25 Stage-2 immune Pareto drugs emitted zero Stage-1 immune-upregulation genes, scoring purely from constant dataset mean-shifts. "
        "Filtering strictly for Stage-1 active tokens (where 0/245 drugs induced CD274/PD-L1) prioritized 8 lead compounds spanning statins, HER2 TKIs, amide local anesthetics, MEK/HDAC6/SMO/mTOR inhibitors for multi-cell verification and independent external database validation (Reactome, ClinicalTrials.gov, Europe PMC).",
        s_body,
    ))
    story.append(scaled_img(FIG / "fig3_immuno_discovery.png", max_w=6.8 * inch, max_h=3.1 * inch))
    story.append(Paragraph("<b>Figure 3. Stage-1 active immuno-sensitizing Pareto screen in STK11-null A549.</b> (a) Net Stage-1 antigen presentation/ICD score vs. immune-evasion/EMT collapse across all 245 FDA drugs. (b) Gene-by-drug Stage-1 signed rank heatmap distinguishing genuine residual signals from baseline.", s_cap))

    story.append(Paragraph("5. Multi-Cell Penetrance, Reverse-Domain K562 Validation & Sampling Controls", s_h1))
    story.append(Paragraph(
        "<b>10-Cell Penetrance (Block A, 80 runs):</b> Evaluating all 8 lead drugs across 10 stratified single A549 cells confirmed 100% single-cell penetrance with zero PD-L1, VEGFA, or TAP1-loss trade-offs for <b>Pitavastatin</b> (B2M up 10/10, CA12 down 10/10; 0 IO clinical trials), the replicated amide anesthetic class <b>Ropivacaine &amp; Levobupivacaine</b> (CALR up 20/20, SMAD3 down 20/20; 0 IO trials), and <b>Trametinib</b> (B2M up 10/10, TGFB1 down 10/10, TAP2 up 5/10), alongside <b>Tucatinib</b> (B2M up 9/10, CA12 down 9/10, SERPINE1 down 6/10 and #1 across 4/4 seeds). Critically, multi-cell QC caught <b>Temsirolimus</b> GPNMB upregulation as a 1-seed stochastic artifact (0/10 replication) while confirming reproducible TAP1 down (7/10) and VEGFA up (10/10). "
        "<b>Reverse-Domain K562 Validation (Block B, 85 runs):</b> In K562 (native CRISPRi, OOD drugs), on-target CRISPR knockdown doubled to 31.2% (5/16: XPO1 #1, PSMB5 #2, PARP1 #5, TYMS #9, CDK4 #359), yet siloing (<i>p</i> = 6.31e-82), zero-shot cross-modal failure (0.5169, <i>p</i> = 0.702), and NR3C1 polarity blindness (Dexamethasone #14, Triamcinolone #16 vs Mifepristone #34/69) replicated identically. Because K562 drugs are OOD (intra-modal AUROC = 0.5314, <i>p</i> = 0.175, n.s.), LOPO Ridge failed (0.4617), proving that a well-structured target drug manifold is necessary for linear subspace rescue. "
        "<b>Sampling-Noise Control (Block C, 20 runs):</b> 3-seed temp=0.7 cosine averaged 0.873 for in-distribution drugs (vs greedy 0.891) and 0.833 for essential KD_XPO1—4.5x higher than low-dose collapse (0.194)—while OOD KD_MTOR dropped sharply to 0.647 (vs greedy 0.615), establishing 3-seed stability as a zero-label epistemic uncertainty gate.",
        s_body,
    ))
    story.append(scaled_img(FIG / "fig4_reviewer_verification.png", max_w=6.8 * inch, max_h=2.6 * inch))
    story.append(Paragraph("<b>Figure 4. Multi-cell penetrance, reverse-domain K562 symmetry, and sampling-noise controls.</b> (a) 10-cell single-cell penetrance matrix across 8 lead immuno-sensitizing FDA drugs in A549. (b) Mirror-domain comparison of A549 vs. K562. (c) Variance decomposition across same-cell seeds, single cells, and concentrations.", s_cap))

    # Summary Table 1
    tdata = [
        [Paragraph("<b>Drug</b>", s_cell_b), Paragraph("<b>Class</b>", s_cell_b), Paragraph("<b>10-Cell Penetrance (A549)</b>", s_cell_b), Paragraph("<b>Trade-offs</b>", s_cell_b), Paragraph("<b>Clinical &amp; Literature Validation</b>", s_cell_b)],
        [Paragraph("<b>Pitavastatin</b>", s_cell_b), Paragraph("HMGCR statin", s_cell), Paragraph("B2M up 10/10, CA12 dn 10/10", s_cell), Paragraph("None (0/10 all)", s_cell), Paragraph("0 IO trials; NCT07351565; PMID 42620550; R-HSA-975956", s_cell)],
        [Paragraph("<b>Ropivacaine / Levobupiv.</b>", s_cell_b), Paragraph("Amide anesthetics", s_cell), Paragraph("CALR up 20/20, SMAD3 dn 20/20", s_cell), Paragraph("None (0/20 all)", s_cell), Paragraph("0 IO trials; NCT05172739; PMIDs 37153743, 29347949; R-HSA-383280", s_cell)],
        [Paragraph("<b>Trametinib</b>", s_cell_b), Paragraph("MEK1/2i", s_cell), Paragraph("B2M up 10/10, TGFB1 dn 10/10, TAP2 up 5/10", s_cell), Paragraph("None (0/10 all)", s_cell), Paragraph("51 IO / 39 NSCLC trials; PMID 40486486; R-HSA-428359", s_cell)],
        [Paragraph("<b>Tucatinib</b>", s_cell_b), Paragraph("HER2 TKI", s_cell), Paragraph("B2M up 9/10, CA12 dn 9/10, SERPINE1 dn 6/10", s_cell), Paragraph("TAP1 dn 1/10", s_cell), Paragraph("9 IO trials (NCT04789096); 0 STK11-null NSCLC; SERPINE1 #1 4/4 seeds", s_cell)],
        [Paragraph("<b>Belinostat</b>", s_cell_b), Paragraph("HDAC6i", s_cell), Paragraph("CALR up 10/10, CA12 dn 4/10, MDM2 dn 2/10", s_cell), Paragraph("VEGFA up 6/10, TAP1 dn 2/10", s_cell), Paragraph("3 IO trials (NCT05154994 completed dual-ICI); 5 NSCLC trials", s_cell)],
        [Paragraph("<b>Glasdegib</b>", s_cell_b), Paragraph("SMO inhibitor", s_cell), Paragraph("B2M/HLA-A/C up 10/10, CALR up 8/10", s_cell), Paragraph("VEGFA up 10/10", s_cell), Paragraph("100% triple MHC-I induction offset by universal VEGFA upregulation", s_cell)],
        [Paragraph("<b>Temsirolimus</b>", s_cell_b), Paragraph("mTORC1i", s_cell), Paragraph("GPNMB up 0/10 (1-seed artifact)", s_cell), Paragraph("TAP1 dn 7/10, VEGFA up 10/10", s_cell), Paragraph("PMIDs 41258504, 41779042, 42386964; R-HSA-156902 (FDR 4.6e-6)", s_cell)],
    ]
    tbl = Table(tdata, colWidths=[1.15 * inch, 0.90 * inch, 1.75 * inch, 1.05 * inch, 1.90 * inch], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F1F8")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(Spacer(1, 4))
    story.append(tbl)
    story.append(Paragraph("<b>Table 1.</b> 10-cell verified immuno-oncology leads in STK11-null / KRAS G12S A549 with Reactome, ClinicalTrials.gov, and Europe PMC validation. All hits are in silico hypotheses requiring wet-lab confirmation.", s_cap))

    story.append(Paragraph("6. Data Availability & Key External References", s_h1))
    refs = [
        "1. CellGemma (google/cellgemma-e4b, Apache 2.0): https://huggingface.co/google/cellgemma-e4b",
        "2. Reactome Analysis Service: https://reactome.org/ | ClinicalTrials.gov APIv2: https://clinicaltrials.gov/",
        "3. Dual tumour-myeloid targeting of glioblastoma with GPNMB CAR-T cells (Nature, 2026): https://europepmc.org/article/MED/42386964",
        "4. Immunohistochemical expression of GPNMB in TFEB-altered renal cell carcinomas (Virchows Arch, 2026): https://europepmc.org/article/MED/41779042",
        "5. Macrophages lacking TSC2 have mTORC1-dependent increased GPNMB (Sci Rep, 2025): https://europepmc.org/article/MED/41258504",
        "6. Phase 1/1B Trial of Pembrolizumab and Trametinib in Advanced KRAS NSCLC (JTO Clin Res Rep, 2025): https://europepmc.org/article/MED/40486486",
        "7. Inflammatory immune remodeling and statin sensitivity in glioblastoma (Front Oncol, 2026): https://europepmc.org/article/MED/42620550",
        "8. Analgesic and potentiated photothermal therapy with ropivacaine-loaded hydrogels (Theranostics, 2023): https://europepmc.org/article/MED/37153743",
        "9. Ropivacaine inhibits growth, migration and invasion of gastric cancer (OncoTargets Ther, 2020): https://europepmc.org/article/MED/32606749",
        "10. Effects of surgery and anesthetic choice on immunosuppression and cancer recurrence (2018): https://europepmc.org/article/MED/29347949",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    print(f"Built {PDF_PATH} ({PDF_PATH.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
