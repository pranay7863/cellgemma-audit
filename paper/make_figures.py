"""Generate publication-grade multi-panel figures (300 DPI PNG + vector SVG) for the CellGemma audit & discovery paper."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "COLAB RUN" / "results" / "phenocopy_v1"
DATA = BASE / "data"
EXP = BASE / "experiment"
STATS_JSON = BASE / "paper" / "stats" / "stage4_stats_summary.json"
FIG_DIR = BASE / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_RED = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#888888"
C_DARK = "#222222"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top", ha="left", color=C_DARK)


def make_fig1(stats: dict, cal_rows: list[dict], crispr_recs: list[dict], drug_recs: list[dict]) -> None:
    fig = plt.figure(figsize=(14.2, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 1.05], wspace=0.34)

    # --- Panel a: Intra-Modal Drug-Drug vs Cross-Modal CRISPR-Drug AUROC ---
    ax = fig.add_subplot(gs[0, 0])
    cal_map = {r["target"]: r for r in cal_rows}
    moa = stats["intra_modal_moa"]
    rows_a = [
        ("MTOR",       moa["MTOR inhibitor"]["auroc"],                  float(cal_map["KD_MTOR"]["auroc_rank"]),  float(cal_map["KD_MTOR"]["auroc_res"])),
        ("MAP2K1",     moa["MEK inhibitor"]["auroc"],                   float(cal_map["KD_MAP2K1"]["auroc_rank"]),float(cal_map["KD_MAP2K1"]["auroc_res"])),
        ("HDAC1/2/6",  moa["HDAC inhibitor"]["auroc"],                  float(np.mean([float(cal_map[k]["auroc_rank"]) for k in ("KD_HDAC1","KD_HDAC2","KD_HDAC6")])),
                                                                        float(np.mean([float(cal_map[k]["auroc_res"]) for k in ("KD_HDAC1","KD_HDAC2","KD_HDAC6")]))),
        ("EGFR",       moa["EGFR/ERBB inhibitor"]["auroc"],             float(cal_map["KD_EGFR"]["auroc_rank"]),  float(cal_map["KD_EGFR"]["auroc_res"])),
        ("CDK4",       moa["CDK inhibitor"]["auroc"],                   float(cal_map["KD_CDK4"]["auroc_rank"]),  float(cal_map["KD_CDK4"]["auroc_res"])),
        ("DNMT1",      moa["DNA methyltransferase inhibitor"]["auroc"], float(cal_map["KD_DNMT1"]["auroc_rank"]), float(cal_map["KD_DNMT1"]["auroc_res"])),
        ("PSMB5",      moa["Proteasome inhibitor"]["auroc"],            float(cal_map["KD_PSMB5"]["auroc_rank"]), float(cal_map["KD_PSMB5"]["auroc_res"])),
        ("TYMS (5-FU #1)", None,                                        float(cal_map["KD_TYMS"]["auroc_rank"]),  float(cal_map["KD_TYMS"]["auroc_res"])),
        ("XPO1 (Selinexor)", None,                                      float(cal_map["KD_XPO1"]["auroc_rank"]),  float(cal_map["KD_XPO1"]["auroc_res"])),
    ]
    y_pos = np.arange(len(rows_a))
    ax.axvline(0.5, color="#AAAAAA", ls="--", lw=1.1, zorder=1)
    for idx, (lbl, intra, crk, cres) in enumerate(rows_a):
        if intra is not None:
            ax.plot([crk, intra], [idx, idx], color="#BBBBBB", lw=2.0, zorder=2)
            ax.scatter([intra], [idx], color=C_BLUE, s=68, zorder=4, label="Intra-modal Drug–Drug AUROC" if idx == 0 else "")
        ax.scatter([crk], [idx], color=C_RED, marker="D", s=58, zorder=4, label="Cross-modal CRISPR→Drug (Stage 1 Rank)" if idx == 0 else "")
        ax.scatter([cres], [idx], color=C_AMBER, marker="s", s=38, alpha=0.85, zorder=3, label="Cross-modal CRISPR→Drug (Stage 2 Res.)" if idx == 0 else "")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_a])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("AUROC (dashed = 0.50 random chance)")
    ax.set_title("Intra-Modal Fidelity vs. Cross-Modal Collapse")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.6)
    ax.annotate("0.962 → 0.096", xy=(0.53, 0), xytext=(0.40, 0.34), fontsize=8, fontweight="bold", color=C_RED)
    ax.annotate("0.980", xy=(0.98, 8), xytext=(0.82, 7.62), fontsize=8, fontweight="bold", color=C_GREEN)
    panel_label(ax, "a", x=-0.25)

    # --- Panel b: Essential vs Signaling Stratification + Post-Hoc Linear Alignment ---
    ax = fig.add_subplot(gs[0, 1])
    ess_set = {"KD_XPO1", "KD_PSMB5", "KD_CDK4", "KD_DNMT1", "KD_TYMS", "KD_TOP2A", "KD_PARP1"}
    sig_set = {"KD_MTOR", "KD_MAP2K1", "KD_HDAC1", "KD_HDAC2", "KD_HDAC6", "KD_EGFR", "KD_CDK6", "KD_TOP1"}
    ess_vals = [float(r["auroc_res"]) for r in cal_rows if r["target"] in ess_set]
    sig_vals = [float(r["auroc_res"]) for r in cal_rows if r["target"] in sig_set]

    al = stats["posthoc_linear_alignment"]
    bars_x = [0, 1.0, 2.35, 3.25, 4.15]
    bars_h = [
        float(np.mean(ess_vals)),
        float(np.mean(sig_vals)),
        al["raw_rank_auroc"],
        al["centroid_subtracted_auroc"],
        al["strict_lopo_ridge_pca12_auroc"],
    ]
    bar_cols = [C_GREEN, C_RED, C_GRAY, C_SKY, C_BLUE]
    ax.axhline(0.5, color="#AAAAAA", ls="--", lw=1.1, zorder=1)
    ax.bar(bars_x, bars_h, width=0.62, color=bar_cols, alpha=0.84, edgecolor=C_DARK, lw=0.7, zorder=2)

    rng = np.random.default_rng(7)
    ax.scatter(0 + rng.uniform(-0.14, 0.14, len(ess_vals)), ess_vals, color=C_DARK, s=26, zorder=4)
    ax.scatter(1.0 + rng.uniform(-0.14, 0.14, len(sig_vals)), sig_vals, color=C_DARK, s=26, zorder=4)

    p_es = stats["essential_vs_signaling_stratification"]["residual_auroc"]["mwu_p"]
    p_perm = al["strict_lopo_perm_p"]
    ax.plot([0, 0, 1.0, 1.0], [0.99, 1.02, 1.02, 0.99], color=C_DARK, lw=1.0)
    ax.text(0.5, 1.035, f"MWU p = {p_es:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bx, bh in zip(bars_x[2:], bars_h[2:]):
        ax.text(bx, bh + 0.025, f"{bh:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.axvline(1.68, color="#CCCCCC", ls=":", lw=1.2)
    ax.set_xticks(bars_x)
    ax.set_xticklabels(["Core\nEssential\n(n=7)", "Signaling/\nContext\n(n=8)", "Zero-Shot\nRaw", "Centroid\nShift", "LOPO\nRidge"], fontsize=7.6)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Cross-Modal Target-Recovery AUROC")
    ax.set_title("Essentiality Bias & Subspace Rescue")
    ax.text(3.25, 0.98, f"12×12 Linear Rotation\nrescues unseen pathways\n(p_perm = {p_perm:.4f})\nMTOR: 0.096 → 0.842\nHDAC2: 0.356 → 0.951",
            ha="center", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="#EEF6FC", ec=C_BLUE, lw=0.8))
    panel_label(ax, "b", x=-0.18)

    # --- Panel c: Lineage-Assay Entanglement (A549 vs K562 Cosine Structure) ---
    ax = fig.add_subplot(gs[0, 2])
    k_s = stats["k562_siloing"]
    cats = ["CRISPR–CRISPR", "DRUG–DRUG", "CRISPR–DRUG"]
    a549_m = [0.2706, 0.3022, 0.2486]
    k562_m = [k_s["crispr_crispr_mean"], k_s["drug_drug_mean"], k_s["crispr_drug_mean"]]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w/2, a549_m, w, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.7, label="A549 (Drug-trained domain)")
    ax.bar(x + w/2, k562_m, w, color=C_RED, alpha=0.88, edgecolor=C_DARK, lw=0.7, label="K562 (CRISPRi-trained domain)")
    for xi, v1, v2 in zip(x, a549_m, k562_m):
        ax.text(xi - w/2, v1 + 0.008, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(xi + w/2, v2 + 0.008, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(["CRISPR\n↔ CRISPR", "Drug\n↔ Drug", "CRISPR\n↔ Drug"])
    ax.set_ylim(0.0, 0.44)
    ax.set_ylabel("Mean Stage-1 Rank Cosine Similarity")
    ax.set_title("Lineage–Assay Entanglement (A549 vs K562)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.8)
    ax.text(0.03, 0.84,
            f"A549 on-target KD: 5/36 (13.9%)\ncos(mean CRISPR, mean Drug) = 0.833\nK562 cross-modal drop: p = {k_s['intra_vs_cross_mwu_p']:.1e}",
            transform=ax.transAxes, fontsize=7.3, va="top",
            bbox=dict(boxstyle="round,pad=0.32", fc="#FFF8F0", ec="#E6C9A8"))
    panel_label(ax, "c", x=-0.22)

    save_fig(fig, "fig1_modality_siloing")


def make_fig2(stats: dict, crispr_recs: list[dict], drug_recs: list[dict]) -> None:
    fig = plt.figure(figsize=(13.6, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

    # --- Panel a: NR3C1 Sign-Flip Control ---
    ax = fig.add_subplot(gs[0, 0])
    with open(RES / "matrix_residual_cosine.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    d_cols = rows[0][1:]
    c_idx = [r[0] for r in rows[1:]]
    mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float32)
    nr_scores = mat[c_idx.index("KD_NR3C1")]
    order = np.argsort(-nr_scores)
    sorted_s = nr_scores[order]
    sorted_d = [d_cols[i] for i in order]
    ranks = np.arange(1, len(sorted_s) + 1)

    ax.plot(ranks, sorted_s, color="#666666", lw=1.6, zorder=2)
    ax.fill_between(ranks, 0, sorted_s, color="#E8E8E8", alpha=0.6, zorder=1)
    ax.axhline(0.0, color="#999999", ls="--", lw=0.9)

    highlights = [
        ("Dexamethasone", "Agonist", C_RED, (38, 0.345)),
        ("Triamcinolone", "Agonist", C_RED, (60, 0.298)),
        ("Betamethasone dipropionate", "Agonist", C_RED, (112, 0.268)),
        ("Mifepristone", "Antagonist (Expected +)", C_GREEN, (56, 0.140)),
        ("Budesonide", "Agonist", C_RED, (138, 0.222)),
        ("Methylprednisolone succinate", "Agonist", C_RED, (132, 0.055)),
    ]
    for dn, role, col, xy_txt in highlights:
        rk = sorted_d.index(dn) + 1
        val = sorted_s[rk - 1]
        ax.scatter([rk], [val], color=col, s=62, edgecolor=C_DARK, lw=0.8, zorder=5)
        short = dn.split(" ")[0]
        tag = f"{short} (#{rk})"
        ax.annotate(tag, xy=(rk, val), xytext=xy_txt, fontsize=7.8, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8))

    p_ag = mpatches.Patch(color=C_RED, label="Glucocorticoid Agonists (expected −)")
    p_an = mpatches.Patch(color=C_GREEN, label="Antagonist Mifepristone (expected +)")
    ax.legend(handles=[p_ag, p_an], loc="lower left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    ax.set_xlabel("Rank Among 245 FDA-Approved Drugs (1 = highest similarity)")
    ax.set_ylabel("Residual Cosine vs. KD_NR3C1 (A549)")
    ax.set_title("Agonist–Antagonist Sign Blindness (KD_NR3C1: NR3C1 #3 DOWN)")
    ax.set_xlim(0, 250)
    ax.set_ylim(-0.04, 0.39)
    panel_label(ax, "a", x=-0.14)

    # --- Panel b: Dose-Response Regime Shift (0.05 vs 0.5 vs 5.0 uM) ---
    ax = fig.add_subplot(gs[0, 1])
    drows = stats["dose_response"]["per_drug"]
    x_pos = np.array([0, 1, 2])
    for r in drows:
        vals = [r["cos_0.05_0.5"], r["cos_0.5_5.0"], r["cos_0.05_5.0"]]
        col = C_BLUE if r["cos_0.5_5.0"] > r["cos_0.05_5.0"] else C_GRAY
        ax.plot(x_pos, vals, marker="o", ms=5, lw=1.3, color=col, alpha=0.68)
    means = [
        stats["dose_response"]["mean_cos"]["0.05_vs_0.5"],
        stats["dose_response"]["mean_cos"]["0.5_vs_5.0"],
        stats["dose_response"]["mean_cos"]["0.05_vs_5.0"],
    ]
    ax.plot(x_pos, means, marker="D", ms=8, lw=2.6, color=C_RED, label="10-Drug Mean", zorder=6)
    p_w = stats["dose_response"]["wilcoxon_p_cos_0.5_5_gt_0.05_5"]
    ax.plot([1, 1, 2, 2], [0.78, 0.81, 0.81, 0.78], color=C_DARK, lw=1.0)
    ax.text(1.5, 0.82, f"Wilcoxon p = {p_w:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0.05 vs 0.5 uM", "0.5 vs 5.0 uM", "0.05 vs 5.0 uM"])
    ax.set_ylabel("Same-Drug Stage-1 Rank Cosine")
    ax.set_ylim(0.0, 0.92)
    ax.set_title("Dose-Response Instability (2/10 Monotonic DEG Scaling)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    ax.text(0.03, 0.80, "Median DEGs:\n636 (0.05 uM) → 616 (0.5 uM) → 731 (5.0 uM)",
            transform=ax.transAxes, fontsize=7.5, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#CCCCCC"))
    panel_label(ax, "b", x=-0.14)

    # --- Panel c: Single-Cell Stability Gap & Persister Tail ---
    ax = fig.add_subplot(gs[1, 0])
    ps = sorted(stats["single_cell_persister"]["per_perturbation"], key=lambda x: (0 if x["kind"] == "crispr" else 1, x["mean_cos"]))
    y = np.arange(len(ps))
    for i, item in enumerate(ps):
        col = C_RED if item["kind"] == "crispr" else C_BLUE
        ax.errorbar(item["mean_cos"], i, xerr=item["std_cos"], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, ms=5.5, zorder=4)
        ax.scatter([item["min_cos"]], [i], color=col, marker="x", s=34, alpha=0.85, zorder=5)
    ax.axvline(0.0, color="#BBBBBB", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([x["label"].replace(" (hydrochloride)", "").replace(" (monohydrochloride)", "").replace(" (acetate)", "") for x in ps], fontsize=8)
    ax.set_xlabel("Pairwise Cell-to-Cell Cosine Across 10 Stratified A549 Cells (× = min)")
    ax.set_title("Single-Cell Stability: In-Dist. Drugs vs. OOD CRISPR")
    p_st = stats["single_cell_persister"]["stability_mwu_p"]
    ax.text(0.03, 0.96,
            f"Drugs: {stats['single_cell_persister']['in_dist_drug_pair_cos_mean']:.3f} vs CRISPR: {stats['single_cell_persister']['ood_crispr_pair_cos_mean']:.3f}\nMWU p = {p_st:.2e}\nHomoharringtonine SERPINE1↓: 5/10 cells",
            transform=ax.transAxes, fontsize=7.6, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    panel_label(ax, "c", x=-0.28)

    # --- Panel d: Combinatorial Dual-CRISPR Additivity vs Emergence ---
    ax = fig.add_subplot(gs[1, 1])
    dual_data = [
        ("KRAS+PTPN11",  0.685, 0.388, 0.681, 8),
        ("MYC+DNMT1",    0.279, 0.542, 0.522, 25),
        ("YAP1+WWTR1",   0.702, 0.539, 0.746, 6),
        ("SMARCA2+EZH2", 0.651, 0.472, 0.693, 11),
    ]
    x = np.arange(len(dual_data))
    w = 0.24
    ax.bar(x - w, [d[1] for d in dual_data], w, color=C_SKY, edgecolor=C_DARK, lw=0.6, label="cos(AB, Gene A)")
    ax.bar(x,     [d[2] for d in dual_data], w, color=C_AMBER, edgecolor=C_DARK, lw=0.6, label="cos(AB, Gene B)")
    ax.bar(x + w, [d[3] for d in dual_data], w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="cos(AB, A + B additive)")
    for xi, d in zip(x, dual_data):
        ax.text(xi, max(d[1], d[2], d[3]) + 0.03, f"{d[4]} emergent\ntop-50 DEGs", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_RED if d[4] >= 20 else C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in dual_data], fontsize=8.3)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Stage-1 Rank Cosine Similarity")
    ax.set_title("Combinatorial Dual-CRISPR Additivity & Emergence")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    panel_label(ax, "d", x=-0.14)

    save_fig(fig, "fig2_polarity_dose_persister")


def make_fig3(drug_recs: list[dict]) -> None:
    fig = plt.figure(figsize=(14.4, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.35], wspace=0.28)

    up_panel = ["B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2", "PSMB8", "PSMB9", "CALR", "ICAM1", "NLRC5", "GPNMB"]
    dn_panel = ["CD274", "SERPINE1", "SMAD3", "VIM", "FN1", "CA12", "MDM2", "TGFB1", "VEGFA"]

    # --- Panel a: Stage-1 Active Residual Pareto Frontier (All 245 FDA Drugs) ---
    ax = fig.add_subplot(gs[0, 0])
    pts = []
    for r in drug_recs:
        dn = r["label"]
        imm_up = sum(1.0 / np.sqrt(r["up"].index(g) + 1) for g in up_panel if g in r["up"])
        imm_dn = sum(1.0 / np.sqrt(r["down"].index(g) + 1) for g in up_panel if g in r["down"])
        esc_dn = sum(1.0 / np.sqrt(r["down"].index(g) + 1) for g in dn_panel if g in r["down"])
        esc_up = sum(1.0 / np.sqrt(r["up"].index(g) + 1) for g in dn_panel if g in r["up"])
        has_bad = (imm_dn > 0) or (esc_up > 0)
        pts.append((dn, imm_up - imm_dn, esc_dn - esc_up, has_bad, imm_up, esc_dn))

    bg_x = [p[1] for p in pts if p[1] + p[2] < 0.42]
    bg_y = [p[2] for p in pts if p[1] + p[2] < 0.42]
    ax.scatter(bg_x, bg_y, color="#CCCCCC", s=22, alpha=0.65, zorder=2, label="Other FDA drugs (n=245)")

    champions = {
        "Tucatinib": (0.22, 1.24),
        "Pitavastatin (Calcium)": (0.48, 0.50),
        "Ropivacaine (hydrochloride monohydrate)": (0.38, 0.86),
        "Levobupivacaine (hydrochloride)": (0.28, 0.36),
        "Belinostat": (0.30, 1.07),
        "Homoharringtonine": (0.12, 1.48),
    }
    tradeoffs = {
        "vincristine": (-0.50, 2.02),
        "Panobinostat": (-0.51, 1.22),
        "Glasdegib": (0.20, -0.92),
        "Lopinavir": (0.52, -0.32),
        "Trametinib": (0.26, 0.10),
        "Temsirolimus": (-0.51, -0.36),
    }

    pt_map = {p[0]: p for p in pts}
    for i, (dn, xy) in enumerate(champions.items()):
        p = pt_map[dn]
        ax.scatter([p[1]], [p[2]], color=C_GREEN, s=82, edgecolor=C_DARK, lw=0.9, zorder=5,
                   label="Zero-trade-off Pareto champions" if i == 0 else "")
        short = dn.split(" (")[0]
        ax.annotate(short, xy=(p[1], p[2]), xytext=xy, fontsize=8.0, fontweight="bold", color=C_GREEN,
                    arrowprops=dict(arrowstyle="-", color=C_GREEN, lw=0.8))

    for i, (dn, xy) in enumerate(tradeoffs.items()):
        p = pt_map[dn]
        ax.scatter([p[1]], [p[2]], color=C_AMBER, marker="D", s=64, edgecolor=C_DARK, lw=0.8, zorder=4,
                   label="High-signal hits with explicit trade-off" if i == 0 else "")
        short = dn.split(" (")[0].capitalize() if dn == "vincristine" else dn.split(" (")[0]
        extra = "\n(GPNMB↑/TAP1↓)" if dn == "Temsirolimus" else (" (HLA↑/VEGFA↑)" if dn == "Glasdegib" else "")
        ax.annotate(short + extra, xy=(p[1], p[2]), xytext=xy, fontsize=7.5, fontweight="bold", color="#9A5B00",
                    arrowprops=dict(arrowstyle="-", color=C_AMBER, lw=0.8))

    ax.axhline(0, color="#999999", ls="--", lw=0.9)
    ax.axvline(0, color="#999999", ls="--", lw=0.9)
    ax.set_xlabel("Net Stage-1 Antigen Presentation / ICD Score (+ = UP)")
    ax.set_ylabel("Net Stage-1 Immune-Evasion / EMT Collapse (+ = DOWN)")
    ax.set_title("Stage-1 Active Pareto Screen (245 FDA Drugs, STK11-Null A549)")
    ax.set_xlim(-0.56, 0.94)
    ax.set_ylim(-1.08, 2.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.6)
    panel_label(ax, "a", x=-0.14)

    # --- Panel b: Gene x Drug Signed Stage-1 Rank Heatmap ---
    ax = fig.add_subplot(gs[0, 1])
    sel_drugs = [
        "Tucatinib", "Pitavastatin (Calcium)", "Ropivacaine (hydrochloride monohydrate)",
        "Levobupivacaine (hydrochloride)", "Belinostat", "Homoharringtonine",
        "Trametinib", "Lopinavir", "Glasdegib", "Panobinostat", "vincristine", "Temsirolimus",
    ]
    sel_genes = [
        "B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2", "PSMB9", "CALR", "ICAM1", "GPNMB",
        "SERPINE1", "SMAD3", "MDM2", "CA12", "VIM", "TGFB1", "VEGFA", "CD274",
    ]
    dmap = {r["label"]: r for r in drug_recs}
    H = np.zeros((len(sel_drugs), len(sel_genes)), dtype=np.float32)
    ann = [["" for _ in sel_genes] for _ in sel_drugs]
    for i, dn in enumerate(sel_drugs):
        r = dmap[dn]
        for j, g in enumerate(sel_genes):
            if g in r["up"]:
                rk = r["up"].index(g) + 1
                H[i, j] = 1.0 / np.sqrt(rk)
                ann[i][j] = f"+{rk}"
            elif g in r["down"]:
                rk = r["down"].index(g) + 1
                H[i, j] = -1.0 / np.sqrt(rk)
                ann[i][j] = f"-{rk}"

    im = ax.imshow(H, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.axvline(9.5, color=C_DARK, lw=1.8)
    ax.axhline(5.5, color=C_GREEN, lw=1.4, ls="--")

    for i in range(len(sel_drugs)):
        for j in range(len(sel_genes)):
            if ann[i][j]:
                txt_col = "white" if abs(H[i, j]) > 0.34 else C_DARK
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.8, fontweight="bold", color=txt_col)

    ax.set_xticks(np.arange(len(sel_genes)))
    ax.set_xticklabels(sel_genes, rotation=45, ha="right", fontsize=8)
    short_rows = [d.split(" (")[0].capitalize() if d == "vincristine" else d.split(" (")[0] for d in sel_drugs]
    ax.set_yticks(np.arange(len(sel_drugs)))
    ax.set_yticklabels(short_rows, fontsize=8.5)
    for idx in range(6):
        ax.get_yticklabels()[idx].set_color(C_GREEN)
        ax.get_yticklabels()[idx].set_fontweight("bold")

    ax.text(4.5, -0.78, "Antigen Presentation / ICD (desire +)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    ax.text(13.5, -0.78, "Evasion / EMT / Checkpoint (desire −)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax.set_title("Stage-1 Emitted Gene Ranks (+UP / −DOWN; blank = baseline)", pad=28)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Signed 1/√rank", fontsize=8.2)
    panel_label(ax, "b", x=-0.16)

    save_fig(fig, "fig3_immuno_discovery")


def main():
    with open(STATS_JSON, encoding="utf-8") as f:
        stats = json.load(f)
    with open(RES / "positive_control_calibration.csv", encoding="utf-8") as f:
        cal_rows = list(csv.DictReader(f))
    crispr_recs = load_jsonl(RES / "a549_crispr_predictions.jsonl")
    drug_recs = load_jsonl(RES / "a549_drug_predictions.jsonl")

    make_fig1(stats, cal_rows, crispr_recs, drug_recs)
    make_fig2(stats, crispr_recs, drug_recs)
    make_fig3(drug_recs)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
