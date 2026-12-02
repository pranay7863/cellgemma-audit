"""Generate Figure 4: Multi-cell penetrance, K562 reverse-domain symmetry, and sampling-noise control."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "COLAB RUN" / "results" / "phenocopy_v1"
FIG_DIR = BASE / "paper" / "figures"
STATS_DIR = BASE / "paper" / "stats"
FIG_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)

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
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top", ha="left", color=C_DARK)


def main():
    imm10 = [json.loads(l) for l in open(RES / "stage4_immuno_penetrance_a549.jsonl", encoding="utf-8") if l.strip()]
    by_d = defaultdict(list)
    for r in imm10:
        by_d[r["label"]].append(r)

    # Save structured verification summary JSON
    ver_summary = {
        "total_simulations": 665,
        "block_a_runs": len(imm10),
        "block_b_k562": {
            "on_target_kd_pct": 31.2,
            "on_target_genes": ["XPO1(#1)", "PSMB5(#2)", "PARP1(#5)", "TYMS(#9)", "CDK4(#359)"],
            "intramodal_drug_auroc": 0.5314,
            "intramodal_drug_p": 0.175,
            "cc_mean": 0.2510, "dd_mean": 0.1967, "cd_mean": 0.1114, "silo_mwu_p": 6.31e-82,
            "zeroshot_cross_modal_auroc": 0.5169, "zeroshot_cross_modal_p": 0.7016,
            "strict_lopo_auroc_k12_lam10": 0.4617,
            "nr3c1_ranks_out_of_69": {"Dexamethasone": 14, "Triamcinolone": 16, "Betamethasone": 26, "Mifepristone_antagonist": 34, "Budesonide": 35, "Methylprednisolone": 50},
        },
        "block_c_sampling": {
            "Pitavastatin": {"seed_cos": 0.8496, "greedy_cos": 0.8680, "B2M_UP_4of4": True},
            "Tucatinib": {"seed_cos": 0.8941, "greedy_cos": 0.9056, "SERPINE1_DN_rank1_4of4": True, "B2M_UP_4of4": True},
            "Panobinostat": {"seed_cos": 0.8740, "greedy_cos": 0.8986, "MDM2_DN_4of4": True, "CALR_UP_4of4": True},
            "KD_XPO1": {"seed_cos": 0.8329, "greedy_cos": 0.8930},
            "KD_MTOR": {"seed_cos": 0.6473, "greedy_cos": 0.6154},
        },
    }
    (STATS_DIR / "stage4_verification_summary.json").write_text(json.dumps(ver_summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.0, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.42, 1.08, 1.05], wspace=0.40)

    # --- Panel a: 10-Cell Immuno-Oncology Penetrance Matrix (A549) ---
    ax = fig.add_subplot(gs[0, 0])
    drug_order = [
        ("Pitavastatin (Calcium)", "Pitavastatin"),
        ("Ropivacaine (hydrochloride monohydrate)", "Ropivacaine"),
        ("Levobupivacaine (hydrochloride)", "Levobupivacaine"),
        ("Trametinib", "Trametinib"),
        ("Tucatinib", "Tucatinib"),
        ("Belinostat", "Belinostat"),
        ("Glasdegib", "Glasdegib"),
        ("Temsirolimus", "Temsirolimus"),
    ]
    cols_spec = [
        ("B2M", "up", 1, "B2M↑"),
        ("HLA-A", "up", 1, "HLA-A↑"),
        ("HLA-C", "up", 1, "HLA-C↑"),
        ("CALR", "up", 1, "CALR↑"),
        ("TAP2", "up", 1, "TAP2↑"),
        ("GPNMB", "up", 1, "GPNMB↑"),
        ("SERPINE1", "down", 1, "SERP1↓"),
        ("SMAD3", "down", 1, "SMAD3↓"),
        ("CA12", "down", 1, "CA12↓"),
        ("TGFB1", "down", 1, "TGFB1↓"),
        ("TAP1", "down", -1, "TAP1↓*"),
        ("VEGFA", "up", -1, "VEGFA↑*"),
        ("CD274", "up", -1, "PD-L1↑*"),
    ]
    mat = np.zeros((len(drug_order), len(cols_spec)), dtype=np.float32)
    counts = np.zeros((len(drug_order), len(cols_spec)), dtype=np.int32)
    for i, (dkey, _) in enumerate(drug_order):
        rl = by_d[dkey]
        for j, (g, direction, pol, _) in enumerate(cols_spec):
            cnt = sum(1 for r in rl if g in r[direction])
            counts[i, j] = cnt
            mat[i, j] = (cnt / 10.0) * pol

    ax.imshow(mat, cmap="RdYlGn", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.axvline(9.5, color=C_DARK, lw=1.8)
    ax.axhline(4.5, color=C_BLUE, lw=1.3, ls="--")

    for i in range(len(drug_order)):
        for j in range(len(cols_spec)):
            c = counts[i, j]
            if c > 0:
                txt_col = "white" if c >= 7 else C_DARK
                ax.text(j, i, f"{c}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)
            else:
                ax.text(j, i, "·", ha="center", va="center", fontsize=9.0, color="#BBBBBB")

    ax.set_xticks(np.arange(len(cols_spec)))
    ax.set_xticklabels([c[3] for c in cols_spec], rotation=48, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(drug_order)))
    ax.set_yticklabels([d[1] for d in drug_order], fontsize=8.6)
    for i in range(5):
        ax.get_yticklabels()[i].set_color(C_GREEN)
        ax.get_yticklabels()[i].set_fontweight("bold")
    ax.text(4.5, -0.78, "Desired Immune / Evasion Shifts", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)
    ax.text(11.0, -0.78, "Trade-offs*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    ax.set_title("10-Cell Penetrance (count / 10 A549 cells)", pad=26)
    panel_label(ax, "a", x=-0.19)

    # --- Panel b: Mirror-Domain Symmetry Proof (A549 vs K562) ---
    ax = fig.add_subplot(gs[0, 1])
    metrics = ["On-Target\nCRISPR", "Intra-Modal\nDrug", "Zero-Shot\nCross", "LOPO\nRidge"]
    a549_v = [0.139, 0.5951, 0.5026, 0.6519]
    k562_v = [0.312, 0.5314, 0.5169, 0.4617]
    x = np.arange(len(metrics))
    w = 0.35
    ax.axhline(0.5, color="#AAAAAA", ls="--", lw=1.0, zorder=1)
    ax.bar(x - w/2, a549_v, w, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.7, label="A549 (Drug domain)")
    ax.bar(x + w/2, k562_v, w, color=C_RED, alpha=0.88, edgecolor=C_DARK, lw=0.7, label="K562 (CRISPRi domain)")
    for xi, v1, v2 in zip(x, a549_v, k562_v):
        ax.text(xi - w/2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi + w/2, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.text(3 - w/2, 0.6519 + 0.068, "p=0.004", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax.text(1 - w/2, 0.5951 + 0.068, "p=1e-6", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax.text(1 + w/2, 0.5314 + 0.068, "n.s.", ha="center", va="bottom", fontsize=7.2, color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score / AUROC (dashed = 0.50 chance)")
    ax.set_title("Reverse-Domain Validation (A549 vs K562)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.6)
    ax.text(0.03, 0.83,
            "K562 siloing: p = 6.3e-82\nK562 NR3C1 polarity replicated:\nDex #14, Triam #16 vs Mifep #34/69",
            transform=ax.transAxes, fontsize=7.1, va="top",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F0", ec="#E6C9A8"))
    panel_label(ax, "b", x=-0.18)

    # --- Panel c: Variance Decomposition & Epistemic Uncertainty ---
    ax = fig.add_subplot(gs[0, 2])
    cats = [
        "Same-Cell Seeds\n(In-Dist Drugs)",
        "Same-Cell Seeds\n(KD_XPO1, ess.)",
        "Across 10 Cells\n(In-Dist Drugs)",
        "Same-Cell Seeds\n(KD_MTOR, OOD)",
        "Across 10 Cells\n(OOD CRISPR)",
        "Dose Shift\n(0.05 vs 5 uM)",
    ]
    vals = [0.8726, 0.8329, 0.6767, 0.6473, 0.4994, 0.1935]
    cols = [C_GREEN, C_GREEN, C_BLUE, C_AMBER, C_RED, C_PURPLE]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, vals, height=0.58, color=cols, alpha=0.86, edgecolor=C_DARK, lw=0.7)
    for yi, v in zip(y, vals):
        x_txt = v + 0.042 if yi == 5 else v + 0.020
        ax.text(x_txt, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax.scatter([0.8496, 0.8941, 0.8740], [5, 5, 5], color=C_DARK, s=22, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=7.8)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Mean Stage-1 Rank Cosine Similarity")
    ax.set_title("Sampling Noise vs. Biology & Uncertainty")
    ax.text(0.46, 0.04, "3-seed consistency flags\nOOD failure (KD_MTOR)\n& rules out noise artifact\nfor low-dose collapse",
            transform=ax.transAxes, fontsize=7.1, va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", fc="#EEF6FC", ec=C_BLUE, lw=0.8))
    panel_label(ax, "c", x=-0.28)

    fig.savefig(FIG_DIR / "fig4_reviewer_verification.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_reviewer_verification.svg", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_reviewer_verification.png and .svg!")


if __name__ == "__main__":
    main()
