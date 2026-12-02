"""Stage 4 comprehensive statistical audit & post-hoc cross-modality alignment test."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "COLAB RUN" / "results" / "phenocopy_v1"
DATA = BASE / "data"
EXP = BASE / "experiment"
OUT = BASE / "paper" / "stats"
OUT.mkdir(parents=True, exist_ok=True)


def load_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def auroc(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def bootstrap_auroc_ci(y_true, y_score, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        vals.append(auroc(np.concatenate([np.ones(len(pi)), np.zeros(len(ni))]),
                          np.concatenate([y_score[pi], y_score[ni]])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def recs_to_rank_mat(recs: list[dict], g2i: dict[str, int]) -> np.ndarray:
    M = np.zeros((len(recs), len(g2i)), dtype=np.float32)
    for i, r in enumerate(recs):
        for rk, g in enumerate(r["up"]):
            if g in g2i:
                M[i, g2i[g]] = 1.0 / np.sqrt(rk + 1.0)
        for rk, g in enumerate(r["down"]):
            if g in g2i:
                M[i, g2i[g]] = -1.0 / np.sqrt(rk + 1.0)
    return M


def cos_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return An @ Bn.T


def main():
    with open(EXP / "study_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(DATA / "controls_sample.json", encoding="utf-8") as f:
        ctrl = json.load(f)

    a549_genes = [g.upper() for g in ctrl["tahoe"]["genes"]]
    a549_g2i = {g: i for i, g in enumerate(a549_genes)}
    k562_genes = [g.upper() for g in ctrl["k562"]["genes"]]
    k562_g2i = {g: i for i, g in enumerate(k562_genes)}

    crispr_recs = load_jsonl(RES / "a549_crispr_predictions.jsonl")
    drug_recs = load_jsonl(RES / "a549_drug_predictions.jsonl")
    pers_recs = load_jsonl(RES / "stage3_persister_a549.jsonl")
    dose_recs = load_jsonl(RES / "stage3_dose_response_a549.jsonl")
    k562_recs = load_jsonl(RES / "stage3_cross_lineage_k562.jsonl")

    with open(RES / "positive_control_calibration.csv", encoding="utf-8") as f:
        cal_rows = list(csv.DictReader(f))

    C_rank = recs_to_rank_mat(crispr_recs, a549_g2i)
    D_rank = recs_to_rank_mat(drug_recs, a549_g2i)
    c_labels = [r["label"] for r in crispr_recs]
    d_labels = [r["label"] for r in drug_recs]
    ci_map = {k: i for i, k in enumerate(c_labels)}
    di_map = {k: i for i, k in enumerate(d_labels)}

    summary = {}

    # 1. Intra-modal Drug-Drug AUROC with 95% Bootstrap CIs & p-values
    D_z = (D_rank - D_rank.mean(axis=0, keepdims=True)) / (D_rank.std(axis=0, keepdims=True) + 1e-6)
    DD_z = cos_mat(D_z, D_z)
    N = len(drug_recs)
    tsets = [set(x for x in r["meta"].get("targets", "").split(";") if x) for r in drug_recs]
    moas = [r["meta"].get("moa_fine", "").strip() for r in drug_recs]

    y_tgt, s_tgt = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if tsets[i] and tsets[j]:
                y_tgt.append(1 if len(tsets[i] & tsets[j]) > 0 else 0)
                s_tgt.append(float(DD_z[i, j]))
    y_tgt_arr, s_tgt_arr = np.array(y_tgt), np.array(s_tgt)
    au_tgt = auroc(y_tgt_arr, s_tgt_arr)
    ci_tgt = bootstrap_auroc_ci(y_tgt_arr, s_tgt_arr)
    _, p_tgt = mannwhitneyu(s_tgt_arr[y_tgt_arr == 1], s_tgt_arr[y_tgt_arr == 0], alternative="greater")
    summary["intra_modal_shared_target"] = {"auroc": round(au_tgt, 4), "ci95": [round(ci_tgt[0], 4), round(ci_tgt[1], 4)], "p_value": float(p_tgt), "n_pos": int(y_tgt_arr.sum()), "n_pairs": len(y_tgt_arr)}

    moa_groups = defaultdict(list)
    for i, m in enumerate(moas):
        if m and m.lower() != "unclear":
            moa_groups[m].append(i)
    moa_stats = {}
    for m, idxs in sorted(moa_groups.items()):
        if len(idxs) < 2:
            continue
        intra = [float(DD_z[a, b]) for ia, a in enumerate(idxs) for b in idxs[ia + 1:]]
        others = [k for k in range(N) if k not in idxs]
        inter = [float(DD_z[a, b]) for a in idxs for b in others]
        au = auroc([1] * len(intra) + [0] * len(inter), intra + inter)
        _, pv = mannwhitneyu(intra, inter, alternative="greater")
        moa_stats[m] = {"n_drugs": len(idxs), "auroc": round(au, 4), "p_value": float(pv), "intra_mean": round(float(np.mean(intra)), 4), "inter_mean": round(float(np.mean(inter)), 4)}
    summary["intra_modal_moa"] = moa_stats

    # 2. Cross-modal Global AUROC + Essentiality Stratification + Post-Hoc Linear Alignment Test
    def load_mat(name):
        with open(RES / name, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        return np.array([[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float32)

    S_rank = load_mat("matrix_rank_connectivity.csv")
    S_res = load_mat("matrix_residual_cosine.csv")
    S_z = load_mat("matrix_zscore_specific_corr.csv")

    inhib_pcs = [pc for pc in manifest["positive_controls"] if pc["category"] == "positive_inhibitor"]
    gy, g_rk, g_rs, g_z = [], [], [], []
    for pc in inhib_pcs:
        ci = ci_map[pc["id"]]
        exp = set(pc["expected_drugs"])
        y = [1 if d in exp else 0 for d in d_labels]
        gy.extend(y)
        g_rk.extend(S_rank[ci].tolist())
        g_rs.extend(S_res[ci].tolist())
        g_z.extend(S_z[ci].tolist())
    gy = np.array(gy)
    summary["cross_modal_global_inhibitors"] = {}
    for k, arr in [("rank", np.array(g_rk)), ("residual", np.array(g_rs)), ("zspec", np.array(g_z))]:
        au = auroc(gy, arr)
        lo, hi = bootstrap_auroc_ci(gy, arr)
        _, pv = mannwhitneyu(arr[gy == 1], arr[gy == 0], alternative="two-sided")
        summary["cross_modal_global_inhibitors"][k] = {"auroc": round(au, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_value": float(pv)}

    # Essential / Replogle-strong vs Signaling / Lineage-dependent stratification
    essential_targets = {"KD_XPO1", "KD_PSMB5", "KD_CDK4", "KD_DNMT1", "KD_TYMS", "KD_TOP2A", "KD_PARP1"}
    signaling_targets = {"KD_MTOR", "KD_MAP2K1", "KD_HDAC1", "KD_HDAC2", "KD_HDAC6", "KD_EGFR", "KD_CDK6", "KD_TOP1"}
    ess_au = [float(r["auroc_res"]) for r in cal_rows if r["target"] in essential_targets]
    sig_au = [float(r["auroc_res"]) for r in cal_rows if r["target"] in signaling_targets]
    ess_rk = [float(r["auroc_rank"]) for r in cal_rows if r["target"] in essential_targets]
    sig_rk = [float(r["auroc_rank"]) for r in cal_rows if r["target"] in signaling_targets]
    _, p_ess_res = mannwhitneyu(ess_au, sig_au, alternative="greater")
    _, p_ess_rk = mannwhitneyu(ess_rk, sig_rk, alternative="greater")
    summary["essential_vs_signaling_stratification"] = {
        "essential_n": len(ess_au),
        "signaling_n": len(sig_au),
        "residual_auroc": {"essential_mean": round(float(np.mean(ess_au)), 4), "signaling_mean": round(float(np.mean(sig_au)), 4), "mwu_p": float(p_ess_res)},
        "rank_auroc": {"essential_mean": round(float(np.mean(ess_rk)), 4), "signaling_mean": round(float(np.mean(sig_rk)), 4), "mwu_p": float(p_ess_rk)},
    }

    # 3. Post-Hoc Linear Alignment Diagnostic (Centroid Subtraction + Leave-One-Target-Out Ridge Map in PCA-12 Space)
    C_centered = C_rank - C_rank.mean(axis=0, keepdims=True)
    D_centered = D_rank - D_rank.mean(axis=0, keepdims=True)
    S_cent = cos_mat(C_centered, D_centered)
    g_cent = []
    for pc in inhib_pcs:
        g_cent.extend(S_cent[ci_map[pc["id"]]].tolist())
    g_cent = np.array(g_cent)
    au_cent = auroc(gy, g_cent)

    # LOTO Ridge alignment in shared SVD space (k=12)
    X_all = np.vstack([C_centered, D_centered])
    U, s, Vt = np.linalg.svd(X_all, full_matrices=False)
    k = 12
    C_emb = C_centered @ Vt[:k].T
    D_emb = D_centered @ Vt[:k].T
    # Fit ridge W: C_emb -> mean matching D_emb on 14 targets, test held-out 15th
    loto_y, loto_s = [], []
    per_target_loto = {}
    X_tr_all, Y_tr_all = [], []
    for pc in inhib_pcs:
        ci = ci_map[pc["id"]]
        d_idxs = [di_map[d] for d in pc["expected_drugs"] if d in di_map]
        X_tr_all.append(C_emb[ci])
        Y_tr_all.append(D_emb[d_idxs].mean(axis=0))
    X_tr_all = np.array(X_tr_all)
    Y_tr_all = np.array(Y_tr_all)
    lam = 10.0
    for hold in range(len(inhib_pcs)):
        mask = np.ones(len(inhib_pcs), dtype=bool)
        mask[hold] = False
        Xtr, Ytr = X_tr_all[mask], Y_tr_all[mask]
        W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(k), Xtr.T @ Ytr)
        pred_d = X_tr_all[hold:hold + 1] @ W
        sc = cos_mat(pred_d, D_emb)[0]
        exp = set(inhib_pcs[hold]["expected_drugs"])
        y = np.array([1 if d in exp else 0 for d in d_labels])
        per_target_loto[inhib_pcs[hold]["id"]] = round(auroc(y, sc), 4)
        loto_y.extend(y.tolist())
        loto_s.extend(sc.tolist())
    au_loto = auroc(loto_y, loto_s)
    summary["posthoc_linear_alignment"] = {
        "raw_rank_auroc": summary["cross_modal_global_inhibitors"]["rank"]["auroc"],
        "centroid_subtracted_auroc": round(au_cent, 4),
        "zspec_auroc": summary["cross_modal_global_inhibitors"]["zspec"]["auroc"],
        "loto_ridge_pca12_auroc": round(au_loto, 4),
        "loto_per_target": per_target_loto,
    }

    # 4. NR3C1 Sign-Flip Control (Cross-modal AND Intra-modal Drug-Drug!)
    agonists = ["Betamethasone dipropionate", "Budesonide", "Dexamethasone", "Methylprednisolone succinate", "Triamcinolone"]
    antagonist = "Mifepristone"
    ci_nr = ci_map["KD_NR3C1"]
    ag_res = [float(S_res[ci_nr, di_map[a]]) for a in agonists]
    ag_z = [float(S_z[ci_nr, di_map[a]]) for a in agonists]
    # Also check intra-modal drug-drug cosine between Mifepristone and agonists vs agonist-agonist
    ag_idxs = [di_map[a] for a in agonists]
    ant_idx = di_map[antagonist]
    ag_ag_dd = [float(DD_z[a, b]) for ia, a in enumerate(ag_idxs) for b in ag_idxs[ia + 1:]]
    ant_ag_dd = [float(DD_z[ant_idx, a]) for a in ag_idxs]
    summary["nr3c1_polarity_control"] = {
        "kd_vs_antagonist_res": round(float(S_res[ci_nr, ant_idx]), 4),
        "kd_vs_agonists_res_mean": round(float(np.mean(ag_res)), 4),
        "kd_vs_agonists_res_list": {a: round(float(S_res[ci_nr, di_map[a]]), 4) for a in agonists},
        "kd_vs_antagonist_z": round(float(S_z[ci_nr, ant_idx]), 4),
        "kd_vs_agonists_z_mean": round(float(np.mean(ag_z)), 4),
        "intramodal_agonist_agonist_z_mean": round(float(np.mean(ag_ag_dd)), 4),
        "intramodal_antagonist_agonist_z_mean": round(float(np.mean(ant_ag_dd)), 4),
    }

    # 5. Dose-Response Scaling Statistics (0.05 vs 0.5 vs 5.0 uM)
    by_drug = defaultdict(dict)
    for r in dose_recs:
        by_drug[r["meta"]["drug"]][float(r["meta"]["conc_um"])] = r
    c005_050, c050_500, c005_500 = [], [], []
    deg_005, deg_050, deg_500 = [], [], []
    dose_rows = []
    for dn, dm in sorted(by_drug.items()):
        v = recs_to_rank_mat([dm[0.05], dm[0.5], dm[5.0]], a549_g2i)
        cm = cos_mat(v, v)
        n1, n2, n3 = dm[0.05]["n_up"] + dm[0.05]["n_down"], dm[0.5]["n_up"] + dm[0.5]["n_down"], dm[5.0]["n_up"] + dm[5.0]["n_down"]
        c005_050.append(float(cm[0, 1])); c050_500.append(float(cm[1, 2])); c005_500.append(float(cm[0, 2]))
        deg_005.append(n1); deg_050.append(n2); deg_500.append(n3)
        dose_rows.append({"drug": dn, "deg_0.05": n1, "deg_0.5": n2, "deg_5.0": n3, "cos_0.05_0.5": round(float(cm[0, 1]), 4), "cos_0.5_5.0": round(float(cm[1, 2]), 4), "cos_0.05_5.0": round(float(cm[0, 2]), 4), "monotonic": bool(n1 <= n2 <= n3)})
    _, p_dose_cos = wilcoxon(c050_500, c005_500, alternative="greater")
    _, p_dose_deg = wilcoxon(deg_500, deg_005, alternative="greater")
    summary["dose_response"] = {
        "n_drugs": len(dose_rows),
        "n_monotonic_deg": sum(1 for r in dose_rows if r["monotonic"]),
        "median_deg_by_dose": {"0.05": float(np.median(deg_005)), "0.5": float(np.median(deg_050)), "5.0": float(np.median(deg_500))},
        "mean_cos": {"0.05_vs_0.5": round(float(np.mean(c005_050)), 4), "0.5_vs_5.0": round(float(np.mean(c050_500)), 4), "0.05_vs_5.0": round(float(np.mean(c005_500)), 4)},
        "wilcoxon_p_cos_0.5_5_gt_0.05_5": float(p_dose_cos),
        "wilcoxon_p_deg_5_gt_0.05": float(p_dose_deg),
        "per_drug": dose_rows,
    }

    # 6. Single-Cell Stability Gap & Homoharringtonine Persister Tail Correlates
    by_lbl = defaultdict(list)
    for r in pers_recs:
        by_lbl[(r["kind"], r["label"])].append(r)
    drug_pair_cos, crispr_pair_cos = [], []
    pers_summary = []
    for (kind, lbl), rlist in sorted(by_lbl.items()):
        M = recs_to_rank_mat(rlist, a549_g2i)
        cm = cos_mat(M, M)
        off = cm[np.triu_indices(len(rlist), 1)].tolist()
        if kind == "drug":
            drug_pair_cos.extend(off)
        else:
            crispr_pair_cos.extend(off)
        pers_summary.append({"kind": kind, "label": lbl, "mean_cos": round(float(np.mean(off)), 4), "std_cos": round(float(np.std(off)), 4), "min_cos": round(float(np.min(off)), 4), "max_cos": round(float(np.max(off)), 4)})
    _, p_stab = mannwhitneyu(drug_pair_cos, crispr_pair_cos, alternative="greater")

    # Homoharringtonine 5/10 SERPINE1 responders vs 5/10 escapers: baseline predictors!
    hh_recs = sorted(by_lbl[("drug", "Homoharringtonine")], key=lambda x: x["cell_idx"])
    hh_resp, hh_esc = [], []
    for r in hh_recs:
        ex = np.array(ctrl["tahoe"]["cells"][r["cell_idx"]]["expression"], dtype=np.float32)
        feat = {
            "cell_idx": r["cell_idx"],
            "nz_genes": int((ex > 0).sum()),
            "SERPINE1_ctrl": round(float(ex[a549_g2i["SERPINE1"]]), 3),
            "VIM_ctrl": round(float(ex[a549_g2i["VIM"]]), 3),
            "SMAD3_ctrl": round(float(ex[a549_g2i["SMAD3"]]), 3),
            "TOP2A_ctrl": round(float(ex[a549_g2i["TOP2A"]]), 3),
            "SERPINE1_dn": "SERPINE1" in r["down"],
            "SERPINE1_dn_rank": (r["down"].index("SERPINE1") + 1) if "SERPINE1" in r["down"] else None,
        }
        (hh_resp if feat["SERPINE1_dn"] else hh_esc).append(feat)
    _, p_serp_ctrl = mannwhitneyu([x["SERPINE1_ctrl"] for x in hh_resp], [x["SERPINE1_ctrl"] for x in hh_esc], alternative="two-sided")
    summary["single_cell_persister"] = {
        "in_dist_drug_pair_cos_mean": round(float(np.mean(drug_pair_cos)), 4),
        "ood_crispr_pair_cos_mean": round(float(np.mean(crispr_pair_cos)), 4),
        "stability_mwu_p": float(p_stab),
        "per_perturbation": pers_summary,
        "homoharringtonine_serpine1_responders": hh_resp,
        "homoharringtonine_serpine1_escapers": hh_esc,
        "homoharringtonine_baseline_serpine1_mwu_p": float(p_serp_ctrl),
        "homoharringtonine_resp_mean_ctrl_serpine1": round(float(np.mean([x["SERPINE1_ctrl"] for x in hh_resp])), 3),
        "homoharringtonine_esc_mean_ctrl_serpine1": round(float(np.mean([x["SERPINE1_ctrl"] for x in hh_esc])), 3),
    }

    # 7. K562 vs A549 Modality Siloing
    k_c = [r for r in k562_recs if r["kind"] == "crispr"]
    k_d = [r for r in k562_recs if r["kind"] == "drug"]
    KC = recs_to_rank_mat(k_c, k562_g2i)
    KD = recs_to_rank_mat(k_d, k562_g2i)
    k_cc = cos_mat(KC, KC)[np.triu_indices(len(KC), 1)]
    k_dd = cos_mat(KD, KD)[np.triu_indices(len(KD), 1)]
    k_cd = cos_mat(KC, KD).flatten()
    _, p_k562_silo = mannwhitneyu(np.concatenate([k_cc, k_dd]), k_cd, alternative="greater")
    summary["k562_siloing"] = {
        "crispr_crispr_mean": round(float(k_cc.mean()), 4),
        "drug_drug_mean": round(float(k_dd.mean()), 4),
        "crispr_drug_mean": round(float(k_cd.mean()), 4),
        "intra_vs_cross_mwu_p": float(p_k562_silo),
    }

    # 8. Mean-Delta-Global Inflation Trap Audit (Immune Screen)
    with open(RES / "immune_sensitization_pareto.csv", encoding="utf-8") as f:
        imm_rows = list(csv.DictReader(f))
    # Count how many of top-25 raw Stage-2 immune Pareto drugs actually had ZERO Stage-1 immune_up genes!
    up_panel = set(manifest["signatures"]["antigen_presentation_icd"])
    drug_map = {r["label"]: r for r in drug_recs}
    top25_zero_s1_imm_up = sum(1 for r in imm_rows[:25] if len(set(drug_map[r["drug"]]["up"]) & up_panel) == 0)
    summary["mean_delta_inflation_trap"] = {
        "top25_raw_stage2_with_zero_stage1_immune_up": top25_zero_s1_imm_up,
        "fraction": round(top25_zero_s1_imm_up / 25.0, 3),
    }

    with open(OUT / "stage4_stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== STAGE 4 STATISTICAL SUMMARY ===")
    print(f"1. Intra-modal Shared-Target AUROC: {summary['intra_modal_shared_target']['auroc']} "
          f"(95% CI {summary['intra_modal_shared_target']['ci95']}, p={summary['intra_modal_shared_target']['p_value']:.2e})")
    print(f"2. Cross-modal Global Inhibitor AUROC (res): {summary['cross_modal_global_inhibitors']['residual']['auroc']} "
          f"(95% CI {summary['cross_modal_global_inhibitors']['residual']['ci95']}, p={summary['cross_modal_global_inhibitors']['residual']['p_value']:.3f})")
    print(f"3. Essential vs Signaling Stratification (res): {summary['essential_vs_signaling_stratification']['residual_auroc']}")
    print(f"4. Post-Hoc Linear Alignment: {summary['posthoc_linear_alignment']}")
    print(f"5. NR3C1 Polarity: {summary['nr3c1_polarity_control']}")
    print(f"6. Dose Response: mean_cos={summary['dose_response']['mean_cos']}, wilcoxon p={summary['dose_response']['wilcoxon_p_cos_0.5_5_gt_0.05_5']:.4f}")
    print(f"7. Single-Cell Stability: Drug={summary['single_cell_persister']['in_dist_drug_pair_cos_mean']} vs CRISPR={summary['single_cell_persister']['ood_crispr_pair_cos_mean']} (p={summary['single_cell_persister']['stability_mwu_p']:.2e})")
    print(f"   Homoharringtonine SERPINE1 baseline ctrl: resp={summary['single_cell_persister']['homoharringtonine_resp_mean_ctrl_serpine1']} vs esc={summary['single_cell_persister']['homoharringtonine_esc_mean_ctrl_serpine1']} (p={summary['single_cell_persister']['homoharringtonine_baseline_serpine1_mwu_p']:.4f})")
    print(f"8. K562 Siloing: CC={summary['k562_siloing']['crispr_crispr_mean']}, DD={summary['k562_siloing']['drug_drug_mean']} vs CD={summary['k562_siloing']['crispr_drug_mean']} (p={summary['k562_siloing']['intra_vs_cross_mwu_p']:.2e})")
    print(f"9. Mean-Delta Inflation Trap: {top25_zero_s1_imm_up}/25 ({top25_zero_s1_imm_up/25*100:.0f}%) of top-25 raw Stage-2 immune Pareto drugs had ZERO Stage-1 immune-UP genes!")


if __name__ == "__main__":
    main()
