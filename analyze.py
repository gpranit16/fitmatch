"""Data audit, leakage-free 2D split generation, EDA, and post-training evaluation."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = Path("data")
FIG_DIR = Path("reports/figures")
REPORTS_DIR = Path("reports")
LABEL_ORDER = ["No Fit", "Potential Fit", "Good Fit"]
SUITABILITY_MAP = {
    "No Fit": "Unsuitable",
    "Potential Fit": "Partially Suitable",
    "Good Fit": "Suitable",
}
SEED = 42


def norm_text(text: str) -> str:
    return " ".join(str(text).lower().split())


def md5_hash(text: str) -> str:
    return hashlib.md5(norm_text(text).encode("utf-8")).hexdigest()


def ensure_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr_path = DATA_DIR / "raw_train.parquet"
    te_path = DATA_DIR / "raw_test.parquet"
    if not tr_path.exists() or not te_path.exists():
        ds = load_dataset("cnamuangtoun/resume-job-description-fit")
        ds["train"].to_parquet(str(tr_path))
        ds["test"].to_parquet(str(te_path))
    return pd.read_parquet(tr_path), pd.read_parquet(te_path)


def build_clean_and_splits() -> tuple[pd.DataFrame, dict]:
    tr_raw, te_raw = ensure_raw_data()
    tr_raw["orig_split"] = "train"
    te_raw["orig_split"] = "test"
    df_all = pd.concat([tr_raw, te_raw], ignore_index=True)

    df_all["r_hash"] = df_all["resume_text"].map(md5_hash)
    df_all["j_hash"] = df_all["job_description_text"].map(md5_hash)
    df_all["pair_hash"] = df_all["r_hash"] + "_" + df_all["j_hash"]

    # Official leakage stats before deduplication
    tr_r = set(df_all.loc[df_all["orig_split"] == "train", "r_hash"])
    tr_j = set(df_all.loc[df_all["orig_split"] == "train", "j_hash"])
    tr_p = set(df_all.loc[df_all["orig_split"] == "train", "pair_hash"])
    te_sub = df_all[df_all["orig_split"] == "test"]
    r_leak = te_sub["r_hash"].isin(tr_r)
    j_leak = te_sub["j_hash"].isin(tr_j)
    p_leak = te_sub["pair_hash"].isin(tr_p)

    pair_lbl_nunique = df_all.groupby("pair_hash")["label"].nunique()
    conflicting_pairs = int((pair_lbl_nunique > 1).sum())
    exact_dupe_rows = int(len(df_all) - df_all["pair_hash"].nunique())

    # Remove all pairs with conflicting labels, then deduplicate remaining exact duplicates
    bad_pair_hashes = set(pair_lbl_nunique[pair_lbl_nunique > 1].index)
    df = df_all[~df_all["pair_hash"].isin(bad_pair_hashes)].drop_duplicates(
        subset=["pair_hash"], keep="first"
    ).reset_index(drop=True)

    # Deterministic 70/30 2D disjoint block split on unique resumes and unique JDs
    rng = np.random.default_rng(SEED)
    r_ids = np.array(sorted(df["r_hash"].unique()))
    j_ids = np.array(sorted(df["j_hash"].unique()))
    rng.shuffle(r_ids)
    rng.shuffle(j_ids)

    r_cut = int(0.70 * len(r_ids))
    j_cut = int(0.70 * len(j_ids))
    r_tr, r_te = set(r_ids[:r_cut]), set(r_ids[r_cut:])
    j_tr, j_te = set(j_ids[:j_cut]), set(j_ids[j_cut:])

    def assign_block(row) -> str:
        in_r_tr = row["r_hash"] in r_tr
        in_j_tr = row["j_hash"] in j_tr
        if in_r_tr and in_j_tr:
            return "train"
        if (not in_r_tr) and (not in_j_tr):
            return "test_cold"
        if in_r_tr and (not in_j_tr):
            return "diag_unseen_jd"
        return "diag_unseen_resume"

    df["block_split"] = df.apply(assign_block, axis=1)
    df["label_id"] = df["label"].map({"No Fit": 0, "Potential Fit": 1, "Good Fit": 2})

    # Assign 4-fold 2D group IDs inside train block for leakage-free CV
    r_tr_sorted = sorted(r_tr)
    j_tr_sorted = sorted(j_tr)
    rng_cv = np.random.default_rng(SEED + 1)
    r_perm = rng_cv.permutation(len(r_tr_sorted))
    j_perm = rng_cv.permutation(len(j_tr_sorted))
    r_fold_map = {r_tr_sorted[idx]: int(k % 4) for k, idx in enumerate(r_perm)}
    j_fold_map = {j_tr_sorted[idx]: int(k % 4) for k, idx in enumerate(j_perm)}
    df["r_cv_fold"] = df["r_hash"].map(r_fold_map).fillna(-1).astype(int)
    df["j_cv_fold"] = df["j_hash"].map(j_fold_map).fillna(-1).astype(int)

    df.to_parquet(DATA_DIR / "clean_splits.parquet", index=False)

    audit = {
        "raw_total": int(len(df_all)),
        "raw_train": int((df_all["orig_split"] == "train").sum()),
        "raw_test": int((df_all["orig_split"] == "test").sum()),
        "unique_resumes": int(df_all["r_hash"].nunique()),
        "unique_jds": int(df_all["j_hash"].nunique()),
        "unique_pairs": int(df_all["pair_hash"].nunique()),
        "exact_duplicate_extra_rows": exact_dupe_rows,
        "conflicting_label_pairs": conflicting_pairs,
        "clean_total": int(len(df)),
        "official_test_resume_leak_count": int(r_leak.sum()),
        "official_test_resume_leak_pct": round(float(r_leak.mean() * 100), 2),
        "official_test_jd_leak_count": int(j_leak.sum()),
        "official_test_jd_leak_pct": round(float(j_leak.mean() * 100), 2),
        "official_test_exact_pair_leak_count": int(p_leak.sum()),
        "official_test_true_cold_count": int((~r_leak & ~j_leak).sum()),
        "official_test_true_cold_pct": round(float((~r_leak & ~j_leak).mean() * 100), 2),
        "block_counts": df["block_split"].value_counts().to_dict(),
        "block_label_counts": {
            b: df[df["block_split"] == b]["label"].value_counts().to_dict()
            for b in ["train", "test_cold", "diag_unseen_jd", "diag_unseen_resume"]
        },
    }
    return df, audit


def run_eda() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df, audit = build_clean_and_splits()

    # Basic text metrics
    df["r_words"] = df["resume_text"].str.split().str.len()
    df["j_words"] = df["job_description_text"].str.split().str.len()
    df["r_has_city_state"] = df["resume_text"].str.contains(r"City\s*,\s*State", case=False, regex=True)
    df["r_has_exp_years"] = df["resume_text"].str.contains(r"\b\d{1,2}\+?\s*(?:years?|yrs?)\b", case=False, regex=True)
    df["j_has_exp_years"] = df["job_description_text"].str.contains(r"\b\d{1,2}\+?\s*(?:years?|yrs?)\b", case=False, regex=True)
    df["r_has_degree"] = df["resume_text"].str.contains(
        r"\b(?:bachelor|master|phd|b\.?tech|m\.?tech|mba|b\.?s\.?|m\.?s\.?|degree)\b", case=False, regex=True
    )
    df["j_has_degree"] = df["job_description_text"].str.contains(
        r"\b(?:bachelor|master|phd|b\.?tech|m\.?tech|mba|b\.?s\.?|m\.?s\.?|degree)\b", case=False, regex=True
    )

    # Resume-level & JD-level No Fit bias
    r_stats = df.groupby("r_hash").agg(n=("label", "size"), nofit_rate=("label", lambda s: (s == "No Fit").mean()))
    j_stats = df.groupby("j_hash").agg(n=("label", "size"), nofit_rate=("label", lambda s: (s == "No Fit").mean()))

    # Lexical TF-IDF cosine baseline signal (fit on train block ONLY to avoid leakage!)
    tr_df = df[df["block_split"] == "train"]
    vec = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2))
    vec.fit(pd.concat([tr_df["resume_text"], tr_df["job_description_text"]], ignore_index=True))
    r_mat = vec.transform(df["resume_text"])
    j_mat = vec.transform(df["job_description_text"])
    df["tfidf_cos"] = np.asarray(r_mat.multiply(j_mat).sum(axis=1)).ravel()

    # Statistical tests
    groups_len_r = [df.loc[df["label"] == l, "r_words"].values for l in LABEL_ORDER]
    groups_len_j = [df.loc[df["label"] == l, "j_words"].values for l in LABEL_ORDER]
    groups_cos = [df.loc[df["label"] == l, "tfidf_cos"].values for l in LABEL_ORDER]

    kw_r = stats.kruskal(*groups_len_r)
    kw_j = stats.kruskal(*groups_len_j)
    kw_cos = stats.kruskal(*groups_cos)
    rho_cos, p_rho_cos = stats.spearmanr(df["tfidf_cos"], df["label_id"])
    rho_jlen, p_rho_jlen = stats.spearmanr(df["j_words"], df["label_id"])

    # Rough domain tag from JD first 300 chars
    def tag_domain(txt: str) -> str:
        t = txt[:450].lower()
        if any(k in t for k in ["data scien", "machine learning", "data analyst", "data engineer", "analytics", "bi "]):
            return "Data / AI"
        if any(k in t for k in ["software", "developer", "java", "python", ".net", "devops", "qa", "test", "cloud", "engineer"]):
            return "Software / IT"
        if any(k in t for k in ["accountant", "finance", "audit", "tax", "payroll", "bookkeep"]):
            return "Finance / Accounting"
        if any(k in t for k in ["sales", "marketing", "business development", "account executive"]):
            return "Sales / Marketing"
        if any(k in t for k in ["salesforce", "sap", "erp", "oracle", "analyst", "consultant", "project manager"]):
            return "Enterprise / PM"
        return "Other"

    df["jd_domain"] = df["job_description_text"].map(tag_domain)
    domain_summary = (
        df.groupby("jd_domain")
        .agg(count=("label", "size"), good_fit_pct=("label", lambda s: round((s == "Good Fit").mean() * 100, 1)))
        .sort_values("count", ascending=False)
    )

    # --- CHART 1: Leakage & Resume No-Fit Skew ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    leak_cats = ["Resume Seen\nin Train", "JD Seen\nin Train", "True Cold-Start\n(Both Unseen)"]
    leak_vals = [
        audit["official_test_resume_leak_pct"],
        audit["official_test_jd_leak_pct"],
        audit["official_test_true_cold_pct"],
    ]
    bars = axes[0].bar(leak_cats, leak_vals, color=["#d9534f", "#5bc0de", "#5cb85c"])
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("% of Official Test Set (n=1,759)")
    axes[0].set_title("Official Test Split Leakage Audit")
    for b, v in zip(bars, leak_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.2f}%", ha="center", fontweight="bold")

    axes[1].hist(r_stats["nofit_rate"] * 100, bins=20, color="#4c72b0", edgecolor="white")
    axes[1].axvline(100, color="#d9534f", linestyle="--", linewidth=1.5, label=f"100% No Fit ({(r_stats['nofit_rate']==1.0).sum()} resumes)")
    axes[1].set_xlabel("% of Pairs Labeled 'No Fit' per Unique Resume")
    axes[1].set_ylabel("Number of Unique Resumes (n=643)")
    axes[1].set_title("Per-Resume Label Skew (Memorization Risk)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_leakage_and_label_skew.png", dpi=150)
    plt.close()

    # --- CHART 2: Class Balance & Length Bias / Artifacts ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    cls_counts = df["label"].value_counts().reindex(LABEL_ORDER)
    sns.barplot(x=cls_counts.index, y=cls_counts.values, ax=axes[0], hue=cls_counts.index, palette=["#d9534f", "#f0ad4e", "#5cb85c"], legend=False)
    axes[0].set_title(f"Clean Dataset Class Balance (n={len(df):,})")
    axes[0].set_ylabel("Pair Count")
    for i, v in enumerate(cls_counts.values):
        axes[0].text(i, v + 80, f"{v}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, cls_counts.max() * 1.18)

    sns.boxplot(data=df, x="label", y="j_words", order=LABEL_ORDER, ax=axes[1], showfliers=False, hue="label", palette=["#d9534f", "#f0ad4e", "#5cb85c"], legend=False)
    axes[1].set_title(f"JD Word Length vs Label (KW p={kw_j.pvalue:.1e})")
    axes[1].set_ylabel("JD Word Count")
    axes[1].set_xlabel("")

    art_df = pd.DataFrame({
        "Artifact / Signal": ["'City, State'\nTemplate", "Explicit\nYears Mention", "Degree\nKeyword"],
        "Resumes (%)": [df["r_has_city_state"].mean()*100, df["r_has_exp_years"].mean()*100, df["r_has_degree"].mean()*100],
        "JDs (%)": [0.0, df["j_has_exp_years"].mean()*100, df["j_has_degree"].mean()*100],
    }).melt(id_vars="Artifact / Signal", var_name="Source", value_name="Prevalence (%)")
    sns.barplot(data=art_df, x="Artifact / Signal", y="Prevalence (%)", hue="Source", ax=axes[2])
    axes[2].set_title("Template Artifacts & Missing Explicit Info")
    axes[2].set_ylim(0, 85)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_class_length_and_artifacts.png", dpi=150)
    plt.close()

    # --- CHART 3: Missing Info Prevalence Across Labels ---
    miss_df = pd.DataFrame({
        "Missing Resume Exp Years (%)": df.groupby("label")["r_has_exp_years"].apply(lambda s: (1 - s.mean()) * 100),
        "Missing Resume Degree (%)": df.groupby("label")["r_has_degree"].apply(lambda s: (1 - s.mean()) * 100),
        "Missing JD Exp Years (%)": df.groupby("label")["j_has_exp_years"].apply(lambda s: (1 - s.mean()) * 100),
    }).reindex(LABEL_ORDER)
    ax = miss_df.plot(kind="bar", figsize=(9, 4.3), rot=0)
    ax.set_ylabel("% Missing Explicit Mention")
    ax.set_title("Prevalence of Missing Explicit Experience / Degree Info by Fit Label")
    ax.set_ylim(0, 80)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_missing_info_rates.png", dpi=150)
    plt.close()

    # --- CHART 4: Lexical TF-IDF Cosine Overlap ---
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.violinplot(data=df, x="label", y="tfidf_cos", order=LABEL_ORDER, hue="label", palette=["#d9534f", "#f0ad4e", "#5cb85c"], legend=False, ax=ax, inner="quartile")
    ax.set_title(f"TF-IDF Cosine Similarity by Fit Class (Spearman rho={rho_cos:.3f}, p={p_rho_cos:.1e})")
    ax.set_ylabel("TF-IDF Cosine Similarity")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_tfidf_overlap_signal.png", dpi=150)
    plt.close()

    # --- CHART 5: JD Domain Distribution & 2D Disjoint Split ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(x=domain_summary["count"], y=domain_summary.index, ax=axes[0], color="#4c72b0")
    axes[0].set_title("JD Domain Distribution (Role Skew)")
    axes[0].set_xlabel("Pair Count")
    for i, (cnt, gp) in enumerate(zip(domain_summary["count"], domain_summary["good_fit_pct"])):
        axes[0].text(cnt + 35, i, f"{cnt} ({gp}% Good Fit)", va="center", fontsize=8.5)
    axes[0].set_xlim(0, domain_summary["count"].max() * 1.48)

    blk_order = ["train", "test_cold", "diag_unseen_jd", "diag_unseen_resume"]
    blk_labels = ["Train\n(R_tr x J_tr)", "Cold-Start\nTest", "Diag:\nUnseen JD", "Diag:\nUnseen Res"]
    blk_vals = [audit["block_counts"][b] for b in blk_order]
    bars2 = axes[1].bar(blk_labels, blk_vals, color=["#4c72b0", "#5cb85c", "#f0ad4e", "#9467bd"])
    axes[1].set_title("Leakage-Free 70/30 2D Bipartite Block Split")
    axes[1].set_ylabel("Pairs")
    for b, v in zip(bars2, blk_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 50, str(v), ha="center", fontweight="bold")
    axes[1].set_ylim(0, max(blk_vals) * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_domain_and_coldstart_split.png", dpi=150)
    plt.close()

    stats_summary = {
        "audit": audit,
        "class_distribution": cls_counts.to_dict(),
        "resume_words_by_label": df.groupby("label")["r_words"].agg(["mean", "median", "min", "max"]).round(2).to_dict(),
        "jd_words_by_label": df.groupby("label")["j_words"].agg(["mean", "median", "min", "max"]).round(2).to_dict(),
        "kw_resume_words_p": float(kw_r.pvalue),
        "kw_jd_words_p": float(kw_j.pvalue),
        "spearman_jd_words_label": {"rho": round(float(rho_jlen), 4), "p": float(p_rho_jlen)},
        "tfidf_cos_by_label": df.groupby("label")["tfidf_cos"].agg(["mean", "median", "std"]).round(4).to_dict(),
        "kw_tfidf_cos_p": float(kw_cos.pvalue),
        "spearman_tfidf_cos_label": {"rho": round(float(rho_cos), 4), "p": float(p_rho_cos)},
        "missing_rates_pct": {
            "resume_city_state_artifact": round(float(df["r_has_city_state"].mean() * 100), 2),
            "resume_missing_explicit_years": round(float((1 - df["r_has_exp_years"].mean()) * 100), 2),
            "jd_missing_explicit_years": round(float((1 - df["j_has_exp_years"].mean()) * 100), 2),
            "resume_missing_degree": round(float((1 - df["r_has_degree"].mean()) * 100), 2),
            "jd_missing_degree": round(float((1 - df["j_has_degree"].mean()) * 100), 2),
        },
        "resumes_100pct_nofit": int((r_stats["nofit_rate"] == 1.0).sum()),
        "jds_100pct_nofit": int((j_stats["nofit_rate"] == 1.0).sum()),
        "domain_summary": domain_summary.to_dict(),
    }
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2)

    print("=== EDA SUMMARY SAVED ===")
    print(json.dumps(stats_summary, indent=2))


def _tag_jd_domain(txt: str) -> str:
    t = str(txt)[:450].lower()
    if any(k in t for k in ["data scien", "machine learning", "data analyst", "data engineer", "analytics", "bi "]):
        return "Data / AI"
    if any(k in t for k in ["software", "developer", "java", "python", ".net", "devops", "qa", "test", "cloud", "engineer"]):
        return "Software / IT"
    if any(k in t for k in ["accountant", "finance", "audit", "tax", "payroll", "bookkeep"]):
        return "Finance / Accounting"
    if any(k in t for k in ["sales", "marketing", "business development", "account executive"]):
        return "Sales / Marketing"
    if any(k in t for k in ["salesforce", "sap", "erp", "oracle", "analyst", "consultant", "project manager"]):
        return "Enterprise / PM"
    return "Other"


def run_eval() -> None:
    import time
    import fitz
    import joblib
    import psutil
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
    from extractor import extract_text_from_pdf
    from predict import _normalize_score, apply_consistency_guardrail, predict

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_parquet(DATA_DIR / "clean_splits.parquet")
    cache = joblib.load(DATA_DIR / "feature_cache.joblib")
    bundle = joblib.load(Path("artifacts/matcher_bundle.joblib"))
    with open(REPORTS_DIR / "training_metrics.json", encoding="utf-8") as f:
        train_metrics = json.load(f)

    fb = bundle["feature_builder"]
    te = df[df["block_split"] == "test_cold"].reset_index(drop=True)
    X_all, diags = fb.transform(
        te["resume_text"].tolist(),
        te["job_description_text"].tolist(),
        r_emb_cache=cache["r_emb"],
        j_emb_cache=cache["j_emb"],
        diag_cache=cache["diag"],
    )
    col_idx = [fb.feature_names_.index(c) for c in bundle["feature_columns"]]
    X_te = X_all[:, col_idx]
    y_true = te["label_id"].values

    proba = bundle["model"].predict_proba(X_te)
    raw_scores = np.clip(100.0 * (0.5 * proba[:, 1] + 1.0 * proba[:, 2]), 0.0, 100.0)
    t_low, t_high = bundle["score_thresholds"]
    norm_scores = np.array([
        _normalize_score(apply_consistency_guardrail(float(s), d, t_low, t_high)[0], t_low, t_high)
        for s, d in zip(raw_scores, diags)
    ])
    y_pred = np.where(norm_scores >= 70.0, 2, np.where(norm_scores >= 40.0, 1, 0))

    # --- CHART 6: Leakage Proof & Model Benchmark ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    lp = train_metrics["leakage_proof"]
    leak_labels = ["Macro-F1", "QWK", "ROC-AUC"]
    leaky_vals = [lp["bow_official_leaky_split"]["macro_f1"], lp["bow_official_leaky_split"]["qwk"], lp["bow_official_leaky_split"]["roc_auc_ovr"]]
    cold_vals = [lp["bow_cold_start_disjoint_split"]["macro_f1"], lp["bow_cold_start_disjoint_split"]["qwk"], lp["bow_cold_start_disjoint_split"]["roc_auc_ovr"]]
    x = np.arange(len(leak_labels))
    w = 0.35
    axes[0].bar(x - w / 2, leaky_vals, w, label="Official Split (99.94% Resume Leak)", color="#d9534f")
    axes[0].bar(x + w / 2, cold_vals, w, label="Cold-Start Split (0% Leak)", color="#4c72b0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(leak_labels)
    axes[0].set_ylim(0, 0.8)
    axes[0].set_title("Data Leakage Proof (Bag-of-Words LogReg)")
    axes[0].legend()
    for i, (v1, v2) in enumerate(zip(leaky_vals, cold_vals)):
        axes[0].text(i - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", fontsize=8.5)
        axes[0].text(i + w / 2, v2 + 0.015, f"{v2:.2f}", ha="center", fontsize=8.5)

    m_names = list(train_metrics["models"].keys())
    short_names = [m.split("_")[0] + "\n" + m.split("_")[-1] for m in m_names]
    cv_f1 = [train_metrics["models"][m]["cv_2d_mean"]["macro_f1"] for m in m_names]
    cv_qwk = [train_metrics["models"][m]["cv_2d_mean"]["qwk"] for m in m_names]
    x2 = np.arange(len(m_names))
    axes[1].plot(x2, cv_f1, marker="o", linewidth=2, label="2D CV Macro-F1")
    axes[1].plot(x2, cv_qwk, marker="s", linewidth=2, label="2D CV QWK (Ordinal)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_ylim(0, 0.58)
    axes[1].set_title("Progressive Model Comparison (Leakage-Free 2D CV)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_model_comparison.png", dpi=150)
    plt.close()

    # --- CHART 7: Confusion Matrix & Permutation Feature Importance ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Unsuitable", "Partially", "Suitable"],
        yticklabels=["Unsuitable", "Partially", "Suitable"],
        ax=axes[0],
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True Label")
    axes[0].set_title(f"Cold-Start Test Confusion Matrix (n={len(y_true)})")

    perm = permutation_importance(
        bundle["model"], X_te, y_true, n_repeats=10, random_state=SEED, scoring="f1_macro"
    )
    imp_df = (
        pd.DataFrame({"feature": bundle["feature_columns"], "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .head(12)
    )
    sns.barplot(data=imp_df, x="importance", y="feature", ax=axes[1], color="#4c72b0")
    axes[1].set_title("Top 12 Cold-Start Permutation Importances (Macro-F1)")
    axes[1].set_xlabel("Mean Macro-F1 Drop")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_confusion_and_importance.png", dpi=150)
    plt.close()

    # Category-wise performance on test_cold
    te["jd_domain"] = te["job_description_text"].map(_tag_jd_domain)
    te["y_true"] = y_true
    te["y_pred"] = y_pred
    te["score"] = norm_scores
    cat_metrics = {}
    for dom, grp in te.groupby("jd_domain"):
        cat_metrics[dom] = {
            "count": int(len(grp)),
            "accuracy": round(float(accuracy_score(grp["y_true"], grp["y_pred"])), 4),
            "macro_f1": round(float(f1_score(grp["y_true"], grp["y_pred"], average="macro", zero_division=0)), 4),
            "mean_score": round(float(grp["score"].mean()), 1),
        }

    # Select 6 concrete error analysis cases (largest score mismatches across classes)
    te["abs_err"] = np.abs(te["score"] - te["y_true"] * 50.0)
    err_df = te[te["y_true"] != te["y_pred"]].sort_values("abs_err", ascending=False)

    # Pick diverse failure types (False Positive Good Fit, False Negative No Fit, Partial misses)
    selected_indices = []
    for yt, yp in [(0, 2), (2, 0), (0, 1), (1, 0), (1, 2), (2, 1)]:
        sub = err_df[(err_df["y_true"] == yt) & (err_df["y_pred"] == yp)]
        if len(sub) > 0:
            selected_indices.append(int(sub.index[0]))
    error_cases = []
    for idx in selected_indices[:6]:
        row = te.iloc[idx]
        d = diags[idx]
        error_cases.append({
            "test_row": int(idx),
            "jd_domain": row["jd_domain"],
            "true_label": SUITABILITY_MAP[row["label"]],
            "pred_label": ID_TO_SUITABILITY[int(row["y_pred"])],
            "matching_score": float(row["score"]),
            "matched_skills": d["matched_skills"],
            "missing_skills": d["missing_skills"][:6],
            "exp_assessment": d["experience_assessment"]["detail"],
            "edu_assessment": d["qualification_assessment"]["detail"],
            "resume_snippet": " ".join(row["resume_text"].split())[:220],
            "jd_snippet": " ".join(row["job_description_text"].split())[:220],
        })

    # Verify predict(resume, job_description) contract, JSON-serializability, PDF round-trip, latency, RAM
    # Create a quick in-memory PDF to verify PDF extraction end-to-end
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Senior Python ML Engineer with 5 years experience in Python,\n"
        "Machine Learning, scikit-learn, XGBoost, SQL, Docker, AWS.\n"
        "Master degree in Computer Science.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    extracted_pdf_text = extract_text_from_pdf(pdf_bytes)

    scenarios = {
        "1_strong_match_pdf": (
            extracted_pdf_text,
            "Looking for Senior ML Engineer with 4+ years experience in Python, Machine Learning, scikit-learn, SQL, Docker, AWS. Master degree required.",
        ),
        "2_partial_match": (
            "Junior Python Developer with 1.5 years experience in Python, SQL, Flask. Bachelor of Technology.",
            "Looking for Senior ML Engineer with 5+ years experience in Python, Machine Learning, NLP, Docker, Kubernetes, AWS. Master degree required.",
        ),
        "3_clear_mismatch": (
            "Sales Executive with 6 years experience in B2B Cold Calling, Lead Generation, CRM, Retail Marketing. High School Diploma.",
            "Looking for Senior Backend Java Engineer with 5+ years experience in Java, Spring Boot, Microservices, Kubernetes, PostgreSQL. Bachelor in CS required.",
        ),
        "4_missing_info_not_mismatch": (
            "Backend Engineer working on Python, Docker, AWS, PostgreSQL, REST APIs, and microservices architectures.",
            "Looking for Backend Engineer with 3+ years experience in Python, Docker, AWS, PostgreSQL. Bachelor's degree required.",
        ),
        "5_empty_guardrail": (
            "hi",
            "Looking for Python Developer with 2+ years experience.",
        ),
    }

    contract_tests = {}
    latencies_ms = []
    for s_name, (r_txt, j_txt) in scenarios.items():
        t0 = time.perf_counter()
        out = predict(r_txt, j_txt)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if s_name != "5_empty_guardrail":
            latencies_ms.append(lat_ms)
        # Verify JSON serializability strictly
        serialized = json.dumps(out)
        assert isinstance(serialized, str)
        contract_tests[s_name] = {
            "latency_ms": lat_ms,
            "matching_score": out["matching_score"],
            "suitability": out["suitability"],
            "matched_skills": out["matched_skills"],
            "confirmed_mismatches": out["missing_mandatory_requirements"]["confirmed_mismatches"],
            "missing_information": out["missing_mandatory_requirements"]["missing_information"],
            "json_serializable": True,
        }

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)
    eval_summary = {
        "cold_test_classification_report": classification_report(
            y_true, y_pred, target_names=["Unsuitable", "Partially Suitable", "Suitable"], output_dict=True
        ),
        "cold_test_confusion_matrix": cm.tolist(),
        "top_permutation_importances": imp_df.round(4).to_dict(orient="records"),
        "category_metrics": cat_metrics,
        "error_analysis_cases": error_cases,
        "predict_contract_tests": contract_tests,
        "median_inference_latency_ms": round(float(np.median(latencies_ms)), 1),
        "process_rss_mb_with_model": rss_mb,
        "pdf_roundtrip_chars": len(extracted_pdf_text),
    }
    with open(REPORTS_DIR / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print("=== EVAL SUMMARY SAVED ===")
    print("RSS MB:", rss_mb, "| Median Latency ms:", eval_summary["median_inference_latency_ms"])
    print("Category Metrics:", json.dumps(cat_metrics, indent=2))
    print("Contract Tests:", json.dumps(contract_tests, indent=2))
    print("Error Cases Count:", len(error_cases))


ID_TO_SUITABILITY = {0: "Unsuitable", 1: "Partially Suitable", 2: "Suitable"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eda", action="store_true", help="Run dataset cleaning, 2D split, and EDA")
    parser.add_argument("--eval", action="store_true", help="Run post-training error analysis and predict() checks")
    args = parser.parse_args()
    if args.eda:
        run_eda()
    if args.eval:
        run_eval()
    if not args.eda and not args.eval:
        print("Pass --eda and/or --eval.")


if __name__ == "__main__":
    main()
