"""Train, validate (4-fold 2D group CV), augment hard negatives, benchmark, and save best matcher."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from analyze import DATA_DIR, REPORTS_DIR, build_clean_and_splits
from extractor import analyze_pair, clean_text
from features import RelationalFeatureBuilder, _text_hash, precompute_chunk_embeddings

ARTIFACTS_DIR = Path("artifacts")
SEED = 42
ID_TO_SUITABILITY = {0: "Unsuitable", 1: "Partially Suitable", 2: "Suitable"}

# Exclude pure JD-constant count columns so trees cannot memorize training JDs
JD_CONSTANT_COLS = {
    "jd_skills_count",
    "core_jd_skills_count",
    "mandatory_req_count",
    "exp_jd_missing",
    "edu_jd_missing",
}

MONOTONE_MAP = {
    "skill_match_ratio": 1,
    "core_skill_match_ratio": 1,
    "idf_jd_coverage": 1,
    "sem_doc_cos": 1,
    "sem_req_mean": 1,
    "sem_req_p25": 1,
    "mandatory_req_coverage": 1,
    "exp_confirmed_deficit": -1,
    "edu_confirmed_deficit": -1,
    "missing_skills_count": -1,
}


def expected_suitability_score(proba: np.ndarray) -> np.ndarray:
    """Map [P(Unsuitable), P(Partially Suitable), P(Suitable)] -> 0-100 score."""
    return np.clip(100.0 * (0.5 * proba[:, 1] + 1.0 * proba[:, 2]), 0.0, 100.0)


def apply_score_thresholds(scores: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    preds = np.zeros(len(scores), dtype=int)
    preds[(scores >= t_low) & (scores < t_high)] = 1
    preds[scores >= t_high] = 2
    return preds


def tune_score_thresholds(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Find ordinal score thresholds (t_low, t_high) on OOF CV scores maximizing Macro-F1 + QWK."""
    best_obj = -1.0
    best_pair = (33.0, 48.0)
    for t_low in np.linspace(26.0, 44.0, 19):
        for t_high in np.linspace(max(t_low + 8.0, 42.0), 66.0, 25):
            preds = apply_score_thresholds(scores, float(t_low), float(t_high))
            mf1 = f1_score(y_true, preds, average="macro", zero_division=0)
            qwk = cohen_kappa_score(y_true, preds, weights="quadratic")
            obj = mf1 + 0.35 * qwk
            if obj > best_obj:
                best_obj = obj
                best_pair = (round(float(t_low), 1), round(float(t_high), 1))
    return best_pair


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    onehot = np.eye(3)[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict:
    scores = expected_suitability_score(proba)
    rho, _ = spearmanr(scores, y_true)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f_macro), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "roc_auc_ovr": round(float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro")), 4),
        "log_loss": round(float(log_loss(y_true, proba)), 4),
        "brier_score": round(multiclass_brier(y_true, proba), 4),
        "score_spearman": round(float(rho), 4),
    }


def run_leakage_memorization_proof(df: pd.DataFrame) -> dict:
    """Prove experimentally why naive/official splits inflate accuracy via resume memorization."""
    tr_off = df[df["orig_split"] == "train"]
    te_off = df[df["orig_split"] == "test"]
    tr_blk = df[df["block_split"] == "train"]
    te_blk = df[df["block_split"] == "test_cold"]

    def fit_bow(tr_sub: pd.DataFrame, te_sub: pd.DataFrame) -> dict:
        vec = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2))
        X_tr = vec.fit_transform(
            (tr_sub["resume_text"] + " [SEP] " + tr_sub["job_description_text"]).map(clean_text)
        )
        X_te = vec.transform(
            (te_sub["resume_text"] + " [SEP] " + te_sub["job_description_text"]).map(clean_text)
        )
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(X_tr, tr_sub["label_id"].values)
        return evaluate_predictions(
            te_sub["label_id"].values, clf.predict(X_te), clf.predict_proba(X_te)
        )

    return {
        "bow_official_leaky_split": fit_bow(tr_off, te_off),
        "bow_cold_start_disjoint_split": fit_bow(tr_blk, te_blk),
    }


def make_cv_folds(tr_df: pd.DataFrame):
    for k in range(4):
        tr_mask = (tr_df["r_cv_fold"] != k) & (tr_df["j_cv_fold"] != k)
        va_mask = (tr_df["r_cv_fold"] == k) & (tr_df["j_cv_fold"] == k)
        yield k, tr_mask.values, va_mask.values


def build_or_load_caches(df: pd.DataFrame):
    cache_path = DATA_DIR / "feature_cache.joblib"
    r_texts = df["resume_text"].tolist()
    j_texts = df["job_description_text"].tolist()

    if cache_path.exists():
        print(f"Loading cached embeddings & diagnostics from {cache_path}...")
        cached = joblib.load(cache_path)
        r_emb_cache = cached.get("r_emb")
        j_emb_cache = cached.get("j_emb")
        diag_cache = cached.get("diag")
        if r_emb_cache is not None and j_emb_cache is not None and diag_cache is not None:
            return r_emb_cache, j_emb_cache, diag_cache
    else:
        r_emb_cache = j_emb_cache = None

    if r_emb_cache is None:
        print("Embedding unique resumes...")
        r_emb_cache = precompute_chunk_embeddings(r_texts, is_jd=False)

    t0 = time.perf_counter()
    print("Embedding boilerplate-stripped unique JDs & refreshing diagnostics...")
    j_emb_cache = precompute_chunk_embeddings(j_texts, is_jd=True)
    diag_cache: dict[tuple[str, str], dict] = {}
    for r, j in zip(r_texts, j_texts):
        key = (_text_hash(r), _text_hash(j))
        if key not in diag_cache:
            diag_cache[key] = analyze_pair(r, j)
    print(f"Refreshed {len(j_emb_cache)} JDs & {len(diag_cache)} pair diagnostics in {time.perf_counter()-t0:.1f}s")

    joblib.dump({"r_emb": r_emb_cache, "j_emb": j_emb_cache, "diag": diag_cache}, cache_path, compress=3)
    return r_emb_cache, j_emb_cache, diag_cache


def compute_oof_noise_weights(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Gentle 2D-CV confident learning: down-weight severe label contradictions without deleting rows."""
    weights = np.ones(len(y), dtype=np.float32)
    n_splits = min(3, len(np.unique(groups)))
    if n_splits < 2:
        return weights
    gkf = GroupKFold(n_splits=n_splits)
    oof_p = np.zeros((len(y), 3), dtype=np.float32)
    for tr_i, va_i in gkf.split(X, y, groups=groups):
        clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.3, max_iter=500, random_state=SEED))])
        clf.fit(X[tr_i], y[tr_i])
        oof_p[va_i] = clf.predict_proba(X[va_i])

    assigned_p = oof_p[np.arange(len(y)), y]
    max_p = oof_p.max(axis=1)
    # Only down-weight high-confidence opposite contradictions
    noisy = (assigned_p < 0.14) & (max_p > 0.62)
    weights[noisy] = 0.35
    return weights


def augment_hard_negatives(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    cols: list[str],
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only synthetic hard negatives (keyword spam, OOD non-resume prose, core-skill drop)."""
    if "action_verb_density" not in cols or "resume_structure_score" not in cols:
        return X, y, weights

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y >= 1)[0]
    if len(pos_idx) < 30:
        return X, y, weights

    col_i = {c: i for i, c in enumerate(cols)}
    n_each = max(20, int(0.05 * len(X)))

    def pick(n: int) -> np.ndarray:
        return X[rng.choice(pos_idx, size=n, replace=True)].copy()

    # 1. Keyword-spam negatives: strong skills/semantic overlap, zero verbs/structure
    spam = pick(n_each)
    spam[:, col_i["action_verb_density"]] = rng.uniform(0.0, 0.004, size=n_each)
    spam[:, col_i["resume_structure_score"]] = rng.choice([0.0, 0.25], size=n_each, p=[0.7, 0.3])
    spam[:, col_i["exp_resume_missing"]] = 1.0
    spam[:, col_i["edu_resume_missing"]] = 1.0
    spam[:, col_i["exp_gap"]] = 0.0
    spam[:, col_i["exp_confirmed_deficit"]] = 0.0
    spam[:, col_i["edu_gap"]] = 0.0
    spam[:, col_i["edu_confirmed_deficit"]] = 0.0

    # 2. OOD non-resume prose negatives: high/medium verbs & prose, low resume structure & low core skills
    ood = pick(n_each)
    ood[:, col_i["resume_structure_score"]] = rng.choice([0.0, 0.25], size=n_each, p=[0.6, 0.4])
    ood[:, col_i["skill_match_ratio"]] = rng.uniform(0.0, 0.28, size=n_each)
    ood[:, col_i["core_skill_match_ratio"]] = rng.uniform(0.0, 0.25, size=n_each)
    ood[:, col_i["matched_skills_count"]] = rng.integers(0, 3, size=n_each)
    ood[:, col_i["exp_resume_missing"]] = 1.0
    ood[:, col_i["edu_resume_missing"]] = 1.0
    ood[:, col_i["exp_gap"]] = 0.0
    ood[:, col_i["exp_confirmed_deficit"]] = 0.0
    if "sem_doc_cos" in col_i:
        ood[:, col_i["sem_doc_cos"]] = rng.uniform(0.45, 0.68, size=n_each)
        ood[:, col_i["sem_req_mean"]] = rng.uniform(0.45, 0.66, size=n_each)

    # 3. Core-stack missing negatives: peripheral overlap (0.25-0.44), core title skills near 0
    core_drop = pick(n_each)
    core_drop[:, col_i["core_skill_match_ratio"]] = rng.uniform(0.0, 0.25, size=n_each)
    core_drop[:, col_i["skill_match_ratio"]] = rng.uniform(0.20, 0.42, size=n_each)
    core_drop[:, col_i["idf_jd_coverage"]] = rng.uniform(0.05, 0.25, size=n_each)
    if "sem_req_mean" in col_i:
        core_drop[:, col_i["sem_req_mean"]] = np.minimum(core_drop[:, col_i["sem_req_mean"]], 0.65)

    # 4. Concise missing-info valid profiles (keeps real short summaries with verbs & high skills from triggering OOD reject)
    good_idx = np.where(y == 2)[0]
    n_concise = min(n_each, len(good_idx))
    concise = X[rng.choice(good_idx, size=n_concise, replace=True)].copy()
    concise[:, col_i["resume_structure_score"]] = rng.choice([0.0, 0.25, 0.50], size=n_concise, p=[0.4, 0.4, 0.2])
    concise[:, col_i["action_verb_density"]] = rng.uniform(0.025, 0.08, size=n_concise)
    concise[:, col_i["exp_resume_missing"]] = 1.0
    concise[:, col_i["edu_resume_missing"]] = 1.0
    concise[:, col_i["exp_gap"]] = 0.0
    concise[:, col_i["exp_confirmed_deficit"]] = 0.0
    concise[:, col_i["edu_gap"]] = 0.0
    concise[:, col_i["edu_confirmed_deficit"]] = 0.0
    concise[:, col_i["skill_match_ratio"]] = np.maximum(concise[:, col_i["skill_match_ratio"]], 0.60)
    concise[:, col_i["core_skill_match_ratio"]] = np.maximum(concise[:, col_i["core_skill_match_ratio"]], 0.60)

    X_aug = np.vstack([X, spam, ood, core_drop, concise])
    y_aug = np.concatenate([y, np.zeros(3 * n_each, dtype=int), np.full(n_concise, 2, dtype=int)])
    w_aug = np.concatenate([weights, np.full(3 * n_each + n_concise, 0.85, dtype=np.float32)])
    return X_aug, y_aug, w_aug


def make_models(all_cols: list[str]) -> dict[str, tuple[str, object, bool, bool]]:
    """Return dict of name -> (feature_mode, factory_fn, apply_aug_and_weights, use_score_thresholds)."""
    mono_tuple = tuple(MONOTONE_MAP.get(c, 0) for c in all_cols)

    def make_xgb():
        return XGBClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_lambda=8.0,
            min_child_weight=15,
            monotone_constraints=mono_tuple,
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=4,
        )

    def make_lr(balanced: bool = False):
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced" if balanced else None,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ])

    return {
        "M0_Baseline_TFIDF_Cosine": (
            "cosine_only",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)),
            ]),
            False,
            False,
        ),
        "M1_Logistic_Regression": (
            "all_relational",
            lambda: make_lr(balanced=True),
            True,
            False,
        ),
        "M2_Random_Forest": (
            "all_relational",
            lambda: RandomForestClassifier(
                n_estimators=240,
                max_depth=8,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=4,
            ),
            True,
            False,
        ),
        "M3_Monotonic_XGBoost": (
            "all_relational",
            make_xgb,
            True,
            True,
        ),
        "M4_Soft_Voting_Ensemble": (
            "all_relational",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    VotingClassifier(
                        estimators=[
                            ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
                            ("xgb", make_xgb()),
                        ],
                        voting="soft",
                        weights=[1.0, 1.5],
                    ),
                ),
            ]),
            True,
            True,
        ),
    }


def _fit_model(est, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
    if sample_weight is None:
        est.fit(X, y)
    elif isinstance(est, Pipeline):
        est.fit(X, y, clf__sample_weight=sample_weight)
    else:
        est.fit(X, y, sample_weight=sample_weight)


def slice_features(X: np.ndarray, names: list[str], mode: str) -> tuple[np.ndarray, list[str]]:
    if mode == "cosine_only":
        idx = [names.index("tfidf_word_cos")]
    elif mode == "all_relational":
        idx = [i for i, n in enumerate(names) if n not in JD_CONSTANT_COLS]
    else:
        idx = list(range(len(names)))
    return X[:, idx], [names[i] for i in idx]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_path = DATA_DIR / "clean_splits.parquet"
    df = pd.read_parquet(clean_path) if clean_path.exists() else build_clean_and_splits()[0]

    print("Running leakage memorization proof...")
    leakage_proof = run_leakage_memorization_proof(df)

    r_emb_cache, j_emb_cache, diag_cache = build_or_load_caches(df)

    tr_df = df[df["block_split"] == "train"].reset_index(drop=True)
    te_cold_df = df[df["block_split"] == "test_cold"].reset_index(drop=True)
    te_jd_df = df[df["block_split"] == "diag_unseen_jd"].reset_index(drop=True)
    te_res_df = df[df["block_split"] == "diag_unseen_resume"].reset_index(drop=True)

    fold_data = []
    for k, tr_mask, va_mask in make_cv_folds(tr_df):
        fb = RelationalFeatureBuilder(include_semantic=True).fit(
            tr_df.loc[tr_mask, "resume_text"].tolist(),
            tr_df.loc[tr_mask, "job_description_text"].tolist(),
        )
        X_f_tr, _ = fb.transform(
            tr_df.loc[tr_mask, "resume_text"].tolist(),
            tr_df.loc[tr_mask, "job_description_text"].tolist(),
            r_emb_cache=r_emb_cache, j_emb_cache=j_emb_cache, diag_cache=diag_cache,
        )
        X_f_va, _ = fb.transform(
            tr_df.loc[va_mask, "resume_text"].tolist(),
            tr_df.loc[va_mask, "job_description_text"].tolist(),
            r_emb_cache=r_emb_cache, j_emb_cache=j_emb_cache, diag_cache=diag_cache,
        )
        fold_data.append((
            k,
            X_f_tr,
            tr_df.loc[tr_mask, "label_id"].values,
            tr_df.loc[tr_mask, "r_hash"].values,
            X_f_va,
            tr_df.loc[va_mask, "label_id"].values,
            fb.feature_names_,
        ))

    full_fb = RelationalFeatureBuilder(include_semantic=True).fit(
        tr_df["resume_text"].tolist(), tr_df["job_description_text"].tolist(),
    )
    X_tr, _ = full_fb.transform(tr_df["resume_text"].tolist(), tr_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_cold, _ = full_fb.transform(te_cold_df["resume_text"].tolist(), te_cold_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_jd, _ = full_fb.transform(te_jd_df["resume_text"].tolist(), te_jd_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_res, _ = full_fb.transform(te_res_df["resume_text"].tolist(), te_res_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)

    y_tr = tr_df["label_id"].values
    g_tr = tr_df["r_hash"].values
    y_cold = te_cold_df["label_id"].values
    y_jd = te_jd_df["label_id"].values
    y_res = te_res_df["label_id"].values

    _, rel_cols = slice_features(X_tr, full_fb.feature_names_, "all_relational")
    models = make_models(rel_cols)
    results: dict[str, dict] = {}
    trained_models: dict[str, tuple[object, str, tuple[float, float] | None]] = {}

    for name, (mode, factory, use_aug, use_thresh) in models.items():
        oof_y, oof_proba = [], []
        fold_probas = []
        for k, Xf_tr, yf_tr, gf_tr, Xf_va, yf_va, f_names in fold_data:
            X1, cols1 = slice_features(Xf_tr, f_names, mode)
            X2, _ = slice_features(Xf_va, f_names, mode)
            est = factory()
            if use_aug:
                w1 = compute_oof_noise_weights(X1, yf_tr, gf_tr)
                X1_fit, y1_fit, w1_fit = augment_hard_negatives(X1, yf_tr, w1, cols1, seed=SEED + k)
                _fit_model(est, X1_fit, y1_fit, sample_weight=w1_fit)
            else:
                _fit_model(est, X1, yf_tr)
            p_va = est.predict_proba(X2)
            fold_probas.append((yf_va, est.predict(X2), p_va))
            oof_y.append(yf_va)
            oof_proba.append(p_va)

        thresh_pair = None
        if use_thresh:
            oof_y_all = np.concatenate(oof_y)
            oof_scores_all = expected_suitability_score(np.vstack(oof_proba))
            thresh_pair = tune_score_thresholds(oof_y_all, oof_scores_all)

        cv_fold_metrics = []
        for yf_va, pred_va, p_va in fold_probas:
            if thresh_pair is not None:
                pred_va = apply_score_thresholds(expected_suitability_score(p_va), *thresh_pair)
            cv_fold_metrics.append(evaluate_predictions(yf_va, pred_va, p_va))

        cv_mean = {m: round(float(np.mean([fm[m] for fm in cv_fold_metrics])), 4) for m in cv_fold_metrics[0]}

        X_tr_sub, used_cols = slice_features(X_tr, full_fb.feature_names_, mode)
        X_cold_sub, _ = slice_features(X_cold, full_fb.feature_names_, mode)
        X_jd_sub, _ = slice_features(X_jd, full_fb.feature_names_, mode)
        X_res_sub, _ = slice_features(X_res, full_fb.feature_names_, mode)

        final_est = factory()
        t_fit = time.perf_counter()
        if use_aug:
            w_full = compute_oof_noise_weights(X_tr_sub, y_tr, g_tr)
            X_fit, y_fit, w_fit = augment_hard_negatives(X_tr_sub, y_tr, w_full, used_cols, seed=SEED)
            _fit_model(final_est, X_fit, y_fit, sample_weight=w_fit)
        else:
            _fit_model(final_est, X_tr_sub, y_tr)
        fit_sec = round(time.perf_counter() - t_fit, 2)

        def eval_split(X_s, y_s):
            pr = final_est.predict_proba(X_s)
            yp = apply_score_thresholds(expected_suitability_score(pr), *thresh_pair) if thresh_pair else final_est.predict(X_s)
            return evaluate_predictions(y_s, yp, pr)

        cold_metrics = eval_split(X_cold_sub, y_cold)
        train_metrics = eval_split(X_tr_sub, y_tr)
        jd_metrics = eval_split(X_jd_sub, y_jd)
        res_metrics = eval_split(X_res_sub, y_res)

        results[name] = {
            "feature_mode": mode,
            "num_features": len(used_cols),
            "score_thresholds": list(thresh_pair) if thresh_pair else None,
            "fit_seconds": fit_sec,
            "cv_2d_mean": cv_mean,
            "train_metrics": train_metrics,
            "test_cold_metrics": cold_metrics,
            "diag_unseen_jd": jd_metrics,
            "diag_unseen_resume": res_metrics,
        }
        trained_models[name] = (final_est, mode, thresh_pair)
        print(
            f"[{name}] CV Macro-F1={cv_mean['macro_f1']:.4f} QWK={cv_mean['qwk']:.4f} | "
            f"Cold-Test Macro-F1={cold_metrics['macro_f1']:.4f} Acc={cold_metrics['accuracy']:.4f} "
            f"QWK={cold_metrics['qwk']:.4f} Brier={cold_metrics['brier_score']:.4f} "
            f"Gap={train_metrics['accuracy']-cold_metrics['accuracy']:.3f}"
        )

    def cv_rank_key(item):
        m = item[1]["cv_2d_mean"]
        return (m["macro_f1"] + 0.5 * m["qwk"] - 0.1 * m["brier_score"])

    best_name = max(results.items(), key=cv_rank_key)[0]
    best_est, best_mode, best_thresh = trained_models[best_name]
    _, best_cols = slice_features(X_tr, full_fb.feature_names_, best_mode)

    bundle = {
        "model_name": best_name,
        "feature_mode": best_mode,
        "feature_builder": full_fb,
        "feature_columns": best_cols,
        "model": best_est,
        "score_thresholds": best_thresh,
        "id_to_suitability": ID_TO_SUITABILITY,
        "score_definition": "100 * (0.5 * P(Partially Suitable) + 1.0 * P(Suitable))",
    }
    bundle_path = ARTIFACTS_DIR / "matcher_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)
    bundle_mb = round(bundle_path.stat().st_size / 1e6, 2)

    out_summary = {
        "best_model_selected_by_cv": best_name,
        "bundle_size_mb": bundle_mb,
        "process_rss_mb": rss_mb,
        "leakage_proof": leakage_proof,
        "models": results,
    }
    with open(REPORTS_DIR / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    print(f"\nSaved best model '{best_name}' (thresholds={best_thresh}) to {bundle_path} ({bundle_mb} MB), RSS={rss_mb} MB")


if __name__ == "__main__":
    main()
