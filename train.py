"""Train, validate (4-fold 2D group CV), calibrate thresholds, benchmark, and save best matcher."""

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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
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
JD_CONSTANT_COLS = {"jd_skills_count", "mandatory_req_count", "exp_jd_missing", "edu_jd_missing"}


def expected_suitability_score(proba: np.ndarray) -> np.ndarray:
    """Map calibrated [P(Unsuitable), P(Partially Suitable), P(Suitable)] -> 0-100 score."""
    return np.clip(100.0 * (0.5 * proba[:, 1] + 1.0 * proba[:, 2]), 0.0, 100.0)


def apply_score_thresholds(scores: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    preds = np.zeros(len(scores), dtype=int)
    preds[(scores >= t_low) & (scores < t_high)] = 1
    preds[scores >= t_high] = 2
    return preds


def tune_score_thresholds(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Find ordinal score thresholds (t_low, t_high) on OOF CV scores maximizing Macro-F1 + QWK."""
    best_obj = -1.0
    best_pair = (38.0, 60.0)
    for t_low in np.linspace(24.0, 46.0, 23):
        for t_high in np.linspace(max(t_low + 8.0, 44.0), 68.0, 25):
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
    if cache_path.exists():
        print(f"Loading cached embeddings & diagnostics from {cache_path}...")
        cached = joblib.load(cache_path)
        return cached["r_emb"], cached["j_emb"], cached["diag"]

    r_texts = df["resume_text"].tolist()
    j_texts = df["job_description_text"].tolist()
    print("Precomputing ONNX chunk embeddings for unique resumes & JDs...")
    t0 = time.perf_counter()
    r_emb_cache = precompute_chunk_embeddings(r_texts, is_jd=False)
    j_emb_cache = precompute_chunk_embeddings(j_texts, is_jd=True)
    print(f"Embedded {len(r_emb_cache)} unique resumes & {len(j_emb_cache)} unique JDs in {time.perf_counter()-t0:.1f}s")

    print("Precomputing structured pair diagnostics...")
    diag_cache: dict[tuple[str, str], dict] = {}
    for r, j in zip(r_texts, j_texts):
        key = (_text_hash(r), _text_hash(j))
        if key not in diag_cache:
            diag_cache[key] = analyze_pair(r, j)

    joblib.dump({"r_emb": r_emb_cache, "j_emb": j_emb_cache, "diag": diag_cache}, cache_path, compress=3)
    return r_emb_cache, j_emb_cache, diag_cache


def make_models() -> dict[str, tuple[str, object, bool, bool]]:
    """Return dict of name -> (feature_mode, estimator_factory, needs_sample_weight, use_score_thresholds)."""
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
        "M1_Lexical_Struct_LogReg": (
            "no_semantic_relational",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)),
            ]),
            False,
            False,
        ),
        "M2_Lexical_Struct_XGB": (
            "no_semantic_relational",
            lambda: XGBClassifier(
                n_estimators=160,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.80,
                colsample_bytree=0.80,
                reg_lambda=8.0,
                min_child_weight=15,
                eval_metric="mlogloss",
                random_state=SEED,
                n_jobs=4,
            ),
            True,
            False,
        ),
        "M3_Hybrid_Semantic_LogReg": (
            "all_relational",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)),
            ]),
            False,
            False,
        ),
        "M4_Hybrid_Semantic_XGB_Reg": (
            "all_relational",
            lambda: XGBClassifier(
                n_estimators=160,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.80,
                colsample_bytree=0.80,
                reg_lambda=8.0,
                min_child_weight=15,
                eval_metric="mlogloss",
                random_state=SEED,
                n_jobs=4,
            ),
            True,
            False,
        ),
        "M5_Hybrid_Calibrated_Ensemble": (
            "all_relational",
            lambda: VotingClassifier(
                estimators=[
                    (
                        "lr",
                        CalibratedClassifierCV(
                            Pipeline([
                                ("scaler", StandardScaler()),
                                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
                            ]),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                    (
                        "xgb",
                        CalibratedClassifierCV(
                            XGBClassifier(
                                n_estimators=160,
                                max_depth=3,
                                learning_rate=0.04,
                                subsample=0.80,
                                colsample_bytree=0.80,
                                reg_lambda=8.0,
                                min_child_weight=15,
                                eval_metric="mlogloss",
                                random_state=SEED,
                                n_jobs=4,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ],
                voting="soft",
                weights=[1.0, 1.5],
            ),
            False,
            True,
        ),
    }


def slice_features(X: np.ndarray, names: list[str], mode: str) -> tuple[np.ndarray, list[str]]:
    if mode == "cosine_only":
        idx = [names.index("tfidf_word_cos")]
    elif mode == "no_semantic_relational":
        idx = [i for i, n in enumerate(names) if (not n.startswith("sem_")) and (n not in JD_CONSTANT_COLS)]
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
        fold_data.append((k, X_f_tr, tr_df.loc[tr_mask, "label_id"].values, X_f_va, tr_df.loc[va_mask, "label_id"].values, fb.feature_names_))

    full_fb = RelationalFeatureBuilder(include_semantic=True).fit(
        tr_df["resume_text"].tolist(), tr_df["job_description_text"].tolist(),
    )
    X_tr, _ = full_fb.transform(tr_df["resume_text"].tolist(), tr_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_cold, _ = full_fb.transform(te_cold_df["resume_text"].tolist(), te_cold_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_jd, _ = full_fb.transform(te_jd_df["resume_text"].tolist(), te_jd_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)
    X_res, _ = full_fb.transform(te_res_df["resume_text"].tolist(), te_res_df["job_description_text"].tolist(), r_emb_cache, j_emb_cache, diag_cache)

    y_tr = tr_df["label_id"].values
    y_cold = te_cold_df["label_id"].values
    y_jd = te_jd_df["label_id"].values
    y_res = te_res_df["label_id"].values

    models = make_models()
    results: dict[str, dict] = {}
    trained_models: dict[str, tuple[object, str, tuple[float, float] | None]] = {}

    for name, (mode, factory, use_sw, use_thresh) in models.items():
        oof_y, oof_proba = [], []
        fold_probas = []
        for k, Xf_tr, yf_tr, Xf_va, yf_va, f_names in fold_data:
            X1, _ = slice_features(Xf_tr, f_names, mode)
            X2, _ = slice_features(Xf_va, f_names, mode)
            est = factory()
            if use_sw:
                est.fit(X1, yf_tr, sample_weight=compute_sample_weight("balanced", yf_tr))
            else:
                est.fit(X1, yf_tr)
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
        if use_sw:
            final_est.fit(X_tr_sub, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        else:
            final_est.fit(X_tr_sub, y_tr)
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
            f"Train-Test-Gap={train_metrics['accuracy']-cold_metrics['accuracy']:.3f}"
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
