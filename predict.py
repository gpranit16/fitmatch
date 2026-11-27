"""Inference module exposing the mandatory predict(resume, job_description) contract."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extractor import clean_text

BUNDLE_PATH = Path(__file__).resolve().parent / "artifacts" / "matcher_bundle.joblib"


@lru_cache(maxsize=1)
def _load_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Trained model bundle not found at {BUNDLE_PATH}. Run `python train.py` first."
        )
    return joblib.load(BUNDLE_PATH)


def _normalize_score(raw_score: float, t_low: float, t_high: float) -> float:
    """Monotonically map raw expected utility (0..100) so cutoffs align with (40, 70)."""
    if raw_score <= t_low:
        norm = (raw_score / max(t_low, 1e-6)) * 40.0
    elif raw_score <= t_high:
        norm = 40.0 + ((raw_score - t_low) / max(t_high - t_low, 1e-6)) * 30.0
    else:
        norm = 70.0 + ((raw_score - t_high) / max(100.0 - t_high, 1e-6)) * 30.0
    return round(float(np.clip(norm, 0.0, 100.0)), 1)


def apply_consistency_guardrail(
    raw_score: float,
    diag: dict,
    t_low: float,
    t_high: float,
) -> tuple[float, list[str]]:
    """Apply transparent consistency & OOD authenticity guardrails without overriding valid matches."""
    ns = diag["numeric_signals"]
    flags: list[str] = []
    adj = raw_score

    # 1. Authenticity / OOD Gate: comma-only keyword spam or non-resume spec/fragment
    is_keyword_spam = ns.get("resume_structure_score", 1.0) < 0.30 and ns.get("action_verb_density", 1.0) < 0.008
    is_non_resume_ood = (
        ns.get("resume_structure_score", 1.0) < 0.35
        and ns["skill_match_ratio"] < 0.35
        and diag["experience_assessment"]["status"] == "Missing Information"
    )
    if is_keyword_spam or is_non_resume_ood:
        if adj >= t_low:
            adj = min(adj, t_low - 3.0)
        flags.append("ood_low_resume_structure")

    # 2. Core-Skill & Partial-Stack Consistency Guard: prevent 33-44% partial stacks from scoring Suitable
    has_partial_stack_gap = ns["jd_skills_count"] >= 4 and ns["skill_match_ratio"] < 0.45
    has_core_skill_gap = ns.get("core_jd_skills_count", 0.0) >= 2 and ns.get("core_skill_match_ratio", 1.0) < 0.45
    has_exp_and_skill_gap = ns["exp_confirmed_deficit"] >= 2.0 and ns["skill_match_ratio"] < 0.55
    if (has_partial_stack_gap or has_core_skill_gap or has_exp_and_skill_gap) and adj >= t_high:
        adj = min(adj, t_high - 2.0)
        flags.append("confirmed_core_or_exp_gap")

    return adj, flags


def _build_explanation(
    suitability: str,
    score: float,
    diag: dict,
    feat_map: dict[str, float],
) -> str:
    parts: list[str] = [
        f"Predicted '{suitability}' (Matching Score: {score:.1f}/100) using hybrid semantic + lexical + structured ML features."
    ]
    matched = diag["matched_skills"]
    jd_skills = diag["jd_skills"]
    if jd_skills:
        parts.append(
            f"Skill alignment: matched {len(matched)}/{len(jd_skills)} canonical JD skills"
            + (f" ({', '.join(matched[:6])})" if matched else "")
            + "."
        )
    elif diag["dynamic_terms_matched"]:
        parts.append(
            f"Domain term alignment: matched {len(diag['dynamic_terms_matched'])}/{len(diag['dynamic_terms_jd'])} key JD terms"
            f" ({', '.join(diag['dynamic_terms_matched'][:6])})."
        )

    if "sem_doc_cos" in feat_map:
        parts.append(
            f"Semantic similarity: overall={feat_map['sem_doc_cos']:.2f}, requirement-max={feat_map['sem_req_max']:.2f}."
        )

    parts.append(f"Experience: {diag['experience_assessment']['detail']}")
    parts.append(f"Qualification: {diag['qualification_assessment']['detail']}")

    if diag["confirmed_mismatches"]:
        parts.append("Confirmed mismatches: " + "; ".join(diag["confirmed_mismatches"]) + ".")
    if diag["missing_information"]:
        parts.append("Missing info (not treated as confirmed mismatch): " + "; ".join(diag["missing_information"]) + ".")
    return " ".join(parts)


def predict(resume: str, job_description: str) -> dict:
    """Evaluate candidate-job suitability from plain-text resume and job description."""
    res_clean = clean_text(resume)
    jd_clean = clean_text(job_description)

    if len(res_clean.split()) < 5 or len(jd_clean.split()) < 5:
        return {
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": {
                "confirmed_mismatches": ["Insufficient resume or job description content (< 5 words)."],
                "missing_information": [],
                "summary": ["[Confirmed Mismatch] Insufficient resume or job description content."],
            },
            "experience_and_qualification_assessment": {
                "experience": {"status": "Missing Information", "resume_years": None, "jd_required_years": None, "gap_years": 0.0, "detail": "Insufficient text."},
                "qualification": {"status": "Missing Information", "resume_level": "Not specified", "jd_required_level": "Not specified", "detail": "Insufficient text."},
            },
            "prediction_explanation": "Cannot reliably match because resume or job description contains fewer than 5 words.",
            "class_probabilities": {"Unsuitable": 1.0, "Partially Suitable": 0.0, "Suitable": 0.0},
            "score_details": {"raw_expected_score": 0.0, "guardrail_flags": ["insufficient_text"], "model": "guardrail"},
        }

    bundle = _load_bundle()
    fb = bundle["feature_builder"]
    X_all, diags = fb.transform([res_clean], [jd_clean])
    diag = diags[0]

    col_idx = [fb.feature_names_.index(c) for c in bundle["feature_columns"]]
    X_sub = X_all[:, col_idx]
    feat_map = {c: float(X_sub[0, i]) for i, c in enumerate(bundle["feature_columns"])}

    proba = bundle["model"].predict_proba(X_sub)[0]
    raw_score = float(np.clip(100.0 * (0.5 * proba[1] + 1.0 * proba[2]), 0.0, 100.0))

    thresholds = bundle.get("score_thresholds") or (33.0, 48.0)
    t_low, t_high = float(thresholds[0]), float(thresholds[1])
    adj_raw_score, guardrail_flags = apply_consistency_guardrail(raw_score, diag, t_low, t_high)
    matching_score = _normalize_score(adj_raw_score, t_low, t_high)

    if matching_score >= 70.0:
        suitability = "Suitable"
    elif matching_score >= 40.0:
        suitability = "Partially Suitable"
    else:
        suitability = "Unsuitable"

    missing_info = list(diag["missing_information"])
    if "ood_low_resume_structure" in guardrail_flags:
        missing_info.append("Low candidate resume structure / non-resume or keyword-only text detected.")

    missing_summary = [f"[Confirmed Mismatch] {m}" for m in diag["confirmed_mismatches"]] + [
        f"[Missing Info] {m}" for m in missing_info
    ]
    explanation = _build_explanation(suitability, matching_score, diag, feat_map)
    if "ood_low_resume_structure" in guardrail_flags:
        explanation += " Authenticity gate applied: document lacks standard resume work/narrative structure."
    elif "confirmed_core_or_exp_gap" in guardrail_flags:
        explanation += " Consistency guardrail applied: confirmed core-skill or experience gap caps rating below 'Suitable'."

    return {
        "matching_score": matching_score,
        "suitability": suitability,
        "matched_skills": list(diag["matched_skills"]),
        "missing_mandatory_requirements": {
            "confirmed_mismatches": list(diag["confirmed_mismatches"]),
            "missing_information": missing_info,
            "summary": missing_summary,
        },
        "experience_and_qualification_assessment": {
            "experience": diag["experience_assessment"],
            "qualification": diag["qualification_assessment"],
        },
        "prediction_explanation": explanation,
        "class_probabilities": {
            "Unsuitable": round(float(proba[0]), 4),
            "Partially Suitable": round(float(proba[1]), 4),
            "Suitable": round(float(proba[2]), 4),
        },
        "score_details": {
            "raw_expected_score": round(raw_score, 2),
            "consistency_guardrail_applied": bool(guardrail_flags),
            "guardrail_flags": guardrail_flags,
            "normalized_thresholds": {"Suitable": ">= 70.0", "Partially Suitable": "40.0 - 69.9", "Unsuitable": "< 40.0"},
            "model": bundle["model_name"],
        },
    }
