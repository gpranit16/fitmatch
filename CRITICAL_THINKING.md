# Critical Thinking Responses (Section 4)

All responses below are grounded in empirical observations and controlled experiments recorded in [`reports/REPORT.md`](reports/REPORT.md).

---

### 1. How would you verify whether a model reporting 98% accuracy is reliable?

High accuracy alone proves nothing without auditing **leakage, class imbalance, calibration, and slice performance**:
1. **Audit Group/Entity Overlap & Data Leakage:** In our dataset (`cnamuangtoun/resume-job-description-fit`), **`99.94%` (`1,758 / 1,759`) of official test rows reused resumes present in the training set**, and `20.5%` (`132 / 643`) of resumes were `No Fit` 100% of the time. When we evaluated a Bag-of-Words Logistic Regression on the official leaky split vs our strict 2D cold-start disjoint split (`0%` resume & `0%` JD overlap), **QWK collapsed by `71%` (`0.2706 -> 0.0786`) and Macro-F1 dropped `25%` (`0.4617 -> 0.3482`)**. A 98%-accuracy resume-JD model must first be re-evaluated on strictly disjoint `(unseen resume, unseen JD)` pairs.
2. **Check Beyond-Accuracy & Imbalance Metrics:** Report **Macro-F1**, **Quadratic Weighted Kappa (QWK)**, per-class precision/recall, and confusion matrix. A trivial majority classifier on an imbalanced `98/2` split gets `98%` accuracy with `0.0` recall on the minority class.
3. **Verify Probability Calibration (Brier / Log-Loss / Reliability Curves):** Check whether `90%` predicted confidence corresponds to `90%` empirical accuracy.
4. **Spurious Correlation & Adversarial Slice Testing:** Test invariance to resume/JD length (`Kruskal p=2.8e-12` JD length bias observed in EDA), template placeholders (`51.52%` `"City, State"` artifact), keyword-stuffed resumes without experience, and domain slices (e.g., `Sales/Marketing` vs `Software/IT`).
5. **Independent Sanity Stress Checks:** Verify logical monotonicity (removing required skills or introducing a confirmed 4-year experience shortfall must lower suitability, whereas merely omitting unmentioned metadata must not trigger false confirmed mismatches).

---

### 2. How would you identify the root cause of incorrect predictions?

Follow a structured **4-stage error triage**:
1. **Stratify Errors by Severity & Type:** Inspect the confusion matrix and sort failures by ordinal error (`|score - true_ordinal * 50|`), separating severe opposite-end failures (`Unsuitable <-> Suitable`) from adjacent boundary errors (`Partially Suitable <-> Suitable`).
2. **Isolate Parser/Extraction vs Feature vs Label Noise Root Causes:**
   * **Parser / Structure & Extraction Audit:** Inspect extracted fields (`matched_skills`, `core_skill_match_ratio`, `experience_assessment`, `qualification_assessment`, `resume_structure_score`) to verify whether section headers, degree ranges, or JD marketing boilerplate polluted matching.
   * **Feature/Representation Blindness:** In `test_row=239`, the candidate satisfied years (`5.0 >= 5.0 yrs`) against a Senior backend/cloud JD (`aws`, `data modeling`, `docker`, `java`, `kubernetes`, `leadership`), so semantic alignment scored `69.7 Partially Suitable` despite `0/6` canonical skill matches. In `test_row=417`, boilerplate + accounting overlap (`7.1 >= 5.0 yrs`) scored `Suitable (86.8)` on a `Potential Fit` row.
   * **Ground-Truth Label Noise:** In `test_row=675` (labeled `Good Fit` in raw data), an *"Administrative Records Clerk transitioning into Teacher Assistant"* (`5.6 yrs`) was paired against a *"10+ yr Salesforce Vlocity Architect"* JD. Model predicted `Unsuitable (8.8)` — the prediction was logically sound (`0` skills, `-4.4 yr` deficit), while the public label was noisy.
3. **Feature Attribution (`Permutation Importance` / `SHAP`):** Verify which features drove predictions (`sem_req_mean` `0.0209`, `sem_req_max` `0.0159`, `exp_gap` `0.0133`, `core_skill_match_ratio` `0.0103`, `exp_confirmed_deficit` `0.0096` led our cold-start evaluation).

---

### 3. How would you improve performance without collecting additional data?

1. **Eliminate Spurious / Leakage-Prone Signals:** Dropping JD-constant count columns inside `features.py`, stripping EEO/"About Us" JD boilerplate (`strip_jd_boilerplate()`), and enforcing domain-agnostic **monotonicity constraints (`MONOTONE_MAP`)** on regularized XGBoost (`M3_Monotonic_XGBoost`) keep predictions grounded in genuine alignment (`2D CV ROC-AUC` rose `0.6765 -> 0.6897`).
2. **2D-CV OOF Label-Noise Down-Weighting & Hard-Negative Augmentation:** Computing out-of-fold contradiction weights (`0.35x` via `compute_oof_noise_weights`) and synthesizing train-only adversarial keyword-spam, OOD prose, core-stack drop, and concise missing-info profiles (`augment_hard_negatives`) improved **2D CV Macro-F1 (`0.4543 -> 0.4687`)** and **2D CV QWK (`0.3297 -> 0.3735`)** while cutting severe `Unsuitable -> Suitable` cold-test false positives by **`41%` (`83 -> 49`)**.
3. **Core Role Skills, IDF Coverage & Authenticity Features (`extractor.py`, `features.py`):** Adding `extract_core_jd_skills()` (`core_skill_match_ratio`), `idf_jd_coverage`, `action_verb_density`, and `resume_structure_score` sharpened separation between real resumes and keyword-stuffed text (`2D CV Brier 0.5766 -> 0.5714`).
4. **Soft-Voting Ensemble & Threshold Tuning (`M4_Soft_Voting_Ensemble`):** Combining regularized `LogisticRegression`, `RandomForestClassifier`, and `Monotonic XGBoost` with CV-tuned ordinal cutoffs `(27.0, 46.0)` achieved our strongest CV balance (`0.52 MB` bundle).
5. **OOD Authenticity & Core/Experience Consistency Guardrail (`predict.py`):** Rejecting unstructured keyword spam (`ood_low_resume_structure`) and capping severe core-skill (`<0.45`) or experience (`>=2.0 yr` deficit with `<0.55` skills) gaps (`confirmed_core_or_exp_gap`) raised our `136-pair` real-PDF + adversarial stress suite pass rate from **`15/18` to `20/21`**.

---

### 4. How would your solution handle unseen skills, job roles, and candidate profiles?

1. **Domain-Agnostic Relational Features (Zero Role Memorization):** Our model never uses bag-of-words n-grams or one-hot job titles as classifier features. Every feature measures **cross-document alignment** (`sem_doc_cos`, `sem_req_mean`, `sem_req_p25`, `tfidf_char_cos`, `skill_match_ratio`, `exp_gap`, `edu_gap`) — which transfers directly to unseen roles like Healthcare, Legal, or Robotics.
2. **Pretrained Subword & Dense Semantic Embeddings (`BAAI/bge-small-en-v1.5`):** Unseen skills and phrasing synonyms (e.g., `"Kubernetes"` <-> `"container orchestration"`, `"PyTorch"` <-> `"deep learning frameworks"`) align geometrically in 384-d embedding space, reinforced by character n-gram TF-IDF (`char_wb 3-5`) for spelling variants (`Node.js` vs `NodeJS`).
3. **Dynamic Unseen Term Extraction (`extract_dynamic_terms`):** Beyond our canonical multi-domain skill dictionary, `extractor.py` dynamically extracts capitalized acronyms, CamelCase tools, and hyphenated/dotted technical tokens from any unseen JD and checks exact normalized overlap in the resume (`dynamic_term_coverage`).

---

### 5. How would you monitor model performance and detect degradation after deployment?

1. **Input & Feature Drift Monitoring (Unsupervised, Real-Time):** Track Population Stability Index (PSI) / KS-tests on key relational inputs (`sem_doc_cos`, `skill_match_ratio`, `exp_resume_missing`, resume word length, PDF extraction empty-rate). A spike in `exp_resume_missing` or `0`-char PDF extractions signals upstream resume-formatting shifts or OCR/scanned PDF uploads.
2. **Prediction & Calibration Drift:** Track rolling distributions of `matching_score` and `Suitable / Partially Suitable / Unsuitable` rates. A sudden surge in `Suitable` rates without recruiter shortlists indicates keyword-stuffing adversarial behavior or domain shift.
3. **Delayed Ground-Truth & Human-in-the-Loop Feedback:** Log anonymized `(feature_snapshot, score, prediction)` and join with downstream recruiter actions (shortlist, interview pass, rejection reason). Trigger weekly Macro-F1 / QWK / Brier checks on sampled human-audited pairs and alert if Macro-F1 or QWK drops > `0.05` below baseline.
4. **Canary / Golden Regression Suite:** Maintain a versioned golden suite (including missing-info, keyword-stuffing, and hard-mismatch cases) run before every model/extractor update.

---

### 6. Three most significant limitations and how to address them (with experimental evidence)

1. **Noisy & Coarse Ground-Truth Labels Bound Ceiling Accuracy on `test_cold`:**
   * *Evidence:* EDA showed `Potential Fit` and `Good Fit` have near-identical lexical medians (`0.0645` vs `0.0659`) and manual audits (`test_row=675`, `test_row=586` equating QA with Senior Software Engineer) confirmed severe label noise. Consequently, even after upgrading to `2D CV Macro-F1 = 0.4687 / QWK = 0.3735`, Cold-Test Macro-F1 sits at `0.3658` post-guardrail (`M4` `0.3791`, `M2_Random_Forest` `0.4107`; `Unsuitable` F1 `0.4905` vs `Partially Suitable` `0.3842` vs `Suitable` `0.2229`) as stricter guardrails and hard negatives trade recall on noisy `Good Fit` rows for `-41%` fewer `Unsuitable -> Suitable` false positives (`83 -> 49`).
   * *Mitigation:* Curate a clean multi-annotator rubric dataset distinguishing *skill overlap* from *seniority/mandatory-criteria compliance* so confident-learning filtering can operate on higher-precision labels.
2. **Regex/Heuristic Extraction Misses Complex Context, Career-Pivot Intent & Scanned PDFs:**
   * *Evidence:* Heuristics can miss nuance in career-transition summaries or non-standard degree phrasing (`test_row=225` missing Bachelor's, `test_row=436` narrow 2-skill matching), and `extract_text_from_pdf` extracts text layers only (failing on image-only scanned PDFs).
   * *Mitigation:* Add summary target-role intent classification and optional local OCR (`rapidocr-onnxruntime`) fallback for scanned PDFs.
3. **Bi-Encoder Pooling Lacks Fine-Grained Token Cross-Attention Within Strict `1 GB` RAM Budgets:**
   * *Evidence:* Adding `strip_jd_boilerplate()` removed JD EEO/marketing dilution while keeping Streamlit + inference RSS at `594.9 MB`, yet bi-encoder + tabular models still yield `0.6165` Cold-Test ROC-AUC (`0.6897` CV) on subtle full-stack vs QA distinctions (`test_row=239`, `test_row=586`).
   * *Mitigation:* In higher-memory microservice deployments (`>= 2 GB` RAM), pair the bi-encoder retriever with a quantized ONNX Cross-Encoder second-stage reranker.
