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
   * **Parser / Data Corruption Failure:** Inspect extracted fields (`matched_skills`, `experience_assessment`, `qualification_assessment`). E.g., in `test_row=469`, dataset address-injection corruption (`"Dedicated Healthcare"` mangled into `"Dedi100 Montgomery St. 10th Floorted Health"`) broke tokenization and embeddings.
   * **Feature/Representation Blindness:** In `test_row=403`, candidate met accounting skills/years (`18.1 >= 8.0`) so model predicted `Suitable (83.6)`, missing the career-pivot intent (*"seeking HR position"*) in the summary. In `test_row=281`, high overall semantic similarity masked `0` canonical matched skills.
   * **Ground-Truth Label Noise:** In `test_row=675` (labeled `Good Fit` in raw data), an *"Administrative Records Clerk transitioning into Teacher Assistant"* was paired against a *"10+ yr Salesforce Vlocity Architect"* JD. Model predicted `Unsuitable (22.9)` — the prediction was logically sound, while the dataset label was noisy.
3. **Feature Attribution (`Permutation Importance` / `SHAP`):** Verify which features drove predictions (`mandatory_req_coverage`, `exp_gap`, `missing_skills_count`, `sem_req_mean`, `edu_gap` led our cold-start test).

---

### 3. How would you improve performance without collecting additional data?

1. **Eliminate Spurious / Leakage-Prone Features:** Dropping JD-constant count features (`jd_skills_count`, `mandatory_req_count`, `exp_jd_missing`, `edu_jd_missing`) and increasing XGBoost regularization (`max_depth=3, min_child_weight=15, reg_lambda=8.0`) helped keep `M4` and `M5` generalizations grounded on relational alignment rather than JD memorization.
2. **Better Signal Extraction & Boilerplate Filtering (Error-Driven):** Section-aware work isolation + future-year rejection fixed degree date ranges (`2024–2028`) being counted as work experience; next steps include stripping "About Us" / EEO boilerplate paragraphs from JDs and adding target-role intent vs JD-title similarity (addressing `test_row=403`).
3. **Probability Calibration & Threshold Tuning:** Ensembling calibrated `LogisticRegression` + `XGBoost` (`M5`) achieved our lowest Brier score (`0.5967` vs `0.6903` baseline) and highest CV QWK (`0.3297`). Optimizing ordinal thresholds `(30.0, 44.0)` on out-of-fold 2D CV improved calibration without extra labels.
4. **Confirmed-Mismatch Consistency Guardrail:** Adding a lightweight consistency rule for severe confirmed skill/experience deficits boosted Cold-Test Accuracy (`0.3955 -> 0.4038`) and Macro-F1 (`0.3858 -> 0.3926`) while enforcing logical consistency on unseen real-world resumes.
5. **Contrastive / Hard-Negative Training Pairs (Controlled):** Pairing existing mismatched resumes and JDs or perturbing explicit experience/skills on clean pairs can sharpen seniority sensitivity without external labeling.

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

1. **Noisy & Coarse Ground-Truth Labels Limit Ceiling Separation Between `Potential Fit` and `Good Fit`:**
   * *Evidence:* EDA showed `Potential Fit` and `Good Fit` have near-identical lexical medians (`0.0645` vs `0.0659`) and manual audits (`test_row=675`, `test_row=469` text corruption) revealed label noise and artifacts. Consequently, Cold-Test Macro-F1 plateaus around `0.39–0.43` (`M5` + guardrail `0.3926`, `M4` `0.4291`; `Unsuitable` F1 = `0.500` vs `Partially Suitable` `0.359` and `Suitable` `0.319`).
   * *Mitigation:* Curate a clean multi-annotator rubric dataset distinguishing *skill overlap* from *seniority/mandatory-criteria compliance*, or use confident-learning (Cleanlab) to filter noisy training labels.
2. **Regex/Heuristic Extraction Misses Complex Context, Career-Pivot Intent & Scanned PDFs:**
   * *Evidence:* In `test_row=403`, regex saw `accounting/audit/excel` and `18.1 yrs` and missed *"seeking HR position"*. Also `extract_text_from_pdf` extracts text layers only (fails on image-only scanned PDFs).
   * *Mitigation:* Add summary target-role intent classification and optional local OCR (`rapidocr-onnxruntime`) fallback for scanned PDFs.
3. **Bi-Encoder Pooling Dilutes Boilerplate & Lacks Fine-Grained Token Cross-Attention:**
   * *Evidence:* `test_row=262` and `test_row=534` suffered from marketing/apply-now JD boilerplate diluting `sem_doc_cos`, and `M5` cold-start ROC-AUC (`0.6317`) leaves headroom against fine-grained token-level matching.
   * *Mitigation:* Filter EEO/"About Us" JD sections before embedding and distill a lightweight ONNX Cross-Encoder reranker on clean pairs (keeping CPU latency `< 150 ms`).
