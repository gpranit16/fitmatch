# CampusPe AI/ML Technical Assignment — Experiment & Verification Report

> **Living Engineering Report:** Every metric, chart, and test result below comes directly from reproducible executions of `analyze.py`, `train.py`, and `predict.py`.

---

## 1. Dataset Selection, Audit & Leakage-Free Split

### 1.1 Dataset Choice & Justification
* **Selected Dataset:** [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (Hugging Face).
* **Why This Dataset:**
  1. Contains **8,000 real, unstructured `(resume_text, job_description_text)` pairs** (`6,241` official train / `1,759` official test).
  2. Maps 1-to-1 to CampusPe's target suitability classes:
     * `No Fit` -> `Unsuitable`
     * `Potential Fit` -> `Partially Suitable`
     * `Good Fit` -> `Suitable`
  3. Unlike formula-generated datasets (e.g., `Saharsha11/job-resume-matching` whose numeric target scores are deterministic functions of sub-scores), raw unstructured resumes and JDs force genuine NLP parsing and matching.

### 1.2 Data Quality Audit & Cleaning (`analyze.py --eda`)
* **Null / Empty Texts:** `0` nulls, `0` empty resumes, `0` empty JDs.
* **Exact Duplicate & Label Conflict Audit:**
  * Unique resumes: **`643`**, Unique JDs: **`351`**, Unique exact `(resume, JD)` pairs: **`7,993`**.
  * Found `7` extra duplicate pair rows, including **`6` exact `(resume, JD)` pairs with conflicting labels** (e.g., labeled both `No Fit` and `Good Fit`).
  * **Fix:** Removed all `6` conflicting pairs completely and deduplicated remaining exact matches -> **`7,987` clean pairs**.
* **Known Dataset Limitations & Biases (Observed):**
  * **Anonymization / Template Artifacts:** `51.52%` of resumes contain `"City, State"` placeholders (`0.00%` in JDs) and `0.5%` contain `"Company Name"`.
  * **Coarse / Noisy Labels:** Inspection reveals seniority mismatches labeled `Good Fit` (e.g., bootcamp/QA profiles paired with Senior Software Engineer / Dev Manager JDs based on broad IT domain overlap).
  * **Severe Domain Skew:** `Software / IT` (`3,427` pairs, `26.5%` Good Fit) dominates `Sales / Marketing` (`143` pairs, `2.1%` Good Fit).

### 1.3 Official Split Leakage Proof & 2D Cold-Start Split
Using MD5 hashing on normalized texts across the official `train` (`6,241`) and `test` (`1,759`) partitions:
* **Official Test Resumes Already Seen in Train:** **`1,758 / 1,759` (`99.94%`)**
* **Official Test JDs Already Seen in Train:** `0 / 1,759` (`0.00%`)
* **True Cold-Start Pairs (Both Resume & JD Unseen):** **`1 / 1,759` (`0.06%`)**
* **Memorization Hazard:** **`132 / 643` (`20.5%`)** unique resumes and **`46 / 351` (`13.1%`)** unique JDs are `No Fit` **100% of the time**.

**Experimental Leakage Proof (`BoW TF-IDF + LogisticRegression`):**
| Evaluation Split | Accuracy | Macro-F1 | QWK | ROC-AUC (OVR) | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Official Split (`99.94%` Resume Leak)** | `0.4878` | `0.4617` | `0.2706` | `0.6449` | Inflated via resume memorization |
| **2D Cold-Start Split (`0%` Resume & JD Leak)** | `0.4519` | `0.3482` | `0.0786` | `0.5524` | **`-25%` Macro-F1, `-71%` QWK collapse** |

**Solution — Leakage-Free 70/30 2D Bipartite Block Split (Seed = 42):**
| Partition | Resume Pool | JD Pool | Rows | `No Fit` / `Potential Fit` / `Good Fit` | Purpose |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`train`** | `R_tr` (70%) | `J_tr` (70%) | **`3,515`** | `1,773` / `855` / `887` | Model training + 4-fold 2D group CV |
| **`test_cold`** | `R_te` (30%) | `J_te` (30%) | **`852`** | `423` / `222` / `207` | **Primary unbiased eval (0% resume & 0% JD overlap)** |
| **`diag_unseen_jd`** | `R_tr` (70%) | `J_te` (30%) | `1,664` | `813` / `425` / `426` | Diagnostic: unseen JDs on seen resumes |
| **`diag_unseen_resume`** | `R_te` (30%) | `J_tr` (70%) | `1,956` | `984` / `496` / `476` | Diagnostic: unseen resumes on seen JDs |

---

## 2. Exploratory Data Analysis (6 Statistical Findings)

1. **Bipartite Leakage & Per-Resume Skew (`reports/figures/01_leakage_and_label_skew.png`):** `99.94%` of official test pairs reuse train resumes and `132` resumes are `100%` `No Fit`, allowing text classifiers to memorize candidate IDs instead of job-fit signals.
2. **Balanced Ordinal Classes (`reports/figures/02_class_length_and_artifacts.png`):** `3,993` `No Fit` (`50.0%`), `1,998` `Potential Fit` (`25.0%`), `1,996` `Good Fit` (`25.0%`). Majority-class guessing yields `50.0%` accuracy (`0.222` Macro-F1, `0.0` QWK), proving Macro-F1 and QWK are necessary.
3. **Spurious JD Length Bias & Template Artifacts (`reports/figures/02_class_length_and_artifacts.png`):** Resume word count is flat across classes (`Kruskal p = 0.779`), whereas JD word count is higher in `Good Fit` (mean `406.0` vs `362.8–372.5`, `Kruskal p = 2.80e-12`, `Spearman rho = 0.0541`). Moreover, `51.52%` of resumes include `"City, State"` placeholders vs `0%` of JDs.
4. **Missing Explicit Requirements Are the Norm (`reports/figures/03_missing_info_rates.png`):** `62.76%` of resumes and `31.79%` of JDs omit explicit `"X years"` text; `38.64%` of resumes and `36.75%` of JDs omit degree mentions. Thus omitted fields must be flagged as **Missing Information**, not penalized as confirmed mismatches.
5. **Lexical TF-IDF Fails Between `Potential Fit` and `Good Fit` (`reports/figures/04_tfidf_overlap_signal.png`):** Train-fit TF-IDF cosine separates `No Fit` (median `0.0458`) overall (`Kruskal p = 1.26e-100`, `Spearman rho = 0.2337`), but `Potential Fit` (`0.0645`) and `Good Fit` (`0.0659`) nearly overlap — motivating semantic embeddings and structured experience/skill gap features.
6. **Domain Skew (`reports/figures/05_domain_and_coldstart_split.png`):** `Software / IT` (`3,427`, `26.5%` Good Fit) vs `Sales / Marketing` (`143`, `2.1%` Good Fit) requires domain-agnostic relational features rather than domain keyword memorization.

---

## 3. Preprocessing & Feature Engineering (`extractor.py`, `features.py`)

* **Leakage Prevention:** TF-IDF word `(1,2)` and char-wb `(3,5)` vectorizers are fit strictly inside each training fold (`train.py`). Pure JD-constant count columns (`jd_skills_count`, `mandatory_req_count`, `exp_jd_missing`, `edu_jd_missing`) were explicitly excluded after observing tree memorization on the `245` training JDs (cutting `M4` train-test gap from `0.280` to `0.171`).
* **21 Domain-Agnostic Relational Features:**
  * **Lexical (4):** `tfidf_word_cos`, `tfidf_char_cos` (captures `Node.js`/`NodeJS` variants), `token_jaccard`, `jd_token_coverage`.
  * **Multi-Chunk ONNX Semantic Alignment (`BAAI/bge-small-en-v1.5`, 5):** Overlapping 150-word resume chunks and requirement-level JD chunks yield `sem_doc_cos`, plus ColBERT-style MaxSim alignment (`sem_req_mean`, `sem_req_p25`, `sem_req_min`, `sem_req_max`) so context beyond 512 tokens is preserved.
  * **Structured Relational Gaps (12):** Canonical multi-domain skill overlap (`skill_match_ratio`, `matched_skills_count`, `missing_skills_count`), dynamic unseen term overlap (`dynamic_term_coverage` for acronyms/CamelCase tools), work-history & explicit experience (`exp_gap`, `exp_confirmed_deficit`, `exp_resume_missing`), qualification hierarchy (`edu_gap`, `edu_confirmed_deficit`, `edu_resume_missing`), `mandatory_req_coverage`, and `len_ratio_log`.
* **Missing Info vs Confirmed Mismatch & Generalized Extraction:**
  * `_isolate_work_text()` + dynamic `datetime.now()` + local `EDUCATION_CONTEXT_PAT` + future-year rejection (`y > current_year`) prevent academic degrees (`B.E. 2024–2028`) from inflating work experience (`0.3 yrs` on student internships vs false `4.0 yrs`), while supporting inclusive month spans and explicit month durations.
  * `extract_education(..., is_jd=True)` avoids non-degree false positives (`"Scrum Master"`), separates certifications from formal degrees, and resolves JD alternative clauses (`"Bachelor's or Master's"`, `"Master's or PhD"`) using minimum clause level.
  * `analyze_pair()` separates `Confirmed Mismatch` (e.g., resume states `1.5 yrs` vs JD `5+ yrs`, or `Bachelor's` vs `Master's`) from `Missing Information` (e.g., resume omits duration/degree).

---

## 4. Model Comparison, Selection & Calibration (`train.py`)

All models were trained and validated via **4-Fold 2D Disjoint Group CV** inside `train` (`3,515` rows) and evaluated once on strictly unseen `test_cold` (`852` rows, `0%` resume & `0%` JD overlap):

| Model | Feats | 2D CV Macro-F1 | 2D CV QWK | 2D CV ROC-AUC | Cold-Test Acc | Cold-Test Macro-F1 | Cold-Test QWK | Cold-Test Brier | Train-Test Acc Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline_TFIDF_Cosine`** | 1 | `0.3243` | `0.1398` | `0.6104` | `0.3662` | `0.3171` | `0.1116` | `0.6903` | `0.098` |
| **`M1_Lexical_Struct_LogReg`** | 16 | `0.4094` | `0.1979` | `0.6405` | `0.4002` | `0.3923` | `0.1470` | `0.6858` | `0.084` |
| **`M2_Lexical_Struct_XGB`** | 16 | `0.4445` | `0.2298` | `0.6452` | `0.4354` | `0.4272` | `0.1966` | `0.6399` | `0.154` |
| **`M3_Hybrid_Semantic_LogReg`** | 21 | `0.4439` | `0.2770` | `0.6457` | `0.4038` | `0.3904` | `0.1485` | `0.6785` | `0.113` |
| **`M4_Hybrid_Semantic_XGB_Reg`** | 21 | **`0.4678`** | `0.2898` | `0.6718` | **`0.4378`** | **`0.4291`** | **`0.2064`** | `0.6393` | `0.171` |
| **`M5_Hybrid_Calibrated_Ensemble`** *(Selected)* | 21 | `0.4543` | **`0.3297`** | **`0.6765`** | `0.3955` | `0.3858` | `0.1990` | **`0.5967`** | `0.114` |
| **`M5 + Consistency Guardrail`** *(Final `predict.py`)* | 21 | — | — | — | `0.4038` | `0.3926` | — | **`0.5967`** | **`0.105`** |

**Why `M5_Hybrid_Calibrated_Ensemble` + Consistency Guardrail Was Selected:**
* Selected strictly by 2D CV composite score (without peeking at `test_cold`): achieved the **best 2D CV QWK (`0.3297`)**, **best 2D CV ROC-AUC (`0.6765`)**, **lowest Log-Loss (`0.9778` CV / `1.0035` Cold-Test)**, **lowest Brier (`0.5766` CV / `0.5967` Cold-Test)**, and lower generalization gap (`0.105–0.114`) than uncalibrated `XGB_Reg` (`0.171`).
* Adding the transparent **Confirmed-Mismatch Consistency Guardrail** (capping `Suitable` predictions only when explicit `skill_match_ratio < 0.30` with `>=3` JD skills or `exp_confirmed_deficit >= 2.0` with `skill_match_ratio < 0.50`) improved Cold-Test Accuracy (`0.3955 -> 0.4038`) and Macro-F1 (`0.3858 -> 0.3926`) without penalizing missing information.

**Score Definition (`0–100`):**
1. Raw expected suitability utility from calibrated probabilities: `raw = 100 * (0.5 * P(Partially Suitable) + 1.0 * P(Suitable))`.
2. Monotonic piecewise-linear normalization maps CV-tuned thresholds `(30.0, 44.0)` to intuitive `(40.0, 70.0)` boundaries (`<40` `Unsuitable`, `40–69.9` `Partially Suitable`, `70–100` `Suitable`), preserving exact Spearman rank order.

---

## 5. Error Analysis, Category Slices & Contract Verification (`analyze.py --eval`)

### 5.1 Cold-Test Category Performance & Top Permutation Importances (`reports/figures/07_confusion_and_importance.png`)
* **Top Permutation Importances (Macro-F1 drop on `test_cold`):** `mandatory_req_coverage` (`0.0085`), `exp_gap` (`0.0066`), `missing_skills_count` (`0.0064`), `sem_req_mean` (`0.0062`), `edu_gap` (`0.0050`), `sem_req_max` (`0.0045`).
* **Domain Breakdown (`test_cold`, `n=852`):**
  * `Data / AI` (`165`): Acc `0.4242`, Macro-F1 `0.4224`
  * `Software / IT` (`353`): Acc `0.3909`, Macro-F1 `0.3661`
  * `Other` (`161`): Acc `0.3727`, Macro-F1 `0.3732`
  * `Finance / Accounting` (`114`): Acc `0.4211`, Macro-F1 `0.4122`
  * `Enterprise / PM` (`59`): Acc `0.4746`, Macro-F1 `0.3475`

### 5.2 Error Analysis (6 Challenging Cases from `test_cold`)
1. **`test_row=262` (`Other`) — True: `Unsuitable`, Pred: `Suitable` (`80.9`):** C#/.NET/SQL QA Engineer (`7.0 yrs`) matched `7/16` canonical skills against a generic multi-domain JD (`"Apply Now..."` boilerplate + missing `aws`, `azure`, `devops`, `accounting`), showing generic SDLC/SQL hits can inflate partial-stack scores. *Fix:* Weight mandatory role-specific skills higher than generic boilerplate overlap.
2. **`test_row=675` (`Software / IT`) — True: `Suitable`, Pred: `Unsuitable` (`22.9`):** Resume is an Administrative Records Clerk transitioning to Teacher Assistant (`5.6 yrs`), paired with a `10+ yr Salesforce Vlocity Architect` JD. Model correctly identified `0` matched skills and `-4.4 yr` deficit; this reflects **ground-truth label noise** in the public dataset.
3. **`test_row=281` (`Software / IT`) — True: `Unsuitable`, Pred: `Partially Suitable` (`69.7`):** Master's CS software engineer (`5.0+ yrs`, reporting/dashboards) vs Senior Full-Stack Engineer (`C#/.NET/Azure/Docker/AWS`). Model detected `0` matched skills, yet semantic similarity + `exp_gap = 0.0` pushed the score just under the `70.0` cutoff. *Fix:* Extend confirmed-mismatch penalty when `matched_skills == 0` and `jd_skills >= 4`.
4. **`test_row=469` (`Enterprise / PM`) — True: `Partially Suitable`, Pred: `Unsuitable` (`25.7`):** Dataset text corruption replaced `"ca"` substrings inside `"Dedicated Healthcare"` with `"100 Montgomery St. 10th Floor"` (`"Dedi100 Montgomery St...ted Health"`), breaking both tokenization and semantic embeddings. *Fix:* Normalize/clean corrupted address injection patterns during dataset cleaning.
5. **`test_row=403` (`Finance / Accounting`) — True: `Partially Suitable`, Pred: `Suitable` (`83.6`):** Candidate matched `accounting`, `audit`, `excel` and `18.1 >= 8.0` yrs, even though summary stated *"seeking HR position"* and missed `gaap`/`financial reporting` + Bachelor's degree. *Fix:* Add candidate target-role intent vs JD title alignment feature.
6. **`test_row=534` (`Software / IT`) — True: `Suitable`, Pred: `Partially Suitable` (`40.2`):** Senior IT developer (`11.7 yrs`) paired with Rightware automotive UI software JD (`Kanzi` specialized C++ tooling); missing explicit canonical tags and unstated Bachelor's lowered score. *Fix:* Strip company marketing intro and boost dynamic specialized tool (`Kanzi`) weight.

### 5.3 Verified `predict(resume, job_description)` Contract, Latency & RAM Tests
| Scenario | Score | Suitability | Confirmed Mismatches | Missing Info | Latency | JSON OK |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **`1_strong_match_pdf`** (PyMuPDF PDF extraction) | `84.3` | `Suitable` | None | None | `923.9 ms` (cold embedder) | Yes |
| **`2_partial_match`** (1.5 yr Jr vs 5+ yr Sr ML) | `65.7` | `Partially Suitable` | Exp deficit (`1.5 vs 5.0`), Degree, 5 missing skills | None | `35.8 ms` | Yes |
| **`3_clear_mismatch`** (Sales vs Sr Java) | `30.9` | `Unsuitable` | Degree, 5 missing skills | None | `40.3 ms` | Yes |
| **`4_missing_info_not_mismatch`** (Omitted yrs/degree) | `84.3` | `Suitable` | None | Exp yrs & Bachelor's unstated | `41.8 ms` | Yes |
| **`5_empty_guardrail`** (`"hi"`) | `0.0` | `Unsuitable` | Insufficient content (`<5` words) | None | `0.0 ms` | Yes |

* **Median Warm Latency:** **`41.0 ms`** per pair.
* **Model Bundle Size:** **`0.70 MB`** (`artifacts/matcher_bundle.joblib`).
* **Standalone Inference RSS Memory:** **`~580 MB`** (and `596.6 MB` including Streamlit runtime — comfortably within Streamlit Cloud's `1 GB` free tier).
