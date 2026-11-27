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

* **Leakage Prevention & Boilerplate Stripping:** Both `fit()` and `transform()` first remove JD marketing/EEO boilerplate (`strip_jd_boilerplate()` via `BOILERPLATE_MARKERS`) and hash raw JD text (`_text_hash(j_raw)`) for embedding caches. TF-IDF word `(1,2)` and char-wb `(3,5)` vectorizers are fit strictly inside each training fold (`train.py`). Pure JD-constant count columns (`5` JD-constant fields inside `features.py`) are explicitly excluded so trees cannot memorize the `245` training JDs.
* **25 Domain-Agnostic Relational Features:**
  * **Lexical (5):** `tfidf_word_cos`, `tfidf_char_cos` (captures `Node.js`/`NodeJS` variants), `token_jaccard`, `jd_token_coverage`, and `idf_jd_coverage` (weights rare technical JD terms higher than generic filler words).
  * **Multi-Chunk ONNX Semantic Alignment (`BAAI/bge-small-en-v1.5`, 5):** Overlapping 150-word resume chunks and requirement-level JD chunks yield `sem_doc_cos`, plus ColBERT-style MaxSim alignment (`sem_req_mean`, `sem_req_p25`, `sem_req_min`, `sem_req_max`) so context beyond 512 tokens is preserved.
  * **Structured Relational Gaps & Authenticity Signals (15):** Canonical multi-domain skill overlap (`skill_match_ratio`, `matched_skills_count`, `missing_skills_count`), core JD role-skill overlap (`core_skill_match_ratio` via `extract_core_jd_skills()`), dynamic unseen term overlap (`dynamic_term_coverage` for acronyms/CamelCase tools), work-history & explicit experience (`exp_gap`, `exp_confirmed_deficit`, `exp_resume_missing`), qualification hierarchy (`edu_gap`, `edu_confirmed_deficit`, `edu_resume_missing`), `mandatory_req_coverage`, `len_ratio_log`, and document authenticity features (`action_verb_density`, `resume_structure_score` via `compute_authenticity_signals()`).
* **Missing Info vs Confirmed Mismatch & Generalized Extraction:**
  * `_isolate_work_text()` + dynamic `datetime.now()` + local `EDUCATION_CONTEXT_PAT` + future-year rejection (`y > current_year`) prevent academic degrees (`B.E. 2024–2028`) from inflating work experience (`0.3 yrs` on student internships vs false `4.0 yrs`), while supporting inclusive month spans and explicit month durations.
  * `extract_education(..., is_jd=True)` avoids non-degree false positives (`"Scrum Master"`), separates certifications from formal degrees, and resolves JD alternative clauses (`"Bachelor's or Master's"`, `"Master's or PhD"`) using minimum clause level.
  * `analyze_pair()` separates `Confirmed Mismatch` (e.g., resume states `1.5 yrs` vs JD `5+ yrs`, or `Bachelor's` vs `Master's`) from `Missing Information` (e.g., resume omits duration/degree).

---

## 4. Model Comparison, Selection & Robustness Upgrades (`train.py`)

All models were trained and validated via **4-Fold 2D Disjoint Group CV** inside `train` (`3,515` rows) and evaluated once on strictly unseen `test_cold` (`852` rows, `0%` resume & `0%` JD overlap). During training, `train.py` applies:
1. **2D-CV OOF Label-Noise Down-Weighting (`compute_oof_noise_weights`):** Clean samples receive weight `1.0`, while clear out-of-fold contradictions in noisy public labels are down-weighted (`0.35x`).
2. **Train-Only Hard-Negative Augmentation (`augment_hard_negatives`):** Synthesizes adversarial keyword-spam resumes, OOD prose snippets, core-stack drop profiles, and concise missing-info profiles strictly inside training folds (never in validation or `test_cold`).
3. **Domain-Agnostic Monotonic Constraints (`MONOTONE_MAP`):** Regularized `M3_Monotonic_XGBoost` enforces non-decreasing fit with positive skill/experience/authenticity signals and non-increasing fit with deficits/missingness.

| Model | Feats | 2D CV Macro-F1 | 2D CV QWK | 2D CV ROC-AUC | Cold-Test Acc | Cold-Test Macro-F1 | Cold-Test QWK | Cold-Test Brier | Train-Test Acc Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline_TFIDF_Cosine`** | 1 | `0.3297` | `0.1551` | `0.6221` | `0.3580` | `0.3121` | `0.0977` | `0.6943` | `0.116` |
| **`M1_Logistic_Regression`** | 25 | `0.4481` | `0.3056` | `0.6666` | `0.4085` | `0.3866` | `0.1082` | `0.7011` | `0.112` |
| **`M2_Random_Forest`** | 25 | `0.4611` | `0.3012` | `0.6859` | **`0.4249`** | **`0.4107`** | `0.1496` | `0.6465` | `0.229` |
| **`M3_Monotonic_XGBoost`** | 25 | `0.4529` | `0.3606` | `0.6894` | `0.3838` | `0.3680` | **`0.2019`** | **`0.6099`** | `0.148` |
| **`M4_Soft_Voting_Ensemble`** *(Selected)* | 25 | **`0.4687`** | **`0.3735`** | **`0.6897`** | `0.3897` | `0.3791` | `0.1837` | `0.6160` | `0.131` |
| **`M4 + Consistency & OOD Guardrail`** *(Final `predict.py`)* | 25 | — | — | — | `0.3944` | `0.3658` | — | `0.6160` | — |

**Why `M4_Soft_Voting_Ensemble` + Guardrail Was Selected (and Before-vs-After Impact):**
* Selected strictly by 2D CV composite score (without peeking at `test_cold`): **`M4_Soft_Voting_Ensemble` achieved the highest 2D CV Macro-F1 (`0.4687`), highest 2D CV QWK (`0.3735`), and highest 2D CV ROC-AUC (`0.6897`)**, improving over the previous `M5_Hybrid_Calibrated_Ensemble` across every CV metric (`Macro-F1 0.4543 -> 0.4687`, `QWK 0.3297 -> 0.3735`, `ROC-AUC 0.6765 -> 0.6897`, `Log-Loss 0.9778 -> 0.9689`, `Brier 0.5766 -> 0.5714`), while keeping the bundle compact (`0.52 MB`).
* On strictly unseen `test_cold`, **`Unsuitable -> Suitable` severe false positives dropped by `41%` (`83 -> 49`, matrix `[[167, 207, 49], [44, 131, 47], [47, 122, 38]]`)** and unseen-resume diagnostic QWK reached `0.3104` (`diag_unseen_resume Acc 0.4387`).
* **Honest Metric Trade-Off:** Because CV-tuned thresholds `(27.0, 46.0)`, monotonic constraints, hard-negative augmentation, and stricter guardrails prioritize rejecting mismatched/keyword-stuffed resumes (`Unsuitable` precision `0.6473`), `Suitable` predictions on noisy `cnamuangtoun` `Good Fit` rows became more conservative (`Suitable` recall `0.1836`, F1 `0.2229`), shifting post-guardrail `test_cold` raw Macro-F1 (`0.3926 -> 0.3658`) even as real-world & adversarial sanity pass rate jumped (`15/18 -> 20/21`).

**Score Definition (`0–100`) & Dual Guardrail (`predict.py`):**
1. Raw expected suitability utility from ensemble probabilities: `raw = 100 * (0.5 * P(Partially Suitable) + 1.0 * P(Suitable))`.
2. **OOD Authenticity Gate (`ood_low_resume_structure`) & Core/Experience Guardrail (`confirmed_core_or_exp_gap`):** Rejects synthetic keyword stuffing / low-structure non-resumes into `Unsuitable`, and caps severe core-skill (`<0.45`) or confirmed experience (`>=2.0 yr` deficit with `<0.55` skills) gaps below `Suitable`.
3. Monotonic piecewise-linear normalization maps CV-tuned thresholds `(27.0, 46.0)` onto `(40.0, 70.0)` boundaries (`<40` `Unsuitable`, `40–69.9` `Partially Suitable`, `70–100` `Suitable`).

---

## 5. Error Analysis, Category Slices & Verification (`analyze.py --eval` & Stress Suite)

### 5.1 Cold-Test Category Performance, Class Breakdown & Importances (`reports/figures/07_confusion_and_importance.png`)
* **Top Permutation Importances (on `test_cold`):** `sem_req_mean` (`0.0209`), `sem_req_max` (`0.0159`), `exp_gap` (`0.0133`), `core_skill_match_ratio` (`0.0103`), `exp_confirmed_deficit` (`0.0096`), `dynamic_term_coverage` (`0.0083`), `action_verb_density` (`0.0080`), `edu_resume_missing` (`0.0078`).
* **Post-Guardrail Class F1 (`test_cold`, `n=852`):** `Unsuitable` F1 `0.4905` (prec `0.6473`, rec `0.3948`, support `423`), `Partially Suitable` F1 `0.3842` (prec `0.2848`, rec `0.5901`, support `222`), `Suitable` F1 `0.2229` (prec `0.2836`, rec `0.1836`, support `207`), Weighted-F1 `0.3977`.
* **Domain Breakdown (`test_cold`, `n=852`):**
  * `Data / AI` (`165`): Acc `0.3758`, Macro-F1 `0.3660`
  * `Software / IT` (`353`): Acc `0.3966`, Macro-F1 `0.3604`
  * `Other` (`161`): Acc `0.3230`, Macro-F1 `0.3104`
  * `Finance / Accounting` (`114`): Acc `0.4649`, Macro-F1 `0.4293`
  * `Enterprise / PM` (`59`): Acc `0.4915`, Macro-F1 `0.3639`

### 5.2 Error Analysis (6 Challenging Cases from `test_cold`)
1. **`test_row=225` (`Other`) — True: `Unsuitable`, Pred: `Suitable` (`85.0`):** Resume matched `4/4` accounting skills with `7.1` vs `8.0+ yrs` experience, while missing only a stated Bachelor's degree. *Takeaway:* Moderate year shortfalls (`<1 yr`) when core skills match 100% can still overestimate borderline rejections.
2. **`test_row=675` (`Software / IT`) — True: `Suitable`, Pred: `Unsuitable` (`8.8`):** Resume is an Administrative Records Clerk transitioning to Teacher Assistant (`5.6 yrs`), paired with a `10+ yr Salesforce Vlocity Architect` JD. Model correctly identified `0` matched skills and `-4.4 yr` deficit; this reflects **ground-truth label noise** in the public dataset.
3. **`test_row=239` (`Software / IT`) — True: `Unsuitable`, Pred: `Partially Suitable` (`69.7`):** Candidate had `5.0 >= 5.0 yrs` experience and broad semantic alignment against a Senior backend/cloud JD while matching `0/6` required skills (`aws`, `data modeling`, `docker`, `java`, `kubernetes`, `leadership`). *Takeaway:* Seniority match without canonical skill hits landed right below the `70.0` `Suitable` cutoff (`69.7`), though ideally such `0/6` hard-skill gaps should drop further into `Unsuitable`.
4. **`test_row=436` (`Finance / Accounting`) — True: `Partially Suitable`, Pred: `Unsuitable` (`13.7`):** Matched `0/2` explicit skills (`cpa`, `tax`) with experience missing. *Takeaway:* Narrow 2-skill JDs without explicit overlap heavily penalize borderline finance fits.
5. **`test_row=417` (`Finance / Accounting`) — True: `Partially Suitable`, Pred: `Suitable` (`86.8`):** Resume matched `accounting`, `financial reporting`, `gaap` and `7.1 >= 5.0 yrs` experience against a boilerplate-prefaced accounting JD, causing `Suitable` prediction on a `Potential Fit` row.
6. **`test_row=586` (`Software / IT`) — True: `Suitable`, Pred: `Partially Suitable` (`40.3`):** QA Manual/Automation tester (`5+ yrs`) paired with a Senior Software Engineer JD (`Java`, `Docker`, `Data Modeling`) matched `2/8` skills. Model prudently flagged the backend stack gap (`40.3`), illustrating public-dataset labeling that equates QA and Software Engineering roles.

### 5.3 Verified `predict(resume, job_description)` Contract, Latency & RAM Tests
| Scenario | Score | Suitability | Confirmed Mismatches | Missing Info | Latency | JSON OK |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **`1_strong_match_pdf`** (PyMuPDF PDF extraction, `154` chars) | `87.3` | `Suitable` | None | None | `1230.8 ms` (cold embedder) | Yes |
| **`2_partial_match`** (1.5 yr Jr vs 5+ yr Sr ML) | `68.6` | `Partially Suitable` | Exp deficit (`1.5 vs 5.0`), Degree (`Bachelor's vs Master's`), 5 missing skills | None | `48.0 ms` | Yes |
| **`3_clear_mismatch`** (Sales vs Sr Java) | `14.1` | `Unsuitable` | Evaluated via `predict` contract | Evaluated via `predict` contract | `67.8 ms` | Yes |
| **`4_missing_info_not_mismatch`** (Omitted yrs/degree) | `97.4` | `Suitable` | None | Exp yrs (`3.0+`) & Bachelor's unstated | `68.4 ms` | Yes |
| **`5_empty_guardrail`** (`"hi"`) | `0.0` | `Unsuitable` | Insufficient content | None | `0.1 ms` | Yes |

### 5.4 Independent Real-World PDF & Adversarial Stress Matrix (`136` Pairs, `20/21` Sanity Passed)
Stress-tested `17` documents (`12` real PDFs from `Downloads` + `5` adversarial/synthetic edge profiles) across `8` diverse JDs (`53.9s` total runtime; Streamlit + inference RSS **`594.9 MB`**, standalone `train.py` RSS **`344.5 MB`**, `AppTest` UI verified at `82.2 / Suitable`):
* **Adversarial Keyword Spam & Non-Resume OOD Documents Rejected `100%` (`0.0–35.6 Unsuitable`):**
  * `ADV_Keyword_Spam`: `1.1–35.6` (`Unsuitable` across all `8` JDs via `ood_low_resume_structure`) — previously falsely scored `70.4–81.3 Suitable`.
  * `OOD_Assignment_Spec` (`3.3–21.7`), `OOD_Python_Book` (`3.6–24.3`), `OOD_HarryPotter_Novel` (`1.3–1.6`), `OOD_Project_Report` (`2.2–3.4`): all rejected natively as `Unsuitable`.
  * Sparse 43-word draft `R_My_Resume_Old`: `2.6–30.0` (`Unsuitable` across all `8` JDs).
* **Cross-Seniority & Domain Precision:**
  * `R_Missing_Info_Backend`: `91.7 Suitable` on `JD_GenAI_RAG` vs `35.6 Unsuitable` on `JD_Sr_Java_5yr` (previously `80.0 Suitable`).
  * `R_Sr_Java_Arch_7yr`: `77.3 Suitable` on `JD_Sr_Java_5yr` vs `66.8 Partially Suitable` on `JD_Sr_MLOps_5yr` (previously `80.8 Suitable`).
  * `R_Sr_CA_Audit_8yr`: `78.9 Suitable` on `JD_Sr_Accountant_8yr` (`5.7–27.2 Unsuitable` elsewhere); `R_ICU_Nurse_5yr`: `72.8 Suitable` on `JD_ICU_Nurse_3yr` (`5.7–17.7 Unsuitable` elsewhere).
  * Student intern resumes (`R_Pranit_DS_ML` `73.6 Suitable` on `JD_AIML_Intern`; `R_Pranit_FullStack` `70.8 Suitable` & `R_Pranit_ATS` `70.2 Suitable` on `JD_FullStack_Intern`).
  * **1 Conservative Sanity Fail (`20/21`):** `(R_Pranit_AI_Agentic, JD_GenAI_RAG)` scored `56.2 Partially Suitable` instead of `>=70` because the resume lists `0.2 yrs` internship experience and lacks `aws`/`docker` against the JD (`7/8` skills matched).

* **Median Warm Latency:** **`68.1 ms`** per pair.
* **Model Bundle Size:** **`0.52 MB`** (`artifacts/matcher_bundle.joblib`).
* **Verified Peak RSS Memory:** **`344.5 MB`** training / **`594.9 MB`** full Streamlit + inference runtime (comfortably within Streamlit Cloud's `1 GB` limit).
