# FitMatch — Candidate–Job Suitability Evaluation System

**Live Demo App:** https://fitmatch-campuspe.streamlit.app  
**Source Repository:** https://github.com/gpranit16/fitmatch

An end-to-end, reproducible Machine Learning system that evaluates candidate–job suitability from unstructured **Resume** and **Job Description (JD)** text, combining quantized ONNX semantic embeddings (`BAAI/bge-small-en-v1.5`), lexical TF-IDF alignment, and structured skill/experience/qualification gap modeling.

---

## Key Highlights & Architecture

* **Leakage-Free Engineering:** Audited [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (`8,000` pairs -> `7,987` deduplicated) and uncovered **`99.94%` (`1,758/1,759`) resume overlap leakage** in the official split. Built a strict **70/30 2D Bipartite Block Split** (`train = 3,515`, `test_cold = 852` with `0%` resume & `0%` JD overlap) plus 4-fold 2D group CV.
* **Domain-Agnostic Relational Features (`25` features):** Combines boilerplate-stripped multi-chunk ONNX semantic similarity (`sem_doc_cos`, requirement-level MaxSim `sem_req_mean/p25/min/max`), lexical TF-IDF word & char n-grams + `idf_jd_coverage`, canonical + core JD role skills (`core_skill_match_ratio`), dynamic unseen technical terms, explicit experience/education gaps, and document authenticity signals (`action_verb_density`, `resume_structure_score`).
* **Genuine ML + Monotonic & Adversarial Robustness (`M4_Soft_Voting_Ensemble`):** Compares 5 pipelines (`M0` Baseline TF-IDF Cosine, `M1` Logistic Regression, `M2` Random Forest, `M3` Monotonic XGBoost, `M4` Soft-Voting Ensemble) trained with 2D-CV OOF label-noise down-weighting (`0.35x`) and train-only hard-negative augmentation, paired with OOD & Confirmed-Mismatch Consistency Guardrails (`2D CV QWK 0.3735`, `ROC-AUC 0.6897`, `20/21` real-PDF & adversarial stress checks).
* **Missing Information vs Confirmed Mismatch:** Explicitly distinguishes unstated fields (e.g., resume omits duration/degree) from confirmed contradictions (`1.5 yrs` vs `5+ yrs`, `Bachelor's` vs `Master's`).
* **Zero Paid APIs & Lightweight Deployment:** Runs locally or on Streamlit Community Cloud using `fastembed` ONNX (`594.9 MB` total Streamlit RSS, `68.1 ms` warm prediction latency, `0.52 MB` model bundle, zero PyTorch runtime dependency).

---

## Repository Structure

| File | Responsibility |
| :--- | :--- |
| [`predict.py`](predict.py) | Mandatory callable `predict(resume, job_description)` returning a JSON-serializable dictionary |
| [`app.py`](app.py) | Streamlit UI supporting PDF resume upload (`PyMuPDF`/`pypdf`) or plain text + JD input |
| [`extractor.py`](extractor.py) | PDF extraction, JD boilerplate stripping, multi-domain/core/unseen skill matching, authenticity signals, years/degree/requirement parsing |
| [`features.py`](features.py) | Leakage-free TF-IDF + IDF coverage + multi-chunk ONNX semantic + structured relational feature builder (`25` features) |
| [`train.py`](train.py) | Leakage proof, OOF noise weighting, hard-negative augmentation, 4-fold 2D group CV across 5 models, threshold tuning, saves `artifacts/matcher_bundle.joblib` |
| [`analyze.py`](analyze.py) | Reproducible EDA (`--eda`) and error analysis / contract tests (`--eval`) |
| [`reports/REPORT.md`](reports/REPORT.md) | Complete methodology, 6 EDA findings, Before-vs-After model comparison, 6 error analysis cases & `136-pair` stress results |
| [`CRITICAL_THINKING.md`](CRITICAL_THINKING.md) | Evidence-backed answers to all 6 Section-4 questions |
| [`Dockerfile`](Dockerfile) | Ready-to-run non-root Hugging Face Spaces container (`port 7860`) |

---

## Quick Start (Local Setup & UI)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch Streamlit UI
streamlit run app.py
```

### Reproducing Training & Analysis from Scratch
Pre-trained weights (`artifacts/matcher_bundle.joblib`, `0.52 MB`) are included for instant inference. To reproduce all datasets, plots, and model training from scratch:
```bash
pip install -r requirements-dev.txt
python analyze.py --eda
python train.py
python analyze.py --eval
```

---

## Python API (`predict(resume, job_description)`)

```python
from predict import predict

result = predict(
    resume="Python ML Engineer with 4 years experience in scikit-learn, SQL, Docker, AWS. B.Tech in CS.",
    job_description="Looking for ML Engineer with 3+ years experience in Python, scikit-learn, Docker, AWS. Bachelor's required."
)
```

### Matching Score Meaning (`0–100`)
1. The soft-voting ensemble outputs ordinal probabilities `[P(Unsuitable), P(Partially Suitable), P(Suitable)]`.
2. Expected utility score: `raw_score = 100 * (0.5 * P(Partially Suitable) + 1.0 * P(Suitable))`.
3. **OOD & Consistency Guardrails (`predict.py`):** Rejects unstructured keyword-stuffing / non-resume documents (`ood_low_resume_structure`) and caps explicit severe skill, core-skill (`<0.45`), or confirmed experience deficits (`>=2.0 yrs` with `<0.55` skills) below `Suitable` (`confirmed_core_or_exp_gap`).
4. Monotonic piecewise-linear normalization maps the CV-tuned cutoffs `(27.0, 46.0)` onto standard thresholds:
   * **`70.0 – 100.0`** -> `Suitable`
   * **`40.0 – 69.9`** -> `Partially Suitable`
   * **`0.0 – 39.9`** -> `Unsuitable`

---

## Assumptions, Limitations & AI Usage Disclosure

### Key Assumptions
* Resume PDFs contain extractable text layers (standard digital PDFs rather than scanned images).
* Work experience durations without explicit summary counts are estimated strictly from work-history date intervals (isolating `Experience` from `Education`, filtering academic context, and rejecting future graduation years).
* `cnamuangtoun/resume-job-description-fit` (`No Fit`, `Potential Fit`, `Good Fit`) maps ordinally to CampusPe's (`Unsuitable`, `Partially Suitable`, `Suitable`).

### Limitations
1. **Noisy Training Labels:** Raw dataset labels exhibit seniority/domain noise between `Potential Fit` and `Good Fit`, bounding cold-start Macro-F1 (`0.3658` post-guardrail / `0.3791` raw `M4` / `0.4107` `RandomForest` vs `0.4687` 2D CV Macro-F1 and `0.6897` CV ROC-AUC) while stricter guardrails trade recall on noisy `Good Fit` labels for `-41%` fewer `Unsuitable -> Suitable` false positives.
2. **Heuristic Field Parsing:** Complex career-pivot narratives or non-standard degree formats can still challenge regex extraction.
3. **Single-Stage Bi-Encoder Within 1 GB RAM:** Avoiding a 2nd Cross-Encoder keeps Streamlit Cloud RSS at `594.9 MB`, trading off heavy token-level cross-attention.

*(Detailed experimental evidence and mitigations are documented in [`CRITICAL_THINKING.md`](CRITICAL_THINKING.md) and [`reports/REPORT.md`](reports/REPORT.md).)*

### AI Usage Disclosure
AI coding assistance was used to accelerate boilerplate scripting, EDA plotting code, and documentation formatting. All dataset auditing, leakage detection (`99.94%` official split overlap), 2D block CV design, feature ablation, model selection, guardrail verification, and error analysis were independently executed and verified via reproducible local scripts (`analyze.py`, `train.py`) whose exact outputs are stored in `reports/`.
