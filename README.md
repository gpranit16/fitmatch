# FitMatch — Candidate–Job Suitability Evaluation System

**Live Demo App:** https://fitmatch-campuspe.streamlit.app  
**Source Repository:** https://github.com/gpranit16/fitmatch

An end-to-end, reproducible Machine Learning system that evaluates candidate–job suitability from unstructured **Resume** and **Job Description (JD)** text, combining quantized ONNX semantic embeddings (`BAAI/bge-small-en-v1.5`), lexical TF-IDF alignment, and structured skill/experience/qualification gap modeling.

---

## Key Highlights & Architecture

* **Leakage-Free Engineering:** Audited [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (`8,000` pairs -> `7,987` deduplicated) and uncovered **`99.94%` (`1,758/1,759`) resume overlap leakage** in the official split. Built a strict **70/30 2D Bipartite Block Split** (`train = 3,515`, `test_cold = 852` with `0%` resume & `0%` JD overlap) plus 4-fold 2D group CV.
* **Domain-Agnostic Relational Features (`21` features):** Combines multi-chunk ONNX semantic similarity (`sem_doc_cos`, requirement-level MaxSim `sem_req_mean/p25/min/max`), lexical TF-IDF word & char n-grams, canonical multi-domain skills, dynamic unseen technical term overlap, and explicit experience/education gaps.
* **Genuine ML + Calibration (`M5_Hybrid_Calibrated_Ensemble`):** Compares 6 progressive pipelines (Baseline TF-IDF Cosine -> Lexical/Structured LogReg -> XGBoost -> Hybrid Semantic LogReg -> Regularized Semantic XGBoost -> Calibrated Soft-Voting Ensemble + Confirmed-Mismatch Consistency Guardrail).
* **Missing Information vs Confirmed Mismatch:** Explicitly distinguishes unstated fields (e.g., resume omits duration/degree) from confirmed contradictions (`1.5 yrs` vs `5+ yrs`, `Bachelor's` vs `Master's`).
* **Zero Paid APIs & Lightweight Deployment:** Runs locally or on Streamlit Community Cloud using `fastembed` ONNX (`~597 MB` total Streamlit RSS, `~41 ms` warm prediction latency, `0.70 MB` model bundle, zero PyTorch runtime dependency).

---

## Repository Structure

| File | Responsibility |
| :--- | :--- |
| [`predict.py`](predict.py) | Mandatory callable `predict(resume, job_description)` returning a JSON-serializable dictionary |
| [`app.py`](app.py) | Streamlit UI supporting PDF resume upload (`PyMuPDF`/`pypdf`) or plain text + JD input |
| [`extractor.py`](extractor.py) | PDF extraction, cleaning, multi-domain & unseen skill matching, years/degree/requirement parsing |
| [`features.py`](features.py) | Leakage-free TF-IDF + multi-chunk ONNX semantic + structured relational feature builder |
| [`train.py`](train.py) | Leakage proof, 4-fold 2D group CV across 6 models, threshold tuning, saves `artifacts/matcher_bundle.joblib` |
| [`analyze.py`](analyze.py) | Reproducible EDA (`--eda`) and error analysis / contract tests (`--eval`) |
| [`reports/REPORT.md`](reports/REPORT.md) | Complete methodology, 6 EDA findings, model comparison tables, 6 error analysis cases & plots |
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
Pre-trained weights (`artifacts/matcher_bundle.joblib`, `0.70 MB`) are included for instant inference. To reproduce all datasets, plots, and model training from scratch:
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
1. The calibrated classifier outputs ordinal probabilities `[P(Unsuitable), P(Partially Suitable), P(Suitable)]`.
2. Expected utility score: `raw_score = 100 * (0.5 * P(Partially Suitable) + 1.0 * P(Suitable))`.
3. When explicit confirmed mismatches occur (`<30%` match across `>=3` JD skills, or `>=2.0` yr experience shortfall with `<50%` skills), a transparent consistency guardrail caps `raw_score` below the `Suitable` boundary.
4. Monotonic piecewise-linear normalization maps the CV-tuned cutoffs `(30.0, 44.0)` onto standard thresholds:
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
1. **Noisy Training Labels:** Raw dataset labels exhibit seniority/domain noise between `Potential Fit` and `Good Fit`, bounding cold-start Macro-F1 (`0.3926` calibrated ensemble with guardrail; `0.4291` regularized XGBoost; `0.6765` CV ROC-AUC).
2. **Heuristic Field Parsing:** Career-pivot statements (e.g., *"seeking HR role"* inside a finance resume) or part-time student jobs spanning multiple years can mislead regex duration/intent extraction.
3. **JD Boilerplate Dilution:** Long company-overview/EEO sections can dilute document-level semantic similarity unless filtered.

*(Detailed experimental evidence and mitigations are documented in [`CRITICAL_THINKING.md`](CRITICAL_THINKING.md) and [`reports/REPORT.md`](reports/REPORT.md).)*

### AI Usage Disclosure
AI coding assistance was used to accelerate boilerplate scripting, EDA plotting code, and documentation formatting. All dataset auditing, leakage detection (`99.94%` official split overlap), 2D block CV design, feature ablation, model selection, guardrail verification, and error analysis were independently executed and verified via reproducible local scripts (`analyze.py`, `train.py`) whose exact outputs are stored in `reports/`.
