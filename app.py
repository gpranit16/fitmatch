"""Minimal Streamlit UI for candidate-job suitability evaluation."""

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extractor import extract_text_from_pdf
from predict import predict

st.set_page_config(page_title="CampusPe Resume-JD Suitability Matcher", layout="wide")

st.title("Candidate–Job Suitability Evaluator")
st.caption(
    "Hybrid ML matcher combining quantized ONNX semantic alignment, lexical TF-IDF signals, "
    "and structured skill/experience/qualification gap extraction."
)

SAMPLE_RESUME = (
    "Senior Python Developer with 4 years of experience in backend engineering and machine learning.\n"
    "Skills: Python, scikit-learn, XGBoost, SQL, PostgreSQL, Docker, REST APIs, Git, AWS.\n"
    "Education: B.Tech in Computer Science.\n"
    "Experience: Built NLP text pipelines and deployed ML services using FastAPI and Docker."
)

SAMPLE_JD = (
    "Role: Machine Learning Engineer\n"
    "Requirements:\n"
    "- 3+ years of experience in Python and Machine Learning.\n"
    "- Proficiency in scikit-learn, SQL, Docker, and cloud deployment (AWS or GCP).\n"
    "- Bachelor's degree in Computer Science or related quantitative field required.\n"
    "- Experience with NLP and REST APIs is strongly preferred."
)


def _load_sample() -> None:
    st.session_state["input_mode"] = "Paste Plain Text"
    st.session_state["sample_resume"] = SAMPLE_RESUME
    st.session_state["sample_jd"] = SAMPLE_JD


col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. Candidate Resume")
    input_mode = st.radio("Input method", ["Upload PDF", "Paste Plain Text"], horizontal=True, key="input_mode")
    resume_text = ""
    if input_mode == "Upload PDF":
        uploaded = st.file_uploader("Upload Resume PDF", type=["pdf"])
        if uploaded is not None:
            resume_text = extract_text_from_pdf(uploaded.read())
            if resume_text:
                with st.expander("Preview extracted PDF text", expanded=False):
                    st.text(resume_text[:3000])
            else:
                st.warning("Could not extract readable text from this PDF (it may be scanned/image-only).")
    else:
        resume_text = st.text_area(
            "Paste Resume Text",
            height=260,
            key="sample_resume",
            placeholder="Paste full resume text here...",
        )

with col_right:
    st.subheader("2. Job Description")
    jd_text = st.text_area(
        "Paste Job Description",
        height=315,
        key="sample_jd",
        placeholder="Paste full job description here...",
    )

btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4])
with btn_col1:
    run_btn = st.button("Evaluate Suitability", type="primary", use_container_width=True)
with btn_col2:
    st.button("Load Sample Pair", use_container_width=True, on_click=_load_sample)

if run_btn:
    if not resume_text.strip() or not jd_text.strip():
        st.error("Please provide both a Resume (PDF or text) and a Job Description.")
    else:
        with st.spinner("Evaluating resume-JD alignment..."):
            result = predict(resume_text, jd_text)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Matching Score (0-100)", f"{result['matching_score']:.1f}")
        m2.metric("Suitability", result["suitability"])
        probs = result["class_probabilities"]
        m3.metric("P(Suitable) / P(Partial)", f"{probs['Suitable']:.2f} / {probs['Partially Suitable']:.2f}")

        st.progress(min(max(result["matching_score"] / 100.0, 0.0), 1.0))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Matched Skills")
            if result["matched_skills"]:
                st.write(", ".join(f"`{s}`" for s in result["matched_skills"]))
            else:
                st.info("No canonical JD skills matched directly.")

            st.subheader("Experience & Qualification Assessment")
            exp = result["experience_and_qualification_assessment"]["experience"]
            qual = result["experience_and_qualification_assessment"]["qualification"]
            st.markdown(f"**Experience ({exp['status']}):** {exp['detail']}")
            st.markdown(f"**Qualification ({qual['status']}):** {qual['detail']}")

        with c2:
            st.subheader("Missing Mandatory Requirements")
            mmr = result["missing_mandatory_requirements"]
            if mmr["confirmed_mismatches"]:
                st.markdown("**Confirmed Mismatches:**")
                for item in mmr["confirmed_mismatches"]:
                    st.error(item)
            if mmr["missing_information"]:
                st.markdown("**Missing Information (Not Confirmed Mismatch):**")
                for item in mmr["missing_information"]:
                    st.warning(item)
            if not mmr["confirmed_mismatches"] and not mmr["missing_information"]:
                st.success("No missing mandatory requirements detected.")

        st.subheader("Prediction Explanation")
        st.info(result["prediction_explanation"])

        with st.expander("Raw JSON Output (`predict(resume, job_description)`)"):
            st.code(json.dumps(result, indent=2), language="json")
