"""Domain-agnostic relational feature pipeline (lexical + ONNX semantic + structured gaps)."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding
from sklearn.feature_extraction.text import TfidfVectorizer

from extractor import STOPWORDS, analyze_pair, clean_text, strip_jd_boilerplate

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    """Load quantized ONNX embedding model once per process (~327 MB total RSS, zero PyTorch)."""
    return TextEmbedding(model_name=EMBED_MODEL_NAME)


def _chunk_text(text: str, words_per_chunk: int = 150, stride: int = 125, max_chunks: int = 3) -> list[str]:
    """Split long resume/JD into overlapping chunks so context beyond 512 tokens is never lost."""
    words = clean_text(text).split()
    if not words:
        return [""]
    chunks: list[str] = []
    i = 0
    while i < len(words) and len(chunks) < max_chunks:
        chunks.append(" ".join(words[i : i + words_per_chunk]))
        if i + words_per_chunk >= len(words):
            break
        i += stride
    return chunks


def _jd_requirement_chunks(jd_text: str, max_chunks: int = 6) -> list[str]:
    """Break boilerplate-filtered JD into coherent requirement chunks for MaxSim alignment."""
    cleaned = strip_jd_boilerplate(jd_text)
    if not cleaned:
        return [""]
    raw_lines = [ln.strip(" -*\t•") for ln in re.split(r"[\n•●]+|(?<=[.!?])\s+", cleaned)]
    segs = [ln for ln in raw_lines if len(ln.split()) >= 5]
    if not segs:
        return _chunk_text(cleaned, words_per_chunk=120, stride=100, max_chunks=max_chunks)

    # Group tiny lines so we have 3–8 substantive semantic chunks
    merged: list[str] = []
    buf = ""
    for seg in segs:
        buf = (buf + " " + seg).strip()
        if len(buf.split()) >= 28:
            merged.append(buf)
            buf = ""
            if len(merged) >= max_chunks:
                break
    if buf and len(merged) < max_chunks:
        merged.append(buf)
    return merged or [cleaned[:1000]]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def _text_hash(text: str) -> str:
    return hashlib.md5(clean_text(text).encode("utf-8")).hexdigest()


def precompute_chunk_embeddings(texts: list[str], is_jd: bool = False) -> dict[str, np.ndarray]:
    """Batch-encode unique texts once for fast leakage-free training/CV across thousands of pairs."""
    unique_map: dict[str, str] = {}
    for t in texts:
        h = _text_hash(t)
        if h not in unique_map:
            unique_map[h] = t

    hashes = list(unique_map.keys())
    all_chunks: list[str] = []
    slices: list[tuple[int, int]] = []
    for h in hashes:
        chunks = _jd_requirement_chunks(unique_map[h]) if is_jd else _chunk_text(unique_map[h])
        start = len(all_chunks)
        all_chunks.extend(chunks)
        slices.append((start, len(all_chunks)))

    embedder = get_embedder()
    vecs = _l2_normalize(np.asarray(list(embedder.embed(all_chunks, batch_size=16)), dtype=np.float32))
    return {h: vecs[s:e] for h, (s, e) in zip(hashes, slices)}


class RelationalFeatureBuilder:
    """Fits TF-IDF vectorizers strictly on training corpus and computes relational features."""

    def __init__(self, include_semantic: bool = True) -> None:
        self.include_semantic = include_semantic
        self.word_vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=20000,
            sublinear_tf=True,
        )
        self.feature_names_: list[str] = []

    def fit(self, resumes: list[str], jds: list[str]) -> "RelationalFeatureBuilder":
        corpus = [clean_text(r) for r in resumes] + [strip_jd_boilerplate(j) for j in jds]
        self.word_vec.fit(corpus)
        self.char_vec.fit(corpus)
        return self

    def transform(
        self,
        resumes: list[str],
        jds: list[str],
        r_emb_cache: dict[str, np.ndarray] | None = None,
        j_emb_cache: dict[str, np.ndarray] | None = None,
        diag_cache: dict[tuple[str, str], dict] | None = None,
    ) -> tuple[np.ndarray, list[dict]]:
        r_clean = [clean_text(r) for r in resumes]
        j_clean = [strip_jd_boilerplate(j) for j in jds]

        rw = self.word_vec.transform(r_clean)
        jw = self.word_vec.transform(j_clean)
        word_cos = np.asarray(rw.multiply(jw).sum(axis=1)).ravel()
        word_vocab = self.word_vec.vocabulary_
        word_idf = self.word_vec.idf_

        rc = self.char_vec.transform(r_clean)
        jc = self.char_vec.transform(j_clean)
        char_cos = np.asarray(rc.multiply(jc).sum(axis=1)).ravel()

        # Semantic chunk-aligned embeddings (computed once per unique text when possible)
        if self.include_semantic:
            if r_emb_cache is None:
                r_emb_cache = precompute_chunk_embeddings(resumes, is_jd=False)
            if j_emb_cache is None:
                j_emb_cache = precompute_chunk_embeddings(jds, is_jd=True)

        rows: list[list[float]] = []
        diagnostics: list[dict] = []

        for idx, (r_raw, j_raw) in enumerate(zip(resumes, jds)):
            r_txt, j_txt = r_clean[idx], j_clean[idx]
            rh, jh = _text_hash(r_raw), _text_hash(j_raw)
            if diag_cache is not None and (rh, jh) in diag_cache:
                diag = diag_cache[(rh, jh)]
            else:
                diag = analyze_pair(r_raw, j_raw)
                if diag_cache is not None:
                    diag_cache[(rh, jh)] = diag
            diagnostics.append(diag)
            ns = diag["numeric_signals"]

            r_toks = set(re.findall(r"[a-z0-9+#.]{2,}", r_txt.lower())) - STOPWORDS
            j_toks = set(re.findall(r"[a-z0-9+#.]{2,}", j_txt.lower())) - STOPWORDS
            union_len = len(r_toks | j_toks)
            inter_toks = r_toks & j_toks
            inter_len = len(inter_toks)
            tok_jaccard = inter_len / union_len if union_len else 0.0
            jd_tok_cov = inter_len / len(j_toks) if j_toks else 0.0

            j_idf_sum = sum(float(word_idf[word_vocab[w]]) for w in j_toks if w in word_vocab)
            if j_idf_sum > 0:
                inter_idf_sum = sum(float(word_idf[word_vocab[w]]) for w in inter_toks if w in word_vocab)
                idf_jd_cov = inter_idf_sum / j_idf_sum
            else:
                idf_jd_cov = jd_tok_cov

            r_words = len(r_txt.split())
            j_words = len(j_txt.split())
            len_ratio_log = float(np.log1p(r_words) - np.log1p(j_words))

            feat_dict = {
                "tfidf_word_cos": float(word_cos[idx]),
                "tfidf_char_cos": float(char_cos[idx]),
                "token_jaccard": float(tok_jaccard),
                "jd_token_coverage": float(jd_tok_cov),
                "idf_jd_coverage": float(idf_jd_cov),
                "skill_match_ratio": ns["skill_match_ratio"],
                "core_skill_match_ratio": ns["core_skill_match_ratio"],
                "core_jd_skills_count": ns["core_jd_skills_count"],
                "matched_skills_count": ns["matched_skills_count"],
                "jd_skills_count": ns["jd_skills_count"],
                "missing_skills_count": ns["missing_skills_count"],
                "dynamic_term_coverage": ns["dynamic_term_coverage"],
                "exp_gap": ns["exp_gap"],
                "exp_confirmed_deficit": ns["exp_confirmed_deficit"],
                "exp_resume_missing": ns["exp_resume_missing"],
                "exp_jd_missing": ns["exp_jd_missing"],
                "edu_gap": ns["edu_gap"],
                "edu_confirmed_deficit": ns["edu_confirmed_deficit"],
                "edu_resume_missing": ns["edu_resume_missing"],
                "edu_jd_missing": ns["edu_jd_missing"],
                "mandatory_req_coverage": ns["mandatory_req_coverage"],
                "mandatory_req_count": ns["mandatory_req_count"],
                "action_verb_density": ns["action_verb_density"],
                "resume_structure_score": ns["resume_structure_score"],
                "len_ratio_log": len_ratio_log,
            }

            if self.include_semantic:
                r_chunks = r_emb_cache[rh]
                j_chunks = j_emb_cache[jh]
                r_pool = _l2_normalize(r_chunks.mean(axis=0, keepdims=True))[0]
                j_pool = _l2_normalize(j_chunks.mean(axis=0, keepdims=True))[0]
                sem_doc_cos = float(np.dot(r_pool, j_pool))

                # Requirement-level MaxSim: best resume chunk for each JD requirement chunk
                sim_mat = j_chunks @ r_chunks.T  # (n_jd_chunks, n_res_chunks)
                req_best = sim_mat.max(axis=1)
                feat_dict.update({
                    "sem_doc_cos": sem_doc_cos,
                    "sem_req_mean": float(np.mean(req_best)),
                    "sem_req_p25": float(np.percentile(req_best, 25)),
                    "sem_req_min": float(np.min(req_best)),
                    "sem_req_max": float(np.max(req_best)),
                })

            if not self.feature_names_:
                self.feature_names_ = list(feat_dict.keys())
            rows.append([feat_dict[k] for k in self.feature_names_])

        return np.asarray(rows, dtype=np.float32), diagnostics
