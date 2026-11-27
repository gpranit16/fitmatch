"""Structured information extraction from unstructured resumes and job descriptions."""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
from pypdf import PdfReader

# Canonical skill -> regex patterns (multi-domain: Tech, Data/AI, Cloud, Finance, Enterprise, Marketing)
SKILL_PATTERNS: dict[str, list[str]] = {
    "python": [r"\bpython\b"],
    "java": [r"\bjava\b(?!\s*script)"],
    "javascript": [r"\bjavascript\b", r"\bjs\b"],
    "typescript": [r"\btypescript\b", r"\bts\b"],
    "c++": [r"(?<![a-z0-9])c\+\+(?![a-z0-9])"],
    "c#": [r"(?<![a-z0-9])c#(?![a-z0-9])"],
    ".net": [r"(?<![a-z0-9])\.net\b", r"\bdotnet\b", r"\basp\.net\b"],
    "sql": [r"\bsql\b", r"\bt-sql\b", r"\btransact-sql\b", r"\bpl/sql\b"],
    "mysql": [r"\bmysql\b"],
    "postgresql": [r"\bpostgresql\b", r"\bpostgres\b"],
    "pgvector": [r"\bpgvector\b"],
    "sql server": [r"\bsql\s+server\b", r"\bmssql\b", r"\bssms\b", r"\bssrs\b", r"\bssis\b"],
    "oracle": [r"\boracle\b"],
    "mongodb": [r"\bmongodb\b", r"\bmongo\b"],
    "nosql": [r"\bnosql\b"],
    "redis": [r"\bredis\b"],
    "snowflake": [r"\bsnowflake\b"],
    "dbt": [r"\bdbt\b"],
    "airflow": [r"\b(?:apache\s+)?airflow\b"],
    "kafka": [r"\b(?:apache\s+)?kafka\b"],
    "html/css": [r"\bhtml5?\b", r"\bcss3?\b"],
    "react": [r"\breact(?:\.js|js)?\b"],
    "angular": [r"\bangular(?:\.js|js)?\b"],
    "vue": [r"\bvue(?:\.js|js)?\b"],
    "next.js": [r"\bnext(?:\.js|js)\b"],
    "node.js": [r"\bnode(?:\.js|js)\b"],
    "express": [r"\bexpress(?:\.js|js)\b"],
    "django": [r"\bdjango\b"],
    "flask": [r"\bflask\b"],
    "fastapi": [r"\bfastapi\b"],
    "spring boot": [r"\bspring\s*boot\b", r"\bspring\s+framework\b"],
    "rest api": [r"\brest(?:ful)?\s*apis?\b", r"\bweb\s*apis?\b"],
    "graphql": [r"\bgraphql\b"],
    "git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "docker": [r"\bdocker\b"],
    "kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "ci/cd": [r"\bci\s*/?\s*cd\b", r"\bjenkins\b", r"\bgithub\s+actions\b"],
    "ansible": [r"\bansible\b"],
    "terraform": [r"\bterraform\b"],
    "linux": [r"\blinux\b", r"\bunix\b", r"\bbash\b"],
    "aws": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
    "azure": [r"\bazure\b"],
    "gcp": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
    "machine learning": [r"\bmachine\s+learning\b"],
    "deep learning": [r"\bdeep\s+learning\b"],
    "nlp": [r"\bnlp\b", r"\bnatural\s+language\s+processing\b"],
    "rag": [r"\brag\b", r"\bretrieval[- ]augmented\s+generation\b"],
    "langchain": [r"\blangchain\b"],
    "langgraph": [r"\blanggraph\b"],
    "computer vision": [r"\bcomputer\s+vision\b"],
    "opencv": [r"\bopencv\b"],
    "scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "xgboost": [r"\bxgboost\b"],
    "lightgbm": [r"\blightgbm\b"],
    "pytorch": [r"\bpytorch\b"],
    "tensorflow": [r"\btensorflow\b", r"\bkeras\b"],
    "pandas": [r"\bpandas\b"],
    "numpy": [r"\bnumpy\b"],
    "matplotlib": [r"\bmatplotlib\b"],
    "seaborn": [r"\bseaborn\b"],
    "shap": [r"\b(?:tree)?shap\b"],
    "smote": [r"\bsmote\b"],
    "spark": [r"\bapache\s+spark\b", r"\bpyspark\b"],
    "hadoop": [r"\bhadoop\b", r"\bhive\b"],
    "etl": [r"\betl\b", r"\bdata\s+pipeline(?:s)?\b", r"\bdata\s+warehous(?:e|ing)\b"],
    "data modeling": [r"\bdata\s+modeling\b"],
    "tableau": [r"\btableau\b"],
    "power bi": [r"\bpower\s*bi\b"],
    "excel": [r"\b(?:ms\s+)?excel\b", r"\bpivot\s+tables?\b", r"\bvlookup\b"],
    "statistics": [r"\bstatistics\b", r"\bstatistical\s+(?:analysis|reasoning)\b", r"\bhypothesis\s+testing\b"],
    "a/b testing": [r"\ba/b\s+testing\b"],
    "qa testing": [r"\bmanual\s+testing\b", r"\bautomation\s+testing\b", r"\bsoftware\s+qa\b", r"\bquality\s+assurance\b", r"\bregression\s+testing\b"],
    "selenium": [r"\bselenium\b"],
    "jira": [r"\bjira\b"],
    "agile/scrum": [r"\bagile\b", r"\bscrum\b", r"\bkanban\b"],
    "sdlc": [r"\bsdlc\b", r"\bsoftware\s+development\s+life\s*cycle\b"],
    "devops": [r"\bdevops\b"],
    "microservices": [r"\bmicroservices?\b"],
    "salesforce": [r"\bsalesforce\b", r"\bsfdc\b", r"\bapex\b", r"\bvisualforce\b", r"\blightning\b"],
    "sap": [r"\bsap\b"],
    "erp": [r"\berp\b", r"\bnetsuite\b"],
    "accounting": [r"\baccounting\b", r"\bgeneral\s+ledger\b", r"\baccounts\s+payable\b", r"\baccounts\s+receivable\b", r"\breconciliation\b"],
    "gaap": [r"\bgaap\b"],
    "sox": [r"\bsox\b", r"\bsarbanes-oxley\b"],
    "financial reporting": [r"\bfinancial\s+reporting\b", r"\bfinancial\s+statements?\b", r"\bbudgeting\b", r"\bforecasting\b"],
    "audit": [r"\baudit(?:ing)?\b"],
    "tax": [r"\btax(?:ation)?\b"],
    "quickbooks": [r"\bquickbooks\b"],
    "cpa": [r"\bcpa\b"],
    "project management": [r"\bproject\s+management\b", r"\bpmp\b", r"\bstakeholder\s+management\b"],
    "business analysis": [r"\bbusiness\s+analysis\b", r"\brequirements?\s+gathering\b", r"\bbusiness\s+analyst\b"],
    "crm": [r"\bcrm\b", r"\bhubspot\b"],
    "b2b sales": [r"\bb2b\b", r"\blead\s+generation\b", r"\bsales\s+pipeline\b", r"\baccount\s+management\b"],
    "seo": [r"\bseo\b", r"\bsearch\s+engine\s+optimization\b"],
    "digital marketing": [r"\bsem\b", r"\bgoogle\s+analytics\b", r"\bdigital\s+marketing\b"],
    "cybersecurity": [r"\bcybersecurity\b", r"\binformation\s+security\b", r"\bsiem\b", r"\bpenetration\s+testing\b"],
    "networking": [r"\btcp/ip\b", r"\bdns\b", r"\bvpn\b", r"\bfirewall\b"],
    "communication": [r"\bcommunication\s+skills\b", r"\bpublic\s+speaking\b", r"\bpresentation\b"],
    "leadership": [r"\bteam\s+management\b", r"\bmentoring\b", r"\bleadership\b", r"\bpeople\s+management\b"],
}

COMPILED_SKILLS: dict[str, list[re.Pattern]] = {
    skill: [re.compile(pat, re.IGNORECASE) for pat in pats]
    for skill, pats in SKILL_PATTERNS.items()
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "you", "your", "our", "will",
    "have", "has", "had", "was", "were", "can", "all", "not", "but", "who", "what", "when",
    "where", "how", "more", "most", "other", "such", "into", "over", "than", "also", "any",
    "may", "should", "must", "including", "within", "across", "using", "based", "work", "working",
    "role", "position", "company", "team", "experience", "years", "year", "skills", "ability",
    "strong", "good", "excellent", "knowledge", "understanding", "requirements", "required",
    "preferred", "responsibilities", "duties", "candidate", "job", "description", "summary",
    "looking", "seeking", "degree", "bachelor", "master", "plus", "minimum", "related", "field",
}

DEGREE_LABELS = {
    0: "Not specified",
    1: "Diploma / Associate / High School",
    2: "Bachelor's Degree",
    3: "Master's Degree",
    4: "PhD / Doctorate",
}

EDUCATION_CONTEXT_PAT = re.compile(
    r"\b(?:university|college|school|institute|academy|bachelor|master|doctorate|phd|ph\.?d"
    r"|b\.?e\.?|b\.?tech|m\.?tech|b\.?sc|m\.?sc|b\.?a\.?|m\.?a\.?|b\.?com|m\.?com|mba|mca|bca"
    r"|degree|diploma|cgpa|gpa|graduat|coursework|semester|class\s+x|hsc|ssc)\b",
    re.IGNORECASE,
)

SECTION_HEADERS = {
    "experience": re.compile(r"^(?:relevant\s+|work\s+|professional\s+)?(?:experience|employment|work\s+history|internships?)\s*:?$", re.IGNORECASE),
    "education": re.compile(r"^(?:education|academic(?:\s+background|\s+qualifications)?|qualifications)\s*:?$", re.IGNORECASE),
    "other": re.compile(r"^(?:projects?|technical\s+skills|skills|achievements?|certifications?|summary|profile|objective|publications?)\s*:?$", re.IGNORECASE),
}


ACTION_VERBS = {
    "achieved", "administered", "analyzed", "architected", "automated", "built", "collaborated",
    "conducted", "configured", "contributed", "coordinated", "created", "delivered", "deployed",
    "designed", "developed", "diagnosed", "directed", "engineered", "established", "evaluated",
    "executed", "facilitated", "implemented", "improved", "integrated", "launched", "led",
    "maintained", "managed", "mentored", "migrated", "modeled", "monitored", "optimized",
    "orchestrated", "oversaw", "performed", "prepared", "processed", "produced", "programmed",
    "reduced", "refactored", "researched", "resolved", "scaled", "spearheaded", "streamlined",
    "supervised", "supported", "tested", "trained", "transformed", "troubleshot", "validated",
    "worked", "working",
}

BOILERPLATE_MARKERS = (
    "equal opportunity employer", "eoe", "eeoc", "affirmative action", "without regard to race",
    "sexual orientation", "gender identity", "veteran status", "disability status",
    "benefits include", "401(k)", "health insurance", "dental", "vision", "paid time off",
    "about us", "about the company", "who we are", "founded in", "our mission", "apply now",
    "privacy policy", "reasonable accommodation",
)


def strip_jd_boilerplate(jd_text: str) -> str:
    """Drop corporate intro/EEO/benefits fluff when substantive role lines exist."""
    t = clean_text(jd_text)
    if not t:
        return ""
    blocks = [b.strip() for b in re.split(r"\n+", t) if b.strip()]
    kept = [
        b for b in blocks
        if not (len(b.split()) >= 12 and any(m in b.lower() for m in BOILERPLATE_MARKERS))
    ]
    joined = "\n".join(kept).strip()
    return joined if len(joined.split()) >= 35 else t


def extract_core_jd_skills(jd_text: str) -> list[str]:
    """Extract skills from JD title, opening lines, and mandatory/required statements."""
    t = strip_jd_boilerplate(jd_text)
    if not t:
        return []
    lines = [ln.strip() for ln in re.split(r"[\n•●▪]+|(?<=[.!?])\s+", t) if ln.strip()]
    core_markers = ("role:", "title:", "position:", "must", "require", "mandatory", "minimum", "essential", "looking for", "seeking", "core")
    core_segs = []
    for i, ln in enumerate(lines):
        if i < 2 or any(m in ln.lower() for m in core_markers):
            core_segs.append(ln)
    core_text = "\n".join(core_segs) if core_segs else t
    return extract_skills(core_text)


def compute_authenticity_signals(resume_text: str) -> dict:
    """Compute domain-agnostic resume structure and prose-vs-spam authenticity signals."""
    t = clean_text(resume_text)
    if not t:
        return {"action_verb_density": 0.0, "resume_structure_score": 0.0, "has_work_cue": False, "has_edu_cue": False}

    words = re.findall(r"[a-z]+", t.lower())
    n_words = max(len(words), 1)
    verb_hits = sum(1 for w in words if w in ACTION_VERBS)
    action_verb_density = round(min(verb_hits / n_words, 0.25), 5)

    low = t.lower()
    has_exp_cue = bool(
        re.search(r"\b(?:experience|employment|internship|worked|career|work\s+history)\b", low)
        or re.search(r"\b(?:19|20)\d{2}\s*(?:-|to|–|—)\s*(?:present|current|now|(?:19|20)\d{2})\b", low)
        or re.search(r"\b\d{1,2}\+?\s*(?:years?|yrs?)\b", low)
    )
    has_edu_cue = bool(
        EDUCATION_CONTEXT_PAT.search(low)
        or re.search(r"\b(?:education|academic|qualifications)\b", low)
    )
    has_section_cue = bool(
        re.search(r"\b(?:summary|profile|objective|skills|projects|highlights|achievements|certifications|responsibilities)\b", low)
    )
    has_candidate_cue = bool(
        re.search(r"[@]|linkedin|github|portfolio|\+?\d[\d\-\s]{7,}\d", low)
        or verb_hits >= 3
    )

    score = 0.25 * int(has_exp_cue) + 0.25 * int(has_edu_cue) + 0.25 * int(has_section_cue) + 0.25 * int(has_candidate_cue)
    return {
        "action_verb_density": float(action_verb_density),
        "resume_structure_score": float(round(score, 2)),
        "has_work_cue": has_exp_cue,
        "has_edu_cue": has_edu_cue,
    }


def extract_text_from_pdf(source: bytes | str | Path) -> str:
    """Extract plain text from PDF bytes or file path using PyMuPDF with pypdf fallback."""
    raw_bytes = Path(source).read_bytes() if isinstance(source, (str, Path)) else source

    text = ""
    try:
        with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
            text = "\n".join(page.get_text("text") for page in doc)
    except Exception:
        text = ""

    if len(text.strip()) < 30:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
        except Exception:
            pass
    return clean_text(text)


def clean_text(text: str | None) -> str:
    """Normalize whitespace and remove dataset anonymization template artifacts."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"\bCity\s*,\s*State\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bCompany\s+Name\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_skills(text: str) -> list[str]:
    """Return sorted list of canonical skills detected in text."""
    t = clean_text(text)
    return sorted(
        skill
        for skill, patterns in COMPILED_SKILLS.items()
        if any(p.search(t) for p in patterns)
    )


def extract_dynamic_terms(jd_text: str) -> list[str]:
    """Capture domain-specific/unseen technical terms (acronyms, CamelCase, hyphenated, tool names)."""
    t = clean_text(jd_text)
    candidates = set()
    for tok in re.findall(
        r"\b(?:[A-Z]{2,}[A-Z0-9/-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-zA-Z]+\+\+|[a-zA-Z]+#|[a-zA-Z]+\.[a-zA-Z]+)\b",
        t,
    ):
        low = tok.lower().strip(".,;:/-")
        if len(low) >= 2 and low not in STOPWORDS and not low.isdigit():
            candidates.add(low)
    return sorted(candidates)[:40]


def _isolate_work_text(text: str) -> str:
    """Isolate explicit Experience section if cleanly headed; otherwise drop Education/Projects blocks."""
    lines = text.splitlines()
    sections: dict[str, list[str]] = {"experience": [], "education": [], "other": [], "unheaded": []}
    current = "unheaded"
    found_exp_header = False

    for line in lines:
        stripped = line.strip()
        matched_section = None
        if 2 <= len(stripped) <= 45:
            for sec_name, pat in SECTION_HEADERS.items():
                if pat.match(stripped):
                    matched_section = sec_name
                    break
        if matched_section:
            current = matched_section
            if matched_section == "experience":
                found_exp_header = True
            continue
        sections[current].append(line)

    if found_exp_header and sections["experience"]:
        return "\n".join(sections["experience"])
    return "\n".join(sections["unheaded"] + sections["experience"])


def _parse_date_ranges_years(text: str) -> float | None:
    """Estimate non-overlapping work experience years from work-history date spans."""
    now = datetime.now()
    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    work_text = _isolate_work_text(text)
    if not work_text.strip():
        return None

    pat = re.compile(
        r"(?:(?P<m1>\d{1,2})/|(?P<mn1>jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?P<y1>(?:19|20)\d{2})"
        r"\s*(?:-|to|–|—)\s*"
        r"(?:(?P<pres>present|current|till\s+date|now)|(?:(?P<m2>\d{1,2})/|(?P<mn2>jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?P<y2>(?:19|20)\d{2}))",
        re.IGNORECASE,
    )
    intervals: list[tuple[int, int]] = []
    for m in pat.finditer(work_text):
        # Context guard even on unsectioned/2-column resumes
        ctx = work_text[max(0, m.start() - 120): min(len(work_text), m.end() + 80)]
        if EDUCATION_CONTEXT_PAT.search(ctx):
            continue

        y1 = int(m.group("y1"))
        if y1 > now.year:
            continue
        has_m1 = bool(m.group("m1") or m.group("mn1"))
        m1 = int(m.group("m1")) if m.group("m1") else month_map.get((m.group("mn1") or "").lower(), 1)
        m1 = min(max(m1, 1), 12)

        if m.group("pres"):
            y2, m2 = now.year, now.month
            has_m2 = True
        else:
            y2 = int(m.group("y2"))
            # Future end-year (> current year) indicates expected graduation or future schedule, not completed work
            if y2 > now.year:
                continue
            has_m2 = bool(m.group("m2") or m.group("mn2"))
            m2 = int(m.group("m2")) if m.group("m2") else month_map.get((m.group("mn2") or "").lower(), 1)
            m2 = min(max(m2, 1), 12)

        start_mo = y1 * 12 + m1
        end_mo = y2 * 12 + m2
        if has_m1 or has_m2:
            # Inclusive month counting for month-precision spans (e.g. Jun 2026 - Jul 2026 = 2 months)
            span = end_mo - start_mo + 1
        else:
            span = end_mo - start_mo

        if 0 < span <= 45 * 12:
            intervals.append((start_mo, start_mo + span))

    if not intervals:
        return None
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    total_months = sum(e - s for s, e in merged)
    return round(min(max(total_months / 12.0, 0.1), 40.0), 1)


def extract_experience(text: str, is_jd: bool = False) -> dict:
    """Extract required (JD) or candidate (resume) experience years and missingness status."""
    t = clean_text(text)
    if not t:
        return {"years": None, "status": "missing", "evidence": "Empty text"}

    pat = re.compile(
        r"(\d{1,2}(?:\.\d+)?)\s*(?:\+|plus|or\s+more)?\s*(?:(?:-|to)\s*(\d{1,2}(?:\.\d+)?))?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    )
    candidates: list[tuple[float, str]] = []
    for m in pat.finditer(t):
        val = float(m.group(1))
        if val > 35:
            continue
        ctx = t[max(0, m.start() - 55): min(len(t), m.end() + 55)].lower()
        if is_jd:
            if any(bad in ctx for bad in ["last ", "founded", "ago", "growth", "company has", "in business", "serving for"]):
                if not any(req in ctx for req in ["experience", "exp", "minimum", "at least", "require", "must", "hands-on"]):
                    continue
            if any(req in ctx for req in ["experience", "exp", "minimum", "at least", "require", "must", "looking for", "hands", "background", "in "]):
                candidates.append((val, m.group(0)))
        else:
            if any(exp_w in ctx for exp_w in ["experience", "exp", "worked", "working", "career", "background", "expertise", "over ", "more than"]):
                candidates.append((val, m.group(0)))

    if candidates:
        yrs, ev = max(candidates, key=lambda x: x[0])
        return {"years": round(yrs, 1), "status": "explicit", "evidence": ev}

    if not is_jd:
        dated = _parse_date_ranges_years(t)
        if dated is not None:
            return {"years": dated, "status": "date_range", "evidence": f"Computed ~{dated} yrs from work dates"}

        # Fallback: explicit months in experience/internship lines
        mo_pat = re.compile(r"(\d{1,2})\s*(?:\+|plus)?\s*months?\b", re.IGNORECASE)
        mo_vals = []
        for m in mo_pat.finditer(t):
            ctx = t[max(0, m.start() - 45): min(len(t), m.end() + 45)].lower()
            if any(k in ctx for k in ["experience", "intern", "worked", "working", "tenure"]):
                mo_vals.append(int(m.group(1)))
        if mo_vals:
            yrs = round(min(max(max(mo_vals) / 12.0, 0.1), 10.0), 1)
            return {"years": yrs, "status": "explicit_months", "evidence": f"{max(mo_vals)} months"}

    low = t.lower()
    if any(k in low for k in ["recent graduate", "entry-level", "entry level", "fresher", "new graduate", "0-1 year"]):
        return {"years": 0.5 if not is_jd else 0.0, "status": "entry_level", "evidence": "Entry-level / graduate indicator"}

    return {"years": None, "status": "missing", "evidence": "Not specified"}


def extract_education(text: str, is_jd: bool = False) -> dict:
    """Extract qualification level (0=missing, 1=diploma/HS, 2=bachelors, 3=masters, 4=phd)."""
    t = clean_text(text).lower()
    if not t:
        return {"level": 0, "label": DEGREE_LABELS[0], "evidence": "Empty text"}

    checks = [
        (4, r"\b(?:ph\.?d\.?|doctorate|doctoral)\b"),
        (3, r"(?<!scrum\s)\b(?:master'?s(?:\s+(?:degree|of|in))?|master\s+(?:of|in|degree)|m\.?tech|m\.?sc|m\.?s\.?|mba|mca|m\.?com|m\.?e\.?|postgraduate|post-graduate)\b"),
        (2, r"\b(?:bachelor'?s(?:\s+(?:degree|of|in))?|bachelor\s+(?:of|in|degree)|b\.?tech|b\.?e\.?|b\.?sc|b\.?s\.?|b\.?a\.?|bca|b\.?com|undergraduate|college\s+degree|university\s+degree|bs/ba|ba/bs)\b"),
        (1, r"\b(?:associate'?s?\s+degree|diploma|bootcamp|high\s+school|ged)\b"),
    ]

    if not is_jd:
        for lvl, pat in checks:
            m = re.search(pat, t)
            if m:
                return {"level": lvl, "label": DEGREE_LABELS[lvl], "evidence": m.group(0)}
        if re.search(r"\bdegree\b", t):
            return {"level": 2, "label": "Degree (level unspecified, assumed Bachelor's)", "evidence": "degree"}
        return {"level": 0, "label": DEGREE_LABELS[0], "evidence": "Not specified"}

    # For JDs: handle alternatives like "Bachelor's or Master's" / "Master's or PhD" using minimum level in that clause
    sentences = re.split(r"[\n•●▪]+|(?<=[.!?])\s+", t)
    clause_levels: list[tuple[int, str, bool]] = []
    for sent in sentences:
        found = []
        for lvl, pat in checks:
            m = re.search(pat, sent)
            if m:
                found.append((lvl, m.group(0)))
        if found:
            is_preferred = ("preferred" in sent or "plus" in sent) and ("required" not in sent and "must" not in sent)
            # Inside a single sentence listing alternatives (e.g., "Master's or PhD"), minimum satisfies it
            min_lvl, ev = min(found, key=lambda x: x[0])
            clause_levels.append((min_lvl, ev, not is_preferred))

    if clause_levels:
        mandatory = [c for c in clause_levels if c[2]]
        pool = mandatory if mandatory else clause_levels
        chosen_lvl, chosen_ev, _ = max(pool, key=lambda x: x[0])
        return {"level": chosen_lvl, "label": DEGREE_LABELS[chosen_lvl], "evidence": chosen_ev}

    if re.search(r"\bdegree\b", t):
        return {"level": 2, "label": "Degree (level unspecified, assumed Bachelor's)", "evidence": "degree"}
    return {"level": 0, "label": DEGREE_LABELS[0], "evidence": "Not specified"}


def extract_mandatory_requirements(jd_text: str) -> list[str]:
    """Extract key mandatory/requirement lines from a job description."""
    t = clean_text(jd_text)
    if not t:
        return []
    lines = re.split(r"[\n•●▪]+|(?<=[.!?])\s+", t)
    reqs: list[str] = []
    markers = ("must", "require", "mandatory", "minimum", "essential", "at least", "proficiency", "proficient", "looking for", "years")
    for line in lines:
        s = line.strip(" -*\t")
        if 15 <= len(s) <= 220 and any(m in s.lower() for m in markers):
            if s not in reqs:
                reqs.append(s)
        if len(reqs) >= 8:
            break
    return reqs


def analyze_pair(resume_text: str, jd_text: str) -> dict:
    """Produce structured matched/missing diagnostics distinguishing missing info vs confirmed mismatch."""
    res_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    res_skills = set(extract_skills(res_clean))
    jd_skills = set(extract_skills(jd_clean))
    core_jd_skills = set(extract_core_jd_skills(jd_clean))
    matched_skills = sorted(res_skills & jd_skills)
    missing_skills = sorted(jd_skills - res_skills)
    matched_core_skills = sorted(res_skills & core_jd_skills)
    core_skill_match_ratio = (
        len(matched_core_skills) / len(core_jd_skills)
        if core_jd_skills
        else len(matched_skills) / max(len(jd_skills), 1)
    )
    auth = compute_authenticity_signals(res_clean)

    jd_dyn = extract_dynamic_terms(jd_clean)
    res_low = res_clean.lower()
    dyn_hits = [term for term in jd_dyn if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", res_low)]

    res_exp = extract_experience(res_clean, is_jd=False)
    jd_exp = extract_experience(jd_clean, is_jd=True)
    res_edu = extract_education(res_clean, is_jd=False)
    jd_edu = extract_education(jd_clean, is_jd=True)
    mandatory_lines = extract_mandatory_requirements(jd_clean)

    exp_gap = 0.0
    exp_confirmed_deficit = 0.0
    exp_resume_missing = 1 if res_exp["years"] is None else 0
    exp_jd_missing = 1 if jd_exp["years"] is None else 0

    confirmed_mismatches: list[str] = []
    missing_information: list[str] = []

    if jd_exp["years"] is None:
        exp_status = "Not Specified in JD"
        exp_detail = f"JD does not specify minimum years; resume shows {res_exp['years']} yrs ({res_exp['status']})." if res_exp["years"] is not None else "Neither JD nor resume specifies explicit experience years."
    elif res_exp["years"] is None:
        exp_status = "Missing Information"
        exp_detail = f"JD requires {jd_exp['years']}+ yrs, but resume duration is not explicitly stated (missing info, not confirmed mismatch)."
        missing_information.append(f"Experience duration ({jd_exp['years']}+ yrs required by JD) is not stated in resume.")
    else:
        exp_gap = round(res_exp["years"] - jd_exp["years"], 1)
        if exp_gap >= 0:
            exp_status = "Met"
            exp_detail = f"Resume (~{res_exp['years']} yrs via {res_exp['status']}) meets JD requirement ({jd_exp['years']}+ yrs)."
        else:
            exp_confirmed_deficit = round(-exp_gap, 1)
            exp_status = "Confirmed Mismatch"
            exp_detail = f"Resume (~{res_exp['years']} yrs via {res_exp['status']}) is below JD requirement ({jd_exp['years']}+ yrs; deficit {exp_confirmed_deficit} yrs)."
            confirmed_mismatches.append(f"Experience shortfall: resume ~{res_exp['years']} yrs vs JD {jd_exp['years']}+ yrs.")

    edu_gap = 0
    edu_confirmed_deficit = 0
    edu_resume_missing = 1 if res_edu["level"] == 0 else 0
    edu_jd_missing = 1 if jd_edu["level"] == 0 else 0

    if jd_edu["level"] == 0:
        edu_status = "Not Specified in JD"
        edu_detail = f"JD specifies no degree requirement; resume lists {res_edu['label']}."
    elif res_edu["level"] == 0:
        edu_status = "Missing Information"
        edu_detail = f"JD requests {jd_edu['label']}, but no formal degree was found in resume (missing info)."
        missing_information.append(f"Qualification ({jd_edu['label']} requested by JD) not found in resume.")
    else:
        edu_gap = res_edu["level"] - jd_edu["level"]
        if edu_gap >= 0:
            edu_status = "Met"
            edu_detail = f"Resume ({res_edu['label']}) meets/exceeds JD ({jd_edu['label']})."
        else:
            edu_confirmed_deficit = -edu_gap
            edu_status = "Confirmed Mismatch"
            edu_detail = f"Resume ({res_edu['label']}) is below JD requirement ({jd_edu['label']})."
            confirmed_mismatches.append(f"Qualification below requirement: {res_edu['label']} vs JD {jd_edu['label']}.")

    if missing_skills:
        if len(res_skills) >= 2:
            confirmed_mismatches.append(f"Missing JD skills not present in resume: {', '.join(missing_skills[:8])}")
        else:
            missing_information.append(f"Skills could not be verified (sparse/unlisted skills in resume) for JD skills: {', '.join(missing_skills[:8])}")

    res_tokens = set(re.findall(r"[a-z0-9+#.]{2,}", res_low)) - STOPWORDS
    req_covered = 0
    for line in mandatory_lines:
        l_tokens = set(re.findall(r"[a-z0-9+#.]{2,}", line.lower())) - STOPWORDS
        if l_tokens and (len(l_tokens & res_tokens) / len(l_tokens)) >= 0.30:
            req_covered += 1

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "jd_skills": sorted(jd_skills),
        "core_jd_skills": sorted(core_jd_skills),
        "matched_core_skills": matched_core_skills,
        "resume_skills": sorted(res_skills),
        "authenticity": auth,
        "dynamic_terms_jd": jd_dyn,
        "dynamic_terms_matched": dyn_hits,
        "mandatory_lines": mandatory_lines,
        "mandatory_req_covered": req_covered,
        "mandatory_req_count": len(mandatory_lines),
        "experience_assessment": {
            "status": exp_status,
            "resume_years": res_exp["years"],
            "jd_required_years": jd_exp["years"],
            "gap_years": exp_gap,
            "detail": exp_detail,
        },
        "qualification_assessment": {
            "status": edu_status,
            "resume_level": res_edu["label"],
            "jd_required_level": jd_edu["label"],
            "detail": edu_detail,
        },
        "confirmed_mismatches": confirmed_mismatches,
        "missing_information": missing_information,
        "numeric_signals": {
            "skill_match_ratio": len(matched_skills) / max(len(jd_skills), 1),
            "core_skill_match_ratio": float(core_skill_match_ratio),
            "core_jd_skills_count": float(len(core_jd_skills)),
            "matched_skills_count": float(len(matched_skills)),
            "jd_skills_count": float(len(jd_skills)),
            "missing_skills_count": float(len(missing_skills)),
            "dynamic_term_coverage": len(dyn_hits) / max(len(jd_dyn), 1),
            "exp_gap": float(exp_gap),
            "exp_confirmed_deficit": float(exp_confirmed_deficit),
            "exp_resume_missing": float(exp_resume_missing),
            "exp_jd_missing": float(exp_jd_missing),
            "edu_gap": float(edu_gap),
            "edu_confirmed_deficit": float(edu_confirmed_deficit),
            "edu_resume_missing": float(edu_resume_missing),
            "edu_jd_missing": float(edu_jd_missing),
            "mandatory_req_coverage": req_covered / max(len(mandatory_lines), 1),
            "mandatory_req_count": float(len(mandatory_lines)),
            "action_verb_density": auth["action_verb_density"],
            "resume_structure_score": auth["resume_structure_score"],
        },
    }
