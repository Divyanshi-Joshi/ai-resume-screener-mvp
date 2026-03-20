"""
AI Resume Screening System — MVP
================================
A Streamlit-based tool that screens multiple resumes against a Job Description
using LLM-powered evaluation. Produces match scores, strengths, gaps, and
hiring recommendations for each candidate.

Bias Mitigation:
    The preprocessing pipeline anonymizes resumes by stripping email addresses,
    phone numbers, and candidate names (first-line heuristic) to reduce
    unconscious bias during LLM evaluation. This is a lightweight, regex-based
    approach suitable for an MVP.

Usage:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import json
import os
import re
from typing import Optional

import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# Document parsers
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file's raw bytes using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file's raw bytes using python-docx."""
    from docx import Document
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Route to the correct parser based on file extension."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in ("docx", "doc"):
        return extract_text_from_docx(file_bytes)
    else:
        # Fall back: try to decode as plain text
        return file_bytes.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Text cleaning & anonymization
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize whitespace and strip common header/footer noise."""
    # Collapse multiple blank lines / spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Remove page numbers like "Page 1 of 3"
    text = re.sub(r"(?i)page\s+\d+\s*(of\s+\d+)?", "", text)
    return text.strip()


def anonymize_text(text: str) -> str:
    """
    Strip personally identifiable information to reduce bias.

    Removes:
        - Email addresses
        - Phone numbers (various formats)
        - The first non-empty line (often the candidate's name)

    NOTE: This is a lightweight, regex-based heuristic suitable for an MVP.
    A production system would use NER-based PII detection.
    """
    # Remove emails
    text = re.sub(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    # Remove phone numbers (international & domestic patterns)
    text = re.sub(
        r"(\+?\d{1,3}[\s\-.]?)?\(?\d{2,4}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{3,4}",
        "[PHONE]",
        text,
    )
    # Remove LinkedIn / GitHub URLs (optional PII)
    text = re.sub(r"https?://(?:www\.)?(?:linkedin|github)\.com/\S+", "[PROFILE_URL]", text)
    # Remove the first non-empty line (likely the candidate's name)
    lines = text.split("\n")
    cleaned_lines = []
    name_removed = False
    for line in lines:
        if not name_removed and line.strip():
            name_removed = True          # skip this line
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def truncate_text(text: str, max_chars: int = 6000) -> str:
    """Prevent token overflow — 6000 chars ≈ ~1500 tokens, safe headroom."""
    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[Resume truncated for evaluation]"
    return text


# ---------------------------------------------------------------------------
# LLM integration
# ---------------------------------------------------------------------------

# System prompt — separated from user content for better Llama performance
_SYSTEM_PROMPT = (
    "You are an expert technical recruiter and HR analyst. "
    "You evaluate resumes with precision and cite specific evidence. "
    "You NEVER fabricate gaps or strengths — every point must be "
    "directly supported by content in the resume. "
    "You always respond with valid JSON only."
)


def call_llm(messages: list[dict]) -> str:
    """
    Send messages to the Groq API (Llama 3.3 70B) and return the raw
    text response. Forces JSON output via response_format.

    Args:
        messages: list of {"role": ..., "content": ...} dicts.

    Authentication: reads GROQ_API_KEY from the environment.
    Fallback: if the API call fails for any reason the function returns
    a safe default JSON string so the rest of the app never crashes.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("[call_llm] Missing GROQ_API_KEY environment variable.")
        return json.dumps({
            "match_score": 0,
            "strengths": ["Configuration error"],
            "gaps": ["GROQ_API_KEY environment variable is not set."],
            "recommendation": "Not Fit",
            "reasoning": "Missing API configuration.",
        })

    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.1,
            max_completion_tokens=1024,
            top_p=1,
            response_format={"type": "json_object"},
        )
        return completion.choices[0].message.content

    except Exception as exc:
        print(f"[call_llm] Groq API error: {exc}")
        # Return a safe fallback so the pipeline never crashes
        return json.dumps({
            "match_score": 0,
            "strengths": ["Unable to evaluate — API error"],
            "gaps": ["LLM call failed; please check API key or rate limits"],
            "recommendation": "Not Fit",
            "reasoning": f"Evaluation could not be completed: {exc}",
        })


def build_evaluation_prompt(
    job_description: str,
    resume_text: str,
    used_scores: Optional[list] = None,
) -> str:
    """
    Construct a structured prompt that asks the LLM to evaluate a resume
    against a job description and return strict JSON.

    Args:
        used_scores: scores already given to earlier candidates in this session.
                     Embedded in the prompt as forbidden values.
    """
    if used_scores:
        forbidden = ", ".join(str(s) for s in sorted(used_scores))
        uniqueness_rule = (
            f"- UNIQUENESS: The following scores are ALREADY TAKEN by other "
            f"candidates and are FORBIDDEN: {forbidden}. "
            f"You MUST pick a different integer. If the candidate would naturally "
            f"score the same, award 1 extra point if evidence is stronger, or "
            f"1 point less if evidence is weaker."
        )
    else:
        uniqueness_rule = (
            "- UNIQUENESS: You are evaluating the first candidate — "
            "no scores are taken yet."
        )

    return f"""You are evaluating a candidate resume against a job description.

=== JOB DESCRIPTION ===
{job_description}

=== CANDIDATE RESUME (ANONYMIZED) ===
{resume_text}

=== EVALUATION INSTRUCTIONS ===
Follow these steps in order before producing your JSON:

STEP 1 — Extract requirements from the JD:
List the hard requirements (must-haves) and soft requirements (nice-to-haves).

STEP 2 — Match against the resume:
For each JD requirement, find direct evidence in the resume. Only mark something
as a gap if there is NO evidence of it anywhere in the resume. If evidence exists,
even partially, it is NOT a gap.

STEP 3 — Score calibration:
- 85–100: Meets almost all hard requirements with strong supporting evidence
- 75–84:  Meets most hard requirements; minor gaps only in secondary skills
- 55–74:  Meets some hard requirements; gaps in 1–2 critical skills
- 40–54:  Meets few requirements; needs significant upskilling
- 0–39:   Largely unqualified for the role

STEP 4 — Produce JSON output.

=== REQUIRED JSON OUTPUT ===
Respond with ONLY a valid JSON object, no markdown, no extra text.

{{
    "match_score": <integer 0-100>,
    "strengths": [
        "<strength with specific evidence from resume — e.g. 'Built LangChain agentic pipeline at Sarvam AI internship'>",
        "<strength 2>",
        "<optional strength 3>"
    ],
    "gaps": [
        "<gap — only if NO evidence found in resume — e.g. 'No mention of cloud deployment experience'>",
        "<gap 2 — required even for strong candidates: reflect growth areas or JD skills not explicitly demonstrated>"
    ],
    "recommendation": "<Strong Fit | Moderate Fit | Not Fit>",
    "reasoning": "<2-3 sentences explaining the score. Mention the strongest evidence for and the most critical gap against hiring.>",
    "tiebreaker_note": "<one sentence: what would make this candidate stand out above a peer with the same score>"
}}

STRICT RULES:
- A gap must NOT be listed if ANY evidence addressing it appears in the resume.
- "gaps" must always contain exactly 2 items minimum. For strong candidates, gaps should reflect growth areas or JD skills not explicitly demonstrated — not fabricated weaknesses.
- Strengths must cite a specific project, role, or skill from the resume — not generic statements.
- match_score must be consistent with the recommendation:
  Strong Fit = 85+, Moderate Fit = 55–84, Not Fit = below 55.
{uniqueness_rule}
- Output ONLY the JSON object."""



def parse_llm_response(raw: str) -> Optional[dict]:
    """
    Safely parse the LLM's JSON response.
    Handles common issues like markdown code fences wrapping the JSON.
    """
    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # Remove opening fence (possibly ```json)
        cleaned = re.sub(r"^```[a-z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        # Validate required keys (tiebreaker_note is optional — add default if missing)
        required = {"match_score", "strengths", "gaps", "recommendation", "reasoning"}
        if required.issubset(data.keys()):
            if "tiebreaker_note" not in data:
                data["tiebreaker_note"] = ""
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def normalize_evaluation(result: dict, used_scores: list) -> dict:
    """
    Enforce two invariants that the LLM often violates:

    1. Score ↔ recommendation consistency:
       Strong Fit  = 85-100, Moderate Fit = 55-84, Not Fit = 0-54.
       If the LLM says score=82 but recommendation='Not Fit', we correct
       the recommendation to 'Moderate Fit'. The score is the ground truth.

    2. Score uniqueness:
       If this candidate's score collides with a previously assigned score,
       bump it by +1 (or -1 if at ceiling) to guarantee every rank is distinct.
       This is a pure Python guarantee — no LLM cooperation required.
    """
    score = int(result["match_score"])

    # ── Fix score uniqueness ───────────────────────────────────────
    # Keep nudging until we find a free slot
    direction = +1
    while score in used_scores:
        score += direction
        # Clamp to [0, 100] and flip direction if we hit a wall
        if score > 100:
            score -= 2          # step back and go the other way
            direction = -1
        elif score < 0:
            score += 2
            direction = +1
    result["match_score"] = score

    # ── Fix recommendation ↔ score mismatch ──────────────────────
    if score >= 85:
        result["recommendation"] = "Strong Fit"
    elif score >= 55:
        result["recommendation"] = "Moderate Fit"
    else:
        result["recommendation"] = "Not Fit"

    return result


def evaluate_resume(job_description: str, resume_text: str, used_scores: Optional[list] = None) -> dict:
    """
    Evaluate a single resume against the job description.

    Args:
        used_scores: scores already assigned to previous candidates in this run.
            Used both to inform the LLM prompt AND to post-process the result
            so that ties are resolved and recommendations are consistent.

    Returns:
        dict with keys: match_score, strengths, gaps, recommendation, reasoning
    """
    if used_scores is None:
        used_scores = []

    # Truncate to prevent silent token overflow
    resume_text = truncate_text(resume_text)
    prompt = build_evaluation_prompt(job_description, resume_text, used_scores=used_scores)

    # Build messages with system prompt split out
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    # First attempt
    raw = call_llm(messages)
    result = parse_llm_response(raw)
    if result:
        return normalize_evaluation(result, used_scores)

    # Retry with multi-turn correction (token-efficient — no prompt duplication)
    retry_messages = messages + [
        {"role": "assistant", "content": raw},
        {
            "role": "user",
            "content": (
                "That was not valid JSON. Reply ONLY with the JSON object, "
                "no other text."
            ),
        },
    ]
    raw = call_llm(retry_messages)
    result = parse_llm_response(raw)
    if result:
        return normalize_evaluation(result, used_scores)

    # Fallback: return a default structure so the app never crashes
    fallback_score = 0
    while fallback_score in used_scores:
        fallback_score += 1
    return {
        "match_score": fallback_score,
        "strengths": ["Unable to evaluate"],
        "gaps": ["LLM response could not be parsed"],
        "recommendation": "Not Fit",
        "reasoning": "Evaluation failed due to LLM response parsing error.",
        "tiebreaker_note": "",
    }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def format_list_as_bullets(items: list) -> str:
    """Format a list of strings as bullet points for display."""
    return "\n".join(f"• {item}" for item in items)


def build_results_dataframe(results: list[dict]) -> pd.DataFrame:
    """
    Compile evaluation results into a ranked DataFrame.

    Columns match the assignment's required outputs:
        candidate_id, match_score, strengths, gaps, recommendation, rank
    """
    df = pd.DataFrame(results)
    # Primary sort: match_score desc. Secondary: candidate_id asc (deterministic tiebreaker)
    df = df.sort_values(
        ["match_score", "candidate_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)
    # Reorder columns to match assignment requirements
    cols = ["rank", "candidate_id", "match_score", "strengths", "gaps", "recommendation"]
    # Keep reasoning as a hidden detail column
    return df[cols + ["reasoning"]]


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="AI Resume Screener",
        page_icon="📄",
        layout="wide",
    )

    # ── Custom styling ─────────────────────────────────────────────
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0;
        }
        .sub-header {
            color: #6b7280;
            font-size: 1.05rem;
            margin-top: 0;
        }
        .metric-card {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            border-left: 4px solid #667eea;
        }
        .ethics-note {
            background: #fffbeb;
            border: 1px solid #fbbf24;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-size: 0.9rem;
            color: #92400e;
        }
        div[data-testid="stExpander"] {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ─────────────────────────────────────────────────────
    st.markdown('<p class="main-header">📄 AI Resume Screening System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">'
        "Upload a Job Description and candidate resumes to get AI-powered "
        "screening results with match scores, strengths, gaps, and recommendations."
        "</p>",
        unsafe_allow_html=True,
    )

    st.write("")  # spacer

    # ── Input section ──────────────────────────────────────────────
    col_jd, col_upload = st.columns([1, 1])

    with col_jd:
        st.subheader("📋 Job Description")
        job_description = st.text_area(
            "Paste the full Job Description here",
            height=300,
            placeholder=(
                "e.g. We are looking for a Data Analyst with 2+ years of "
                "experience in SQL, Python, and data visualization tools…"
            ),
        )

    with col_upload:
        st.subheader("📎 Candidate Resumes")
        uploaded_files = st.file_uploader(
            "Upload 5–10 resumes (PDF or DOCX)",
            type=["pdf", "docx", "doc"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            st.info(f"✅ {len(uploaded_files)} file(s) uploaded")

    st.divider()

    # ── Screening button ───────────────────────────────────────────
    can_run = bool(job_description and job_description.strip() and uploaded_files)
    if st.button("🚀 Screen Resumes", disabled=not can_run, type="primary", use_container_width=True):
        _run_screening(job_description, uploaded_files)

    # ── Show cached results if available (persist across widget interactions)
    elif "results_df" in st.session_state:
        _display_results(st.session_state["results_df"])


def _run_screening(job_description: str, uploaded_files: list):
    """Execute the full screening pipeline, cache results, and display them."""

    results = []
    used_scores: list = []        # tracks assigned scores — guarantees uniqueness
    progress = st.progress(0, text="Starting resume screening…")
    total = len(uploaded_files)

    for idx, f in enumerate(uploaded_files):
        progress.progress(
            (idx) / total,
            text=f"Processing {f.name} ({idx + 1}/{total})…",
        )

        # 1. Extract text
        raw_text = extract_text(f.name, f.read())

        # 2. Clean + anonymize
        cleaned = clean_text(raw_text)
        anonymized = anonymize_text(cleaned)

        # 3. Evaluate via LLM (used_scores passed in so duplicates are resolved)
        evaluation = evaluate_resume(job_description, anonymized, used_scores=used_scores)

        # 4. Record this score so the next candidate can't reuse it
        used_scores.append(evaluation["match_score"])

        # 5. Store result
        candidate_id = f.name.rsplit(".", 1)[0]  # filename without extension
        results.append({
            "candidate_id": candidate_id,
            "match_score": evaluation["match_score"],
            "strengths": evaluation["strengths"],
            "gaps": evaluation["gaps"],
            "recommendation": evaluation["recommendation"],
            "reasoning": evaluation["reasoning"],
            "tiebreaker_note": evaluation.get("tiebreaker_note", ""),
        })

    progress.progress(1.0, text="✅ Screening complete!")

    # ── Build DataFrame and cache in session state ─────────────
    df = build_results_dataframe(results)
    st.session_state["results_df"] = df

    # ── Display results ────────────────────────────────────────
    _display_results(df)


def _display_results(df: pd.DataFrame):
    """Render screening results — used by both fresh runs and cached state."""

    # ── Summary metrics ────────────────────────────────────────
    st.subheader("📊 Screening Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Candidates", len(df))
    m2.metric("Avg Score", f"{df['match_score'].mean():.0f}")
    strong   = len(df[df["recommendation"] == "Strong Fit"])
    moderate = len(df[df["recommendation"] == "Moderate Fit"])
    not_fit  = len(df[df["recommendation"] == "Not Fit"])
    m3.metric("🟢 Strong Fit", strong)
    m4.metric("🟡 Moderate Fit", moderate)
    m5.metric("🔴 Not Fit", not_fit)

    # ── Results table ──────────────────────────────────────────
    st.subheader("🏆 Candidate Rankings")

    # Prepare a display-friendly version
    display_df = df.copy()
    display_df["strengths"] = display_df["strengths"].apply(
        lambda x: " | ".join(x) if isinstance(x, list) else x
    )
    display_df["gaps"] = display_df["gaps"].apply(
        lambda x: " | ".join(x) if isinstance(x, list) else x
    )
    # Color-code recommendations
    def color_rec(val):
        colors = {
            "Strong Fit": "background-color: #dcfce7; color: #166534",
            "Moderate Fit": "background-color: #fef9c3; color: #854d0e",
            "Not Fit": "background-color: #fee2e2; color: #991b1b",
        }
        return colors.get(val, "")

    st.dataframe(
        display_df[["rank", "candidate_id", "match_score", "strengths", "gaps", "recommendation"]]
        .style.map(color_rec, subset=["recommendation"]),
        use_container_width=True,
        hide_index=True,
    )

    # ── Detailed reasoning (expandable) ────────────────────────
    st.subheader("🔍 Detailed Analysis")
    for _, row in df.iterrows():
        rec_emoji = {"Strong Fit": "🟢", "Moderate Fit": "🟡", "Not Fit": "🔴"}.get(
            row["recommendation"], "⚪"
        )
        with st.expander(
            f"{rec_emoji} Rank #{row['rank']} — {row['candidate_id']}  "
            f"(Score: {row['match_score']})"
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ Strengths**")
                for s in row["strengths"]:
                    st.markdown(f"- {s}")
            with c2:
                st.markdown("**⚠️ Gaps**")
                for g in row["gaps"]:
                    st.markdown(f"- {g}")
            st.markdown(f"**📝 Reasoning:** {row['reasoning']}")
            st.markdown(f"**📌 Recommendation:** {rec_emoji} {row['recommendation']}")
            if row.get("tiebreaker_note"):
                st.info(f"💡 **Tiebreaker:** {row['tiebreaker_note']}")

    # ── CSV download ───────────────────────────────────────────
    st.subheader("💾 Export Results")
    csv_df = df.copy()
    csv_df["strengths"] = csv_df["strengths"].apply(
        lambda x: "; ".join(x) if isinstance(x, list) else x
    )
    csv_df["gaps"] = csv_df["gaps"].apply(
        lambda x: "; ".join(x) if isinstance(x, list) else x
    )
    # Reorder: put short readable columns first so Excel doesn't cut off reasoning
    csv_cols = ["rank", "candidate_id", "match_score", "recommendation",
                "reasoning", "tiebreaker_note", "strengths", "gaps"]
    csv_df = csv_df[[c for c in csv_cols if c in csv_df.columns]]
    csv_data = csv_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv_data,
        file_name="resume_screening_results.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
