# Approach Explanation (for Assessment Submission)

## System Design — AI Resume Screening

I built this solution as a **single-file Streamlit web application** that follows a robust **inputs → processing → outputs** pipeline. My goal was to build a highly reliable MVP that addresses common LLM pitfalls like hallucinated gaps, tied scores, and token truncation.

**Inputs:** The user pastes a Job Description and uploads 5–10 candidate resumes (PDF or DOCX format) through a clean web interface.

**Processing Pipeline:**
1. **Extraction & Bias Mitigation:** Resumes are parsed using `pypdf` and `python-docx`. The text is cleaned and truncated at 6000 characters to prevent silent API token overflow. To reduce unconscious bias, a regex-based anonymization step strips PII (emails, phones, URLs, and names) so the LLM evaluates pure skills and experience.
2. **LLM Evaluation (Groq + Llama 3.3 70B):** I separated the System Prompt (role definition) from the User Prompt to maximize instruction adherence. Instead of a naive prompt, I implemented a strict 4-step reasoning framework (Extract JD → Match evidence → Calibrate score → Output JSON) that forces the LLM to cite specific textual evidence. The API is forced into JSON mode, and if parsing fails, a token-efficient multi-turn retry is executed instead of resending the full context window.
3. **Score Normalization & Tiebreaking (Python-level):** LLMs struggle with consistency across independent API calls. To fix this, I built a Python `normalize_evaluation` layer. It tracks previously assigned scores and passes them to subsequent LLM prompts as "forbidden values." If the LLM still outputs a duplicate score, the Python logic automatically bumps it by ±1 to guarantee mathematical uniqueness. It also enforces that the LLM's text recommendation (Strong Fit: 85-100, Moderate Fit: 55-84, Not Fit: 0-54) strictly matches the integer score.
4. **Aggregation:** Results are compiled into a pandas DataFrame, sorted by match score, and assigned a deterministic 1-to-N ranking.

**Outputs:** A 5-metric summary dashboard, a ranked results table with color coding, and expandable per-candidate analysis blocks detailing strengths, gaps, reasoning, and a unique `tiebreaker_note`. A 1-click CSV export provides the final structured artifact.

**Design Philosophy & Security:** This is a production-minded MVP focused on clarity—no over-engineering. The app uses `python-dotenv` to securely load the `GROQ_API_KEY` from a `.env` file (ignored by git) to prevent credential leakage.

**Tools Used:** Python, Streamlit, pandas, pypdf, python-docx, python-dotenv, Groq API.
