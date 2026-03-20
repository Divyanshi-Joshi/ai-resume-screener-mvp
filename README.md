# AI Resume Screening System — MVP

A Streamlit-based web application that screens multiple candidate resumes against a Job Description using LLM-powered evaluation.

The system produces match scores, strengths, gaps, and categorical hiring recommendations (Strong Fit, Moderate Fit, Not Fit) for each candidate. It is designed with robust evaluation frameworks to resist LLM hallucinations, enforce score uniqueness, and mitigate unconscious bias.

## Features

- **Document Parsing:** Extracts text from PDF and DOCX files automatically.
- **Bias Mitigation:** Pre-processes resumes to strip personally identifiable information (emails, phone numbers, profile URLs, candidate names) before sending them to the LLM.
- **Advanced LLM Evaluation:** Uses a segmented 4-step prompt architecture (with separated System and User roles) to force the LLM to ground all "gaps" and "strengths" in actual text evidence.
- **Python-Level Normalization:** Post-processes LLM outputs to guarantee score deduplication (resolving tied scores) and enforce strict mathematical consistency between scores and category labels.
- **Token-Efficient Retries:** If the LLM generates invalid JSON, the app executes a multi-turn correction to fix it without resending the entire context window.
- **Export Options:** Generates a downloadable CSV with structured candidate rankings.

## Project Structure

```text
.
├── app.py                # Main Streamlit application
├── requirements.txt      # Python dependencies
├── approach.md           # Explanation of system design and methodology
├── .env.example          # Template for environment variables
├── README.md             # This file
└── example_usage/        # Directory containing sample inputs and outputs
    ├── data/             # Sample candidate resumes and Job Description
    └── Output/           # Exported CSV results and UI screenshots
```

## Setup & Installation

**1. Clone or download the repository.**

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Configure your API Key:**
Rename `.env.example` to `.env` (or create a new `.env` file) and add your Groq API key:
```env
GROQ_API_KEY=your_actual_key_here
```

## Running the Application

Launch the app locally:
```bash
python -m streamlit run app.py
```
*(Note: If `streamlit run app.py` is not recognized on Windows, the `python -m` method above safely bypasses PATH issues).*

The application will open in your default web browser. 

## Usage

1. Paste a Job Description into the designated text area.
2. Upload 5–10 candidate resumes (PDF or DOCX format).
3. Click **Screen Resumes**.
4. Review the dashboard metrics, color-coded ranked results, and expandable detailed analysis (strengths, gaps, reasoning, and tiebreaker notes).
5. Export the findings as a CSV file.

## Example Output

Here are visualizations of the system in action, showcasing the summary metrics, the ranked candidate table, and the deeper analysis for an individual candidate.

### Summary Metrics
![Summary Metrics](example_usage/Output/Output_img.png)

### Ranked Candidate Results
![Ranking Table](example_usage/Output/table.png)

### Detailed Reasoning & Strengths/Gaps
![Detailed Candidate Analysis - Part 1](example_usage/Output/Output_img2.png)

![Detailed Candidate Analysis - Part 2](example_usage/Output/Output_img3.png)
