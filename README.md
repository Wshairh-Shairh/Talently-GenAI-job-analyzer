Talently 🧭 — Multi-Agent GenAI Job Analyzer + CV Matcher
========================================================

Talently is a Streamlit app that scrapes a job posting URL, extracts structured job facts with AI, generates strategic hiring/career insights, and (optionally) matches an uploaded CV against the job with a clear percentage score and recommendations.

Key idea:
- Agent 1 (Extractor) focuses on accurate extraction (deterministic).
- Agent 2 (Counselor) focuses on strategic advice (creative).
- Agent 3 (Validator) runs only when needed to reduce token usage.
- Agent 4 (CV Matcher) compares CV ↔ job and outputs a match score, gaps, strengths, and apply/improve guidance.

------------------------------------------------------------
Features
------------------------------------------------------------
✅ Job URL analysis
- Scrapes and cleans job page content (BeautifulSoup)
- Extracts: title, company, seniority, work mode (Remote/Hybrid/Onsite), location, salary range (if present)
- Extracts: responsibilities, benefits, tech stack, red flags (severity + category)
- Generates: short summary + job description quality score (0–100)

✅ CV upload + matching
- Upload CV as PDF / DOCX / TXT
- AI extracts candidate seniority, location (if explicit)
- Match score (0–100) based on skills/stack fit, responsibilities alignment, seniority fit
- Location compatibility:
  - Remote ⇒ “Not applicable”
  - Hybrid/Onsite ⇒ “Near” only if same city + country, else “Far”
- Recommendations:
  - <80% ⇒ improvement advice
  - ≥80% ⇒ recommend applying

✅ Multi-agent pipeline (robust + modular)
- Extractor → (Conditional Validator) → Counselor → (Optional CV Matcher)

✅ Token cost controls (important)
- Model-per-agent config
- Auto model downgrade on 429 (rate limit)
- Token budget guardrails (input clamping)
- Validator only runs when extraction looks weak

✅ Batch mode
- Paste multiple URLs and scan the market
- Compare jobs by score, seniority, and red flags

------------------------------------------------------------
Tech Stack
------------------------------------------------------------
- Streamlit (UI)
- Groq (LLM inference)
- instructor + Pydantic (strict structured outputs)
- BeautifulSoup (scraping)
- pandas (batch table)
- pypdf (PDF CV text extraction)
- python-docx (DOCX CV text extraction)

------------------------------------------------------------
Project Structure (suggested)
------------------------------------------------------------
.
├── main.py                 # Talently Streamlit app
├── requirements.txt
├── .env                    # local only (not committed)
└── README.txt (or README.md)

------------------------------------------------------------
Requirements
------------------------------------------------------------
Python 3.10+ recommended.

Create a virtual environment (optional but recommended):
  python -m venv .venv
  .venv\Scripts\activate        (Windows)
  source .venv/bin/activate     (macOS/Linux)

Install dependencies:
  pip install -r requirements.txt

------------------------------------------------------------
Environment Variables
------------------------------------------------------------
Create a .env file in the project root:

  GROQ_API_KEY=your_groq_key_here

For Streamlit Cloud:
- Add GROQ_API_KEY to Streamlit “Secrets”.

------------------------------------------------------------
Run the App
------------------------------------------------------------
  streamlit run main.py

Open the local URL shown in the terminal (usually http://localhost:8501).

------------------------------------------------------------
How to Use
------------------------------------------------------------
1) Paste a job posting URL (prefer a single job page, not a search/listing page).
2) (Optional) Upload your CV (PDF/DOCX/TXT).
3) Click “Analyze Job”.
4) Review:
   - Job summary, quality score, tech stack, benefits, red flags
   - CV match score + recommendation (apply vs improve)
   - Strategic advice (market fit, interview questions, salary negotiation)

Batch:
- Paste multiple job URLs (one per line) in “Market Scan (Batch)” and scan.

------------------------------------------------------------
Model Strategy (built-in)
------------------------------------------------------------
Talently uses a model-per-agent configuration:

- Extractor: llama-3.1-8b-instant (fast + cheap + deterministic)
- Counselor: mixtral-8x7b-32768 (strong reasoning + better creativity)
- Validator: llama-3.1-8b-instant (runs only when needed)
- CV Matcher: mixtral-8x7b-32768 (good matching + explanation)

Automatic downgrade:
- If a model hits rate limits (429), Talently automatically retries with a fallback model.

Token guardrails:
- Job text and CV text are clamped to prevent huge requests and reduce cost.

------------------------------------------------------------
Common Issues
------------------------------------------------------------
1) “No tech stack found”
- Make sure you’re using a single job posting URL, not a search results page.
- Some sites hide content behind scripts; scraping may return thin text.

2) 429 Rate limit / token limit reached
- The app will auto-downgrade models, but you may still hit daily limits on free tiers.
- Reduce job page size (max_chars) or rely on smaller models more aggressively.

3) Missing packages
- Install requirements:
  pip install -r requirements.txt

------------------------------------------------------------
Recommended requirements.txt
------------------------------------------------------------
streamlit
requests
beautifulsoup4
pandas
python-dotenv
pydantic
groq
instructor
pypdf
python-docx

------------------------------------------------------------
Roadmap Ideas
------------------------------------------------------------
- Site-specific scraping adapters (LinkedIn/Indeed)
- Cache results per URL to avoid re-calling LLMs
- Add “CV optimization” export (PDF/DOCX)
- Add job-to-job comparisons and ranking filters

------------------------------------------------------------
License
------------------------------------------------------------
Choose a license for GitHub (MIT is common for projects like this).

------------------------------------------------------------
Credits
------------------------------------------------------------
Built with Streamlit + Groq + Pydantic/instructor.
Talently 🧭 turns messy job pages into structured intelligence and actionable recommendations.
