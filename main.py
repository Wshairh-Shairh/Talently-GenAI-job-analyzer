import streamlit as st
import os
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
import instructor
from groq import Groq
from dotenv import load_dotenv

# ==============================================================================
# 1. SETUP & SECURITY
# ==============================================================================
st.set_page_config(page_title="Talently", page_icon="🧭", layout="wide")

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Streamlit Cloud fallback
if not api_key and "GROQ_API_KEY" in st.secrets:
    api_key = st.secrets["GROQ_API_KEY"]

if not api_key:
    st.error("⛔ CRITICAL ERROR: Missing `GROQ_API_KEY`.")
    st.info("Create a `.env` file and add: GROQ_API_KEY=your_key_here")
    st.stop()

client = instructor.from_groq(Groq(api_key=api_key), mode=instructor.Mode.TOOLS)

# Sidebar
with st.sidebar:
    st.header("🧭 Talently - Talent Intelligence")
    st.success("✅ API key securely loaded")
    st.markdown("---")
  

# ==============================================================================
# 2. LEVEL 1: DATA MODELS (Pydantic contracts)
# ==============================================================================

RedFlagSeverity = Literal["low", "medium", "high"]
RedFlagCategory = Literal["toxicity", "vague", "unrealistic"]
WorkMode = Literal["Remote", "Hybrid", "Onsite", "Unclear"]

class SalaryRange(BaseModel):
    min: Optional[int] = Field(None, description="Minimum salary if present")
    max: Optional[int] = Field(None, description="Maximum salary if present")
    currency: Optional[str] = Field(None, description="Currency (EUR, USD, RON...)")

class Location(BaseModel):
    city: Optional[str] = Field(None, description="City if present")
    country: Optional[str] = Field(None, description="Country if present")
    is_remote: bool = Field(False, description="True only for fully remote roles (not hybrid)")

class RedFlag(BaseModel):
    text: str = Field(..., description="Red flag description")
    severity: RedFlagSeverity = Field(..., description="low/medium/high")
    category: RedFlagCategory = Field(..., description="toxicity/vague/unrealistic")

class JobAnalysis(BaseModel):
    role_title: str = Field(..., description="Standardized job title")
    company_name: Optional[str] = Field(None, description="Company name")
    seniority: Literal["Intern", "Junior", "Mid", "Senior", "Lead", "Architect", "Unclear"] = Field(
        ..., description="Inferred seniority"
    )

    work_mode: WorkMode = Field(..., description="Remote/Hybrid/Onsite/Unclear")
    location: Location = Field(..., description="Structured location object")
    salary: Optional[SalaryRange] = Field(None, description="Salary range if present")

    match_score: int = Field(..., ge=0, le=100, description="0-100: job description quality score")
    tech_stack: List[str] = Field(default_factory=list, description="Technologies")
    benefits: List[str] = Field(default_factory=list, description="Benefits if explicitly present")
    responsibilities: List[str] = Field(default_factory=list, description="Responsibilities if present")

    red_flags: List[RedFlag] = Field(default_factory=list, description="Categorized red flags")
    summary: str = Field(..., description="Short summary (max 2 sentences)")

    # kept in model (as you had it) but NOT displayed in UI per your request
    consistency_warnings: List[str] = Field(default_factory=list, description="Cross-field warnings")

    @classmethod
    def _office_signal_keywords(cls) -> List[str]:
        return [
            "on-site", "onsite", "in office", "office", "commute", "relocation",
            "hybrid", "from our office", "at our office", "headquarters", "hq",
            "presence required", "must be in", "must live in", "work from office"
        ]

# Pydantic v2 uses model_validator; v1 uses root_validator.
try:
    from pydantic import model_validator  # type: ignore

    class JobAnalysis(JobAnalysis):  # extend with v2 validator
        @model_validator(mode="after")
        def validate_remote_vs_office(self):
            if self.location and self.location.is_remote:
                blob = " ".join(
                    [self.summary] + self.responsibilities + self.benefits + [rf.text for rf in self.red_flags]
                ).lower()
                hits = [kw for kw in self._office_signal_keywords() if kw in blob]
                if hits:
                    self.consistency_warnings.append(
                        f"is_remote=True but office/hybrid signals found: {sorted(set(hits))}"
                    )
            return self

except Exception:
    from pydantic import root_validator  # type: ignore

    class JobAnalysis(JobAnalysis):  # extend with v1 validator
        @root_validator
        def validate_remote_vs_office(cls, values):
            loc: Location = values.get("location")
            if loc and loc.is_remote:
                summary = (values.get("summary") or "").lower()
                resp = " ".join(values.get("responsibilities") or []).lower()
                ben = " ".join(values.get("benefits") or []).lower()
                rf = " ".join([getattr(x, "text", "") for x in (values.get("red_flags") or [])]).lower()
                blob = " ".join([summary, resp, ben, rf])
                hits = [kw for kw in cls._office_signal_keywords() if kw in blob]
                if hits:
                    warnings = values.get("consistency_warnings") or []
                    warnings.append(f"is_remote=True but office/hybrid signals found: {sorted(set(hits))}")
                    values["consistency_warnings"] = warnings
            return values

# ==============================================================================
# 3. LEVEL 2: MULTI-AGENT MODELS
# ==============================================================================

class RawExtraction(BaseModel):
    role_title: str
    company_name: Optional[str] = None
    seniority: Literal["Intern", "Junior", "Mid", "Senior", "Lead", "Architect", "Unclear"]

    work_mode: WorkMode
    location: Location
    salary: Optional[SalaryRange] = None

    tech_stack: List[str] = Field(default_factory=list)
    benefits: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)

    red_flags: List[RedFlag] = Field(default_factory=list)
    match_score: int = Field(..., ge=0, le=100, description="0-100: job description quality score")
    summary: str = Field(..., description="Short summary (max 2 sentences)")

class StrategicAdvice(BaseModel):
    market_fit: str = Field(..., description="Strategic commentary based on extracted facts")
    interview_questions: List[str] = Field(default_factory=list)
    salary_negotiation: List[str] = Field(default_factory=list)
    risk_notes: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)

class ValidationReport(BaseModel):
    is_consistent: bool
    issues: List[str] = Field(default_factory=list)
    suggested_fixes: List[str] = Field(default_factory=list)

class CvJobMatch(BaseModel):
    candidate_seniority: Literal["Intern", "Junior", "Mid", "Senior", "Lead", "Architect", "Unclear"]
    candidate_location: Optional[str] = Field(None, description="Candidate location as 'City, Country' if found")
    location_distance: Literal["Near", "Far", "Not applicable", "Unknown"]

    matching_score: int = Field(..., ge=0, le=100)
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)

    cv_improvement_advice: Optional[List[str]] = None
    recommendation: Literal[
        "Strongly recommend applying",
        "Recommend applying",
        "Improve CV before applying",
        "Not recommended at this time"
    ]
    recommendation_reason: str

# ==============================================================================
# 4. UTILS - SCRAPER + CV TEXT EXTRACTOR + LOCATION DISTANCE
# ==============================================================================

def scrape_clean_job_text(url: str, max_chars: int = 8000) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=12)
        if response.status_code != 200:
            return f"Error: Status code {response.status_code}"

        soup = BeautifulSoup(response.content, "html.parser")

        for junk in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
            junk.decompose()

        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text)
        return text[:max_chars]

    except Exception as e:
        return f"Scraping Error: {str(e)}"

def extract_cv_text(file) -> str:
    if file is None:
        return ""
    filename = file.name.lower()

    if filename.endswith(".txt"):
        try:
            return file.read().decode("utf-8", errors="ignore")
        except Exception as e:
            return f"CV Parse Error (TXT): {e}"

    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(file)
            return "\n".join([(p.extract_text() or "") for p in reader.pages]).strip()
        except Exception as e:
            return f"CV Parse Error (PDF): {e}"

    if filename.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(file)
            return "\n".join([p.text for p in doc.paragraphs]).strip()
        except Exception as e:
            return f"CV Parse Error (DOCX): {e}"

    return "CV Parse Error: Unsupported format (use PDF, DOCX, or TXT)."

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def parse_city_country(location_str: Optional[str]):
    if not location_str:
        return (None, None)
    parts = [p.strip() for p in location_str.split(",") if p.strip()]
    if len(parts) != 2:
        return (None, None)
    return (_norm(parts[0]), _norm(parts[1]))

def compute_location_distance(work_mode: WorkMode, job_loc: Location, candidate_location_str: Optional[str]) -> Literal["Near", "Far", "Not applicable", "Unknown"]:
    if work_mode == "Remote" or (job_loc and job_loc.is_remote):
        return "Not applicable"
    if work_mode not in ("Hybrid", "Onsite"):
        return "Unknown"
    if not (job_loc and job_loc.city and job_loc.country):
        return "Unknown"
    cand_city, cand_country = parse_city_country(candidate_location_str)
    if not cand_city or not cand_country:
        return "Unknown"
    return "Near" if (_norm(job_loc.city) == cand_city and _norm(job_loc.country) == cand_country) else "Far"

# ==============================================================================
# 5. AI SERVICE LAYER — MULTI-AGENT PIPELINE
# ==============================================================================

def agent_extractor(job_text: str) -> RawExtraction:
    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_model=RawExtraction,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
    "You are Agent 1: 'The Extractor'. Extract only factual information from the job text. "
    "Do not guess.\n\n"
    "Rules:\n"
    "- work_mode must be Remote/Hybrid/Onsite/Unclear.\n"
    "- location.is_remote=True ONLY if fully remote (not hybrid).\n"
    "- If work_mode is Remote: location.city and location.country must be null.\n"
    "- If Hybrid/Onsite: provide city/country if present, otherwise null.\n"
    "- salary: extract min/max/currency only if clearly stated.\n"
    "- tech_stack: list ALL technologies explicitly mentioned (languages, frameworks, libraries, clouds, tools, DBs). "
    "Include ML/DS tools (e.g., PyTorch, TensorFlow, Scikit-learn, Spark, Airflow, MLflow, Docker, Kubernetes). "
    "If a technology is mentioned, it MUST appear in tech_stack.\n"
    "- red_flags must be objects with text, severity (low/medium/high), category (toxicity/vague/unrealistic).\n"
    "- match_score is job description quality 0-100 (clarity, completeness, realism).\n"
    "- summary max 2 sentences.\n"
    "Return ONLY the structured output."
)

            },
            {"role": "user", "content": job_text},
        ],
    )

def agent_validator(job_text: str, extracted: RawExtraction) -> ValidationReport:
    payload = {
        "job_text": job_text[:12000],
        "extraction": extracted.model_dump() if hasattr(extracted, "model_dump") else extracted.dict(),
    }
    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_model=ValidationReport,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Agent 3: 'The Validator'. Verify the extracted facts against the original job text. "
                    "Report inconsistencies, overclaims, or missing critical fields. "
                    "Return ONLY ValidationReport."
                )
            },
            {"role": "user", "content": str(payload)},
        ],
    )

def agent_counselor(extraction: RawExtraction, validation: Optional[ValidationReport]) -> StrategicAdvice:
    inp = {
        "extracted": extraction.model_dump() if hasattr(extraction, "model_dump") else extraction.dict(),
        "validation": (
            validation.model_dump() if validation and hasattr(validation, "model_dump")
            else (validation.dict() if validation else None)
        ),
    }
    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_model=StrategicAdvice,
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Agent 2: 'The Counselor'. You receive factual extracted data (and optional validation issues). "
                    "Generate strategic insights:\n"
                    "- market_fit: role clarity & market alignment (no invented salary benchmarks)\n"
                    "- interview_questions: smart questions based on responsibilities and red flags\n"
                    "- salary_negotiation: tactics depending on whether salary is stated\n"
                    "Return ONLY StrategicAdvice."
                )
            },
            {"role": "user", "content": str(inp)},
        ],
    )

def agent_cv_match(job_analysis: JobAnalysis, cv_text: str) -> CvJobMatch:
    payload = {
        "job": job_analysis.model_dump() if hasattr(job_analysis, "model_dump") else job_analysis.dict(),
        "cv_text": cv_text[:20000],
    }
    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_model=CvJobMatch,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Agent 4: 'The CV Matcher' (IT recruiter + ATS mindset). "
                    "Compare the structured job analysis with the candidate CV text.\n\n"
                    "Rules:\n"
                    "- Extract candidate_seniority.\n"
                    "- Extract candidate_location ONLY if explicit, format as 'City, Country'. Otherwise null.\n"
                    "- Compute matching_score (0-100) based on skills/stack fit, responsibilities fit, seniority fit.\n"
                    "- Provide strengths and gaps lists.\n"
                    "- If matching_score < 80: recommendation 'Improve CV before applying' or 'Not recommended at this time' + cv_improvement_advice.\n"
                    "- If matching_score >= 80: recommendation 'Recommend applying' or 'Strongly recommend applying'.\n"
                    "- location_distance will be filled later by code (set to 'Unknown' for now).\n"
                    "Return ONLY the structured output."
                )
            },
            {"role": "user", "content": str(payload)},
        ],
    )

def run_pipeline(job_text: str, cv_text: Optional[str] = None):
    raw = agent_extractor(job_text)
    validation = agent_validator(job_text, raw)  # backend-only
    advice = agent_counselor(raw, validation)

    analysis = JobAnalysis(
        role_title=raw.role_title,
        company_name=raw.company_name,
        seniority=raw.seniority,
        work_mode=raw.work_mode,
        location=raw.location,
        salary=raw.salary,
        match_score=raw.match_score,
        tech_stack=raw.tech_stack,
        benefits=raw.benefits,
        responsibilities=raw.responsibilities,
        red_flags=raw.red_flags,
        summary=raw.summary,
    )

    match = None
    if cv_text and cv_text.strip():
        match = agent_cv_match(analysis, cv_text)
        match.location_distance = compute_location_distance(
            analysis.work_mode, analysis.location, match.candidate_location
        )
    return analysis, advice, match

# ==============================================================================
# 6. UI - STREAMLIT APP (header + footer + reordered sections)
# ==============================================================================

# ---- Nice header ----
st.markdown(
    """
    <div style="padding:18px 18px 14px 18px;border-radius:16px;background:linear-gradient(135deg,#0f172a,#111827);border:1px solid rgba(255,255,255,0.08)">
      <div style="display:flex;align-items:center;gap:12px">
        <div style="font-size:34px">🧭</div>
        <div>
          <div style="font-size:26px;font-weight:800;color:white;line-height:1">Talently</div>
          <div style="font-size:14px;color:rgba(255,255,255,0.75);margin-top:4px">
            Multi-agent GenAI job analyzer + CV matching 
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")

tab1, tab2 = st.tabs(["🚀 Analyze Job", "📊 Market Scan (Batch)"])

# --- TAB 1: SINGLE LINK + CV UPLOAD ---
with tab1:
    st.subheader("Analyze Job Posting URL")
    url_input = st.text_input("Enter a valid job URL:", placeholder="https://...")

    file = st.file_uploader("Update your CV", type=["pdf", "docx", "txt"])
    cv_text = extract_cv_text(file) if file else ""
    if file:
        if cv_text.startswith("CV Parse Error"):
            st.warning(cv_text)
        elif cv_text.strip():
            st.success(f"✅ CV loaded: {file.name}")
        else:
            st.warning("CV uploaded, but no readable text was found.")

    if st.button("Analyze Job", key="btn_single"):
        if not url_input:
            st.warning("Kindly enter a valid job URL.")
        else:
            with st.spinner("🕷️ Scraping & 🤖 Multi-Agent Analysis..."):
                raw_text = scrape_clean_job_text(url_input)

            if "Error" in raw_text or "Scraping Error" in raw_text:
                st.error(raw_text)
            else:
                try:
                    data, advice, match = run_pipeline(raw_text, cv_text=cv_text)

                    st.divider()
                    col_h1, col_h2 = st.columns([3, 1])
                    with col_h1:
                        st.markdown(f"### {data.role_title}")
                        st.caption(
                            f"Company: **{data.company_name or 'Unknown'}** | "
                            f"Seniority: **{data.seniority}** | "
                            f"Work mode: **{data.work_mode}**"
                        )
                    with col_h2:
                        color = "normal" if data.match_score > 70 else "inverse"
                        st.metric("Quality Score", f"{data.match_score}/100", delta_color=color)

                    c1, c2, c3, c4 = st.columns(4)
                    c1.info(f"**Remote:** {'Yes' if data.location.is_remote else 'No'}")
                    loc_str = f"{data.location.city or '—'}, {data.location.country or '—'}" if (data.location.city or data.location.country) else "—"
                    c2.info(f"**Location:** {loc_str}")
                    if data.salary and (data.salary.min or data.salary.max or data.salary.currency):
                        c3.success(f"**Salary:** {data.salary.min or '—'}–{data.salary.max or '—'} {data.salary.currency or ''}")
                    else:
                        c3.warning("**Salary:** Not stated")
                    c4.success(f"**Tech:** {len(data.tech_stack)}")

                    st.markdown(f"**📝 Summary:** {data.summary}")
                    st.markdown("#### 🛠️ Tech Stack")
                    st.write(", ".join([f"`{tech}`" for tech in data.tech_stack]) if data.tech_stack else "—")

                    if data.benefits:
                        st.markdown("#### 🎁 Benefits")
                        for b in data.benefits:
                            st.write(f"• {b}")

                    if data.red_flags:
                        st.markdown("#### 🚩 Red Flags (categorized)")
                        for rf in data.red_flags:
                            badge = "🔴" if rf.severity == "high" else ("🟠" if rf.severity == "medium" else "🟡")
                            st.warning(f"{badge} **{rf.category}** / *{rf.severity}* — {rf.text}")

                    # ✅ CV MATCH BEFORE STRATEGIC ADVICE
                    st.divider()
                    st.markdown("## 📄 CV Match")
                    if not file:
                        st.info("Upload a CV to get a personalized match score.")
                    elif cv_text.startswith("CV Parse Error") or not cv_text.strip():
                        st.warning("CV uploaded, but it couldn't be parsed into text.")
                    elif match is None:
                        st.warning("CV provided, but match could not be generated.")
                    else:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("CV Match", f"{match.matching_score}%")
                        m2.info(f"Candidate seniority: **{match.candidate_seniority}**")
                        m3.info(f"Candidate location: **{match.candidate_location or '—'}**")
                        m4.info(f"Distance: **{match.location_distance}**")

                        st.markdown("#### ✅ Strengths")
                        for s in match.strengths:
                            st.success(s)

                        st.markdown("#### ⚠️ Gaps")
                        for g in match.gaps:
                            st.warning(g)

                        st.markdown("#### 🧭 Recommendation")
                        st.write(f"**{match.recommendation}**")
                        st.write(match.recommendation_reason)

                        if match.cv_improvement_advice:
                            st.markdown("#### 🛠️ Improve your CV (to reach 80%+)")
                            for tip in match.cv_improvement_advice:
                                st.info(tip)

                    # Strategic Advice (without Risk Notes, Next Steps)
                    st.divider()
                    st.markdown("## 🧠 Strategic Advice")
                    st.markdown("### Market Fit")
                    st.write(advice.market_fit)

                    st.markdown("### Interview Questions")
                    for q in advice.interview_questions:
                        st.write(f"• {q}")

                    st.markdown("### Salary Negotiation")
                    for s in advice.salary_negotiation:
                        st.write(f"• {s}")

                except Exception as e:
                    st.error(f"AI Error: {str(e)}")

# --- TAB 2: BATCH PROCESSING (unchanged logic; just no frontend validator toggle) ---
with tab2:
    st.subheader("📊 Compare multiple jobs")
    urls_text = st.text_area("Paste URLs (one per line):", height=150)

    if st.button("Scan Market", key="btn_batch"):
        urls = [u.strip() for u in urls_text.split("\n") if u.strip()]
        if not urls:
            st.warning("No URLs provided.")
        else:
            results, progress_bar, status_text = [], st.progress(0), st.empty()
            for i, link in enumerate(urls):
                status_text.text(f"Analyzing {i+1}/{len(urls)}...")
                text = scrape_clean_job_text(link)
                if "Error" not in text and "Scraping Error" not in text:
                    try:
                        analysis, advice, match = run_pipeline(text, cv_text=None)
                        results.append({
                            "Role": analysis.role_title,
                            "Company": analysis.company_name or "Unknown",
                            "Seniority": analysis.seniority,
                            "Work mode": analysis.work_mode,
                            "Remote": analysis.location.is_remote,
                            "Location": f"{analysis.location.city or ''} {analysis.location.country or ''}".strip() or "—",
                            "Tech Count": len(analysis.tech_stack),
                            "Quality Score": analysis.match_score,
                            "High RF": sum(1 for rf in analysis.red_flags if rf.severity == "high"),
                        })
                    except:
                        pass
                progress_bar.progress((i + 1) / len(urls))
            status_text.text("Done!")
            if results:
                df = pd.DataFrame(results).sort_values(by="Quality Score", ascending=False)
                st.dataframe(df, use_container_width=True)
                st.bar_chart(df["Seniority"].value_counts())

# ---- Nice footer ----
st.markdown(
    """
    <div style="margin-top:28px;padding:12px 14px;border-radius:12px;border:1px solid rgba(0,0,0,0.08);background:rgba(15,23,42,0.04)">
      <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">
        <div style="font-size:13px;color:rgba(0,0,0,0.65)">
          © Talently • Multi-agent job intelligence
        </div>
        <div style="font-size:13px;color:rgba(0,0,0,0.55)">
          Extractor (deterministic) → Counselor (strategic) → CV Matcher (ATS)
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)
