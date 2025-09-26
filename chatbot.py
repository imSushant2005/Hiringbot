
"""
TalentScout - Hiring Assistant Chatbot (Streamlit)

How it works:
- Greets candidate
- Collects candidate details
- Prompts for tech stack (languages, frameworks, dbs, tools)
- Generates 3-5 tailored technical questions per declared tech item using an LLM (OpenAI)
- Maintains conversation context in st.session_state
- Stores anonymized/simulated candidate info locally in JSON
- Exit keywords: exit, quit, bye, end, stop
"""

import streamlit as st
import os
import json
import time
import hashlib
from typing import List, Dict, Any

# Optional: import openai if available for real LLM calls
try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# ---------- Configuration ----------
EXIT_KEYWORDS = {"exit", "quit", "bye", "end", "stop"}
DATA_FILE = "simulated_submissions.json"
MAX_QUESTIONS_PER_TECH = (3, 5)  # min, max
DEFAULT_MODEL = "gpt-4o-mini"  # change as needed
# -----------------------------------

st.set_page_config(page_title="TalentScout — Hiring Assistant", layout="centered")

# ---------- Helpers ----------
def anonymize_email(email: str) -> str:
    """Return a short hash for email to avoid storing raw PII in demo file."""
    h = hashlib.sha256(email.strip().lower().encode()).hexdigest()
    return h[:16]

def save_submission(simulated_record: dict):
    """Append submission to local JSON (simulated DB)."""
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w") as f:
            json.dump([], f, indent=2)
    with open(DATA_FILE, "r+") as f:
        data = json.load(f)
        data.append(simulated_record)
        f.seek(0)
        json.dump(data, f, indent=2)

def make_system_prompt():
    return (
        "You are TalentScout's Hiring Assistant. Your job is to collect candidate information "
        "and generate technical screening questions tailored to the candidate's declared tech stack. "
        "Be concise, professional, and do not ask any unnecessary personal or sensitive questions. "
        "When asked to generate questions, produce 3-5 questions for EACH technology listed (languages, "
        "frameworks, databases, tools). Keep questions at an appropriate difficulty for the candidate's "
        "experience level (years of experience provided). Provide an explanation for the purpose of each question "
        "in one short sentence. Always maintain context and produce fallback responses if input is unclear. "
        "End the conversation by thanking the candidate and summarizing next steps if the candidate types an exit keyword."
    )

def build_prompt_for_questions(candidate: dict) -> str:
    """
    Build a targeted prompt that instructs the LLM to create technical questions.
    candidate: dict with keys: full_name, years_experience, desired_positions, tech_stack (list of strings)
    """
    tech_items = candidate.get("tech_stack", [])
    years = candidate.get("years_experience", "N/A")
    desired = candidate.get("desired_positions", "Candidate did not specify.")
    prompt = (
        f"Generate technical screening questions for the following candidate.\n\n"
        f"Candidate years of experience: {years}\n"
        f"Desired position(s): {desired}\n"
        f"Tech stack items: {', '.join(tech_items)}\n\n"
        "For each tech item, produce 3 to 5 technical questions tailored to assess practical knowledge and problem-solving. "
        "Format as JSON: {\"tech_item\": [{\"question\": \"...\", \"purpose\": \"one-sentence purpose\"}, ...], ...}\n"
        "Be concise and avoid asking for PII. Do not add anything outside the JSON."
    )
    return prompt

def call_llm(prompt: str, api_key: str = None, model: str = DEFAULT_MODEL, temperature: float = 0.2) -> str:
    """
    Calls OpenAI API if available and api_key provided. Otherwise uses a simple mock generator.
    Returns the raw string response.
    """
    if OPENAI_AVAILABLE and api_key:
        openai.api_key = api_key
        try:
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": make_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=1024,
            )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"__LLM_ERROR__: {str(e)}"
    else:
        # MOCK: simple deterministic generator: produce minimal JSON questions per tech
        import random
        random.seed(0)
        # extract tech items naively
        lines = prompt.splitlines()
        tech_line = next((l for l in lines if l.lower().startswith("tech stack items:")), "")
        techs = []
        if tech_line:
            techs = [t.strip() for t in tech_line.split(":",1)[1].split(",") if t.strip()]
        result = {}
        for t in techs:
            qcount = 3
            items = []
            for i in range(1, qcount+1):
                items.append({
                    "question": f"[Mock] {t} question {i}: Describe core concepts and provide a short example.",
                    "purpose": f"Assess core knowledge of {t} and ability to apply it."
                })
            result[t] = items
        return json.dumps(result, indent=2)

def parse_json_response(resp_text: str) -> dict:
    """Try to parse JSON from the model response; if not possible, return fallback dict."""
    try:
        return json.loads(resp_text)
    except Exception:
        # fallback: try to extract JSON-like substring
        import re
        m = re.search(r"(\{[\s\S]*\})", resp_text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return {"error": "Could not parse JSON from LLM response", "raw": resp_text}
        return {"error": "No JSON found", "raw": resp_text}

# ---------- Session state initialization ----------
if "messages" not in st.session_state:
    st.session_state.messages = []  # (role, text)
if "candidate" not in st.session_state:
    st.session_state.candidate = {
        "full_name": "",
        "email": "",
        "phone": "",
        "years_experience": "",
        "desired_positions": "",
        "current_location": "",
        "tech_stack": []
    }
if "completed" not in st.session_state:
    st.session_state.completed = False
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

# ---------- UI ----------
st.title("TalentScout — Hiring Assistant (AI/ML Intern Assignment Demo)")
st.caption("Initial screening chatbot — generates targeted technical questions from the candidate's tech stack.")

col1, col2 = st.columns([3,1])

with col2:
    st.write("Options")
    use_api = st.checkbox("Use OpenAI API (if available)", value=False)
    if use_api:
        key = st.text_input("OpenAI API key (sk-...)", type="password")
        st.session_state.api_key = key

with col1:
    if not st.session_state.messages:
        st.session_state.messages.append(("assistant", "Hello! I'm TalentScout's Hiring Assistant. I will collect a few details and generate technical screening questions tailored to your tech stack. Type 'exit' anytime to finish."))

    # display conversation
    for role, text in st.session_state.messages:
        if role == "assistant":
            st.info(text)
        else:
            st.write(f"**You:** {text}")

    # Input
    user_input = st.text_input("Message (or answer questions below):", key="user_input")
    send = st.button("Send")

# Candidate detail form (structured capture)
st.markdown("---")
st.header("Candidate Details (fill to speed up the process)")
with st.form("details_form"):
    st.session_state.candidate["full_name"] = st.text_input("Full Name", value=st.session_state.candidate.get("full_name", ""))
    st.session_state.candidate["email"] = st.text_input("Email", value=st.session_state.candidate.get("email", ""))
    st.session_state.candidate["phone"] = st.text_input("Phone/WhatsApp")
    st.session_state.candidate["years_experience"] = st.text_input("Years of Experience (e.g., 1.5)")
    st.session_state.candidate["desired_positions"] = st.text_input("Desired Position(s) - comma separated")
    st.session_state.candidate["current_location"] = st.text_input("Current Location (City, Country)")
    techs_text = st.text_area("Tech Stack (comma separated): languages, frameworks, DBs, tools", value=", ".join(st.session_state.candidate.get("tech_stack", [])))
    submitted = st.form_submit_button("Save Details")
    if submitted:
        st.session_state.candidate["tech_stack"] = [t.strip() for t in techs_text.split(",") if t.strip()]
        st.success("Saved locally. You can continue chat or press 'Generate Questions' below.")

generate = st.button("Generate Technical Questions")

# ---------- Handlers ----------
def handle_exit():
    st.session_state.messages.append(("assistant", "Thank you! We've ended the session. We'll review your submission and contact you with next steps. Good luck!"))
    st.session_state.completed = True
    # Save anonymized submission
    candidate = st.session_state.candidate.copy()
    candidate_record = {
        "timestamp": int(time.time()),
        "id": anonymize_email(candidate.get("email", "unknown")),
        "candidate": {
            "name_hash": hashlib.sha256(candidate.get("full_name","").encode()).hexdigest()[:16],
            "email_hash": anonymize_email(candidate.get("email","")),
            "years_experience": candidate.get("years_experience"),
            "desired_positions": candidate.get("desired_positions"),
            "current_location": candidate.get("current_location"),
            "tech_stack": candidate.get("tech_stack"),
        }
    }
    save_submission(candidate_record)

# Process send button / user input
if send and user_input:
    text = user_input.strip()
    st.session_state.messages.append(("user", text))
    # exit keywords
    if text.lower() in EXIT_KEYWORDS:
        handle_exit()
    else:
        # Basic fallback / echo for this demo
        st.session_state.messages.append(("assistant", "Thanks — I've recorded that. If you'd like me to generate technical questions, click 'Generate Technical Questions' or continue the conversation."))
    # clear text input widget (works per session)
    st.session_state.user_input = ""

# Process generate questions
if generate and not st.session_state.completed:
    candidate = st.session_state.candidate
    if not candidate.get("tech_stack"):
        st.warning("Please provide a tech stack (comma separated) in the Details form or type it in chat.")
    else:
        st.session_state.messages.append(("assistant", "Generating technical questions tailored to your tech stack..."))
        prompt = build_prompt_for_questions(candidate)
        api_key = st.session_state.api_key if use_api else None
        llm_resp_text = call_llm(prompt, api_key=api_key)
        parsed = parse_json_response(llm_resp_text)
        # display elegantly
        if "error" in parsed:
            st.session_state.messages.append(("assistant", f"Couldn't parse model output. Raw response:\n{parsed.get('raw')}"))
        else:
            # show structured question lists
            display_lines = []
            for tech, qlist in parsed.items():
                st.subheader(tech)
                for idx, qobj in enumerate(qlist, start=1):
                    q = qobj.get("question", str(qobj))
                    purpose = qobj.get("purpose", "")
                    st.markdown(f"**Q{idx}.** {q}")
                    st.markdown(f"*Purpose:* {purpose}")
            st.success("Questions generated. You can copy them or save submission.")
            # Save simulated anonymized submission
            candidate_record = {
                "timestamp": int(time.time()),
                "id": anonymize_email(candidate.get("email", "unknown")),
                "candidate": {
                    "name_hash": hashlib.sha256(candidate.get("full_name","").encode()).hexdigest()[:16],
                    "email_hash": anonymize_email(candidate.get("email","")),
                    "years_experience": candidate.get("years_experience"),
                    "desired_positions": candidate.get("desired_positions"),
                    "current_location": candidate.get("current_location"),
                    "tech_stack": candidate.get("tech_stack"),
                    "questions": parsed
                }
            }
            save_submission(candidate_record)
            st.session_state.messages.append(("assistant", "I generated a tailored list of screening questions and saved an anonymized submission. Type 'exit' to finish."))
#maker Sushant Rana
# Show stored simulated submissions (demo-only)
with st.expander("Admin: View simulated submissions (anonymized)"):
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
        st.write(data)
    else:
        st.write([])

st.markdown("---")
st.caption("This is a demo for an intern assignment. In production, do not store raw PII in plain JSON. Follow GDPR/data-protection best practices.")
# run :-  streamlit run chatbot.py