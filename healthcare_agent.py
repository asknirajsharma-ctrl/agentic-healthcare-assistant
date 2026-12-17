"""
Agentic Healthcare Assistant for Medical Task Automation
=========================================================
Core module: configuration, patient/doctor database, tools, FAISS memory,
RAG pipeline, planner, agent executor, logging and evaluation.

Runs in two modes:
  * LLM mode     - set OPENAI_API_KEY (uses LangChain + OpenAI chat & embeddings)
  * Offline mode - no key needed (rule-based planner, hashing embeddings,
                   extractive summaries). Useful for demos and grading.
"""

# %% [section] 1. Configuration and LLM / embedding backends
import os
import re
import json
import time
import uuid
import random
import sqlite3
import datetime as dt
from html import unescape

import numpy as np
import pandas as pd

DB_PATH = os.environ.get("HEALTH_DB_PATH", "healthcare.db")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
HTTP_TIMEOUT = 6

try:
    import faiss  # faiss-cpu
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


class LLM:
    """Thin wrapper so the rest of the code does not care which backend is used."""

    def __init__(self, model=OPENAI_MODEL, temperature=0):
        self.model = model
        self.backend = "offline"
        self.lc_llm = None
        self.client = None
        if os.environ.get("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                self.lc_llm = ChatOpenAI(model=model, temperature=temperature)
                self.backend = "langchain-openai"
            except ImportError:
                try:
                    from openai import OpenAI
                    self.client = OpenAI()
                    self.backend = "openai"
                except ImportError:
                    pass

    @property
    def available(self):
        return self.backend != "offline"

    def invoke(self, system, user, json_mode=False):
        if self.backend == "langchain-openai":
            from langchain_core.messages import SystemMessage, HumanMessage
            llm = self.lc_llm.bind(response_format={"type": "json_object"}) if json_mode else self.lc_llm
            return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        if self.backend == "openai":
            extra = {"response_format": {"type": "json_object"}} if json_mode else {}
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **extra)
            return resp.choices[0].message.content
        raise RuntimeError("No LLM backend configured (set OPENAI_API_KEY).")


class Embedder:
    """OpenAI embeddings when a key is set, otherwise a local hashing vectorizer."""

    def __init__(self):
        self.backend = "hashing"
        if os.environ.get("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                self.client = OpenAI()
                self.backend = "openai"
            except ImportError:
                pass
        if self.backend == "hashing":
            from sklearn.feature_extraction.text import HashingVectorizer
            self.vectorizer = HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2",
                                                ngram_range=(1, 2), stop_words="english")

    def embed(self, texts):
        if self.backend == "openai":
            resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
            arr = np.array([d.embedding for d in resp.data], dtype="float32")
        else:
            arr = self.vectorizer.transform(texts).toarray().astype("float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


# %% [section] 2. Patient / doctor database (EHR + Doctor Schedule)
SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY, name TEXT, age INTEGER, gender TEXT, phone TEXT,
    contact_name TEXT, relation_to_contact TEXT, conditions TEXT, allergies TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS medical_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, record_date TEXT,
    record_type TEXT, content TEXT, structured_json TEXT, added_by TEXT);
CREATE TABLE IF NOT EXISTS doctors (
    doctor_id TEXT PRIMARY KEY, name TEXT, specialty TEXT, hospital TEXT, experience_years INTEGER);
CREATE TABLE IF NOT EXISTS slots (
    slot_id INTEGER PRIMARY KEY AUTOINCREMENT, doctor_id TEXT, slot_start TEXT, is_booked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS appointments (
    appointment_id TEXT PRIMARY KEY, patient_id TEXT, doctor_id TEXT, slot_id INTEGER,
    slot_start TEXT, reason TEXT, status TEXT, booked_at TEXT);
CREATE TABLE IF NOT EXISTS tool_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id TEXT, tool TEXT, input TEXT,
    output_summary TEXT, success INTEGER, latency_ms REAL, error TEXT);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY, ts TEXT, query TEXT, plan_json TEXT, trace_json TEXT,
    final_response TEXT, success INTEGER, latency_ms REAL, backend TEXT);
CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, patient_id TEXT, kind TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS info_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, query TEXT, summary TEXT, sources TEXT);
CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, eval_run TEXT, module TEXT, question TEXT,
    expected TEXT, predicted TEXT, grade TEXT, score REAL);
"""

SEED_PATIENTS = [
    ("P001", "Rajesh Kumar", 70, "Male", "+971-50-111-2233", "Anil Kumar", "father",
     "Chronic kidney disease stage 3b; Hypertension; Type 2 diabetes", "Sulfa drugs"),
    ("P002", "Fatima Al Mansoori", 45, "Female", "+971-55-222-3344", "Fatima Al Mansoori", "self",
     "Asthma", "None known"),
    ("P003", "John Mathews", 58, "Male", "+971-52-333-4455", "Linda Mathews", "husband",
     "Coronary artery disease (stent 2022); High cholesterol", "Penicillin"),
    ("P004", "Priya Nair", 32, "Female", "+971-56-444-5566", "Priya Nair", "self",
     "Hypothyroidism", "None known"),
    ("P005", "Omar Haddad", 64, "Male", "+971-50-555-6677", "Sami Haddad", "father",
     "COPD; Former smoker", "None known"),
]

SEED_RECORDS = [
    ("P001", "2019-03-12", "diagnosis", "Diagnosed with type 2 diabetes. HbA1c 7.9%. Started metformin 500 mg twice daily."),
    ("P001", "2021-06-02", "diagnosis", "Diagnosed with hypertension. BP 156/94. Started losartan 50 mg daily."),
    ("P001", "2023-09-18", "diagnosis", "Chronic kidney disease stage 3b confirmed. eGFR 38 mL/min/1.73m2, urine albumin-creatinine ratio 210 mg/g."),
    ("P001", "2023-09-18", "medication", "Metformin reduced to 500 mg once daily due to reduced kidney function. Amlodipine 5 mg added for BP control."),
    ("P001", "2024-04-10", "lab", "eGFR trend: 52 (2021) -> 44 (2022) -> 38 (2023) -> 36 (2024). Potassium 5.3 mmol/L (mildly high). Hemoglobin 11.2 g/dL."),
    ("P001", "2024-04-10", "alert", "Avoid NSAIDs (ibuprofen, diclofenac) and contrast dye without nephrology review. Monitor potassium."),
    ("P001", "2025-11-05", "note", "Follow-up: patient reports ankle swelling in evenings and fatigue. Advised low-salt diet and nephrology referral."),
    ("P002", "2018-01-20", "diagnosis", "Moderate persistent asthma. Uses budesonide/formoterol inhaler."),
    ("P002", "2025-02-14", "note", "Exacerbation during dust storm season, short course of oral steroids given."),
    ("P003", "2022-05-30", "diagnosis", "Coronary artery disease. Drug-eluting stent placed in LAD."),
    ("P003", "2022-05-30", "medication", "Aspirin 81 mg, clopidogrel 75 mg (12 months), atorvastatin 40 mg."),
    ("P003", "2025-08-12", "lab", "LDL 82 mg/dL. Target below 55 mg/dL not yet reached."),
    ("P004", "2020-10-01", "diagnosis", "Hypothyroidism. TSH 8.9. Started levothyroxine 50 mcg."),
    ("P005", "2021-12-11", "diagnosis", "COPD GOLD stage 2. Former smoker (30 pack-years)."),
    ("P005", "2024-03-03", "medication", "Tiotropium inhaler daily, salbutamol as needed. Annual flu vaccine."),
]

SEED_DOCTORS = [
    ("D01", "Dr. Sara Thomas", "Nephrologist", "City Kidney Centre", 15),
    ("D02", "Dr. Ahmed Khalil", "Nephrologist", "Gulf Medical Hospital", 22),
    ("D03", "Dr. Meera Iyer", "Cardiologist", "Heart Care Institute", 18),
    ("D04", "Dr. Lucas Brown", "Endocrinologist", "Gulf Medical Hospital", 12),
    ("D05", "Dr. Aisha Rahman", "Pulmonologist", "Breathe Well Clinic", 10),
    ("D06", "Dr. Rohan Mehta", "General Physician", "Community Health Clinic", 8),
]


def get_conn(db_path=DB_PATH):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_database(db_path=DB_PATH, reset=False, days_ahead=10, seed=42):
    """Create tables and load demo data. Slots are generated relative to today."""
    if reset and os.path.exists(db_path):
        os.remove(db_path)
    conn = get_conn(db_path)
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] == 0:
        ts = now_iso()
        conn.executemany("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?)",
                         [p + (ts,) for p in SEED_PATIENTS])
        conn.executemany("INSERT INTO medical_records (patient_id, record_date, record_type, content, structured_json, added_by)"
                         " VALUES (?,?,?,?,NULL,'seed')", SEED_RECORDS)
        conn.executemany("INSERT INTO doctors VALUES (?,?,?,?,?)", SEED_DOCTORS)
        rng = random.Random(seed)
        today = dt.date.today()
        rows = []
        for d in range(1, days_ahead + 1):
            day = today + dt.timedelta(days=d)
            if day.weekday() >= 5:      # skip Saturday/Sunday
                continue
            for doc in SEED_DOCTORS:
                for hour in (9, 10, 11, 12, 14, 15, 16):
                    start = dt.datetime.combine(day, dt.time(hour, 0)).isoformat(timespec="minutes")
                    rows.append((doc[0], start, 1 if rng.random() < 0.45 else 0))
        conn.executemany("INSERT INTO slots (doctor_id, slot_start, is_booked) VALUES (?,?,?)", rows)
        conn.commit()
    return conn


def table_df(conn, sql, params=()):
    return pd.read_sql_query(sql, conn, params=params)


# %% [section] 3. Logging (tool calls and agent runs)
class ToolLogger:
    """Writes every tool call to SQLite so the dashboard can show success/failure and latency."""

    def __init__(self, conn):
        self.conn = conn
        self.run_id = None
        self.trace = []

    def start_run(self, run_id):
        self.run_id = run_id
        self.trace = []

    def log(self, tool, inputs, output_summary, success, latency_ms, error=None):
        entry = {"ts": now_iso(), "tool": tool, "input": inputs, "output": output_summary,
                 "success": bool(success), "latency_ms": round(latency_ms, 1), "error": error}
        self.trace.append(entry)
        self.conn.execute(
            "INSERT INTO tool_logs (ts, run_id, tool, input, output_summary, success, latency_ms, error)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (entry["ts"], self.run_id, tool, json.dumps(inputs, default=str)[:2000],
             str(output_summary)[:2000], int(bool(success)), latency_ms, error))
        self.conn.commit()


def logged_tool(name):
    """Decorator: time the call, log success/failure, never crash the agent."""
    def wrap(fn):
        def inner(self, **kwargs):
            t0 = time.perf_counter()
            try:
                result = fn(self, **kwargs)
                ok = result.get("success", True) if isinstance(result, dict) else True
                summary = result.get("message", "") if isinstance(result, dict) else str(result)[:200]
                self.logger.log(name, kwargs, summary, ok, (time.perf_counter() - t0) * 1000,
                                None if ok else summary)
                return result
            except Exception as exc:  # noqa: BLE001
                self.logger.log(name, kwargs, "exception", False, (time.perf_counter() - t0) * 1000, repr(exc))
                return {"success": False, "message": f"{name} failed: {exc}"}
        inner.tool_name = name
        inner.__doc__ = fn.__doc__
        return inner
    return wrap


# %% [section] 4. Tools: appointment booking, EHR management, medical search
SPECIALTY_MAP = {
    "kidney": "Nephrologist", "renal": "Nephrologist", "ckd": "Nephrologist", "dialysis": "Nephrologist",
    "heart": "Cardiologist", "cardiac": "Cardiologist", "coronary": "Cardiologist", "chest pain": "Cardiologist",
    "diabetes": "Endocrinologist", "thyroid": "Endocrinologist", "hypothyroid": "Endocrinologist",
    "asthma": "Pulmonologist", "copd": "Pulmonologist", "lung": "Pulmonologist", "breath": "Pulmonologist",
}
SPECIALTY_WORDS = {"nephrologist": "Nephrologist", "cardiologist": "Cardiologist",
                   "endocrinologist": "Endocrinologist", "pulmonologist": "Pulmonologist",
                   "general physician": "General Physician", "gp": "General Physician"}

# Short reference notes written for this project, based on the public MedlinePlus and WHO
# topic pages. Used only when live search is unavailable (offline mode / no internet).
OFFLINE_KB = [
    {"topic": "chronic kidney disease", "source": "MedlinePlus - Chronic Kidney Disease (offline note)",
     "url": "https://medlineplus.gov/chronickidneydisease.html",
     "text": "Chronic kidney disease (CKD) means the kidneys are damaged and slowly lose their ability to filter blood. "
             "Diabetes and high blood pressure are the most common causes. Treatment aims to slow damage: controlling "
             "blood pressure, often with ACE inhibitors or ARBs, and keeping blood sugar in range. Newer medicines called "
             "SGLT2 inhibitors (such as dapagliflozin and empagliflozin) have been shown to slow the loss of kidney function "
             "and lower heart risk in many people with CKD, with or without diabetes. For people with CKD and type 2 diabetes, "
             "finerenone and the GLP-1 medicine semaglutide have also shown kidney benefits in large trials. Doctors also "
             "treat anemia, bone-mineral problems and high potassium. A kidney-friendly diet limits salt and may adjust "
             "protein, potassium and phosphorus. Painkillers like NSAIDs should be avoided. If kidneys fail, options are "
             "dialysis, a kidney transplant, or conservative care focused on symptoms, which some older adults choose."},
    {"topic": "chronic kidney disease", "source": "WHO - Kidney health (offline note)",
     "url": "https://www.who.int/",
     "text": "Kidney disease is a growing global health problem linked to rising diabetes, hypertension and population ageing. "
             "Early detection through blood (eGFR) and urine (albumin) tests allows treatment to start before symptoms appear. "
             "Older adults with CKD benefit from regular medicine reviews because many drugs need dose changes when kidney "
             "function falls. Care is best coordinated between primary care and kidney specialists."},
    {"topic": "type 2 diabetes", "source": "MedlinePlus - Type 2 Diabetes (offline note)",
     "url": "https://medlineplus.gov/diabetestype2.html",
     "text": "Type 2 diabetes is a condition where the body does not use insulin well, so blood sugar rises. Treatment combines "
             "healthy eating, physical activity, weight management and medicines such as metformin, SGLT2 inhibitors, GLP-1 "
             "receptor agonists or insulin. Regular checks of HbA1c, eyes, feet and kidneys help prevent complications."},
    {"topic": "hypertension", "source": "WHO - Hypertension (offline note)",
     "url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
     "text": "Hypertension, or high blood pressure, raises the risk of heart attack, stroke and kidney damage. Many people have "
             "no symptoms, so regular measurement matters. Lifestyle changes such as less salt, more activity, no tobacco and "
             "limited alcohol help, and medicines such as ACE inhibitors, ARBs, calcium channel blockers and diuretics are "
             "commonly used."},
    {"topic": "asthma", "source": "MedlinePlus - Asthma (offline note)",
     "url": "https://medlineplus.gov/asthma.html",
     "text": "Asthma is a long-term disease of the airways that causes wheezing, chest tightness and shortness of breath. "
             "Treatment uses controller medicines such as inhaled corticosteroids, often combined with long-acting "
             "bronchodilators, and quick-relief inhalers for attacks. Avoiding triggers like dust and smoke helps."},
    {"topic": "copd", "source": "WHO - COPD (offline note)",
     "url": "https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)",
     "text": "Chronic obstructive pulmonary disease (COPD) is a lung condition that blocks airflow and makes breathing hard. "
             "Smoking is the main cause. Stopping smoking, inhaled bronchodilators, pulmonary rehabilitation and vaccines "
             "against flu and pneumonia improve symptoms and reduce flare-ups."},
    {"topic": "coronary artery disease", "source": "MedlinePlus - Coronary Artery Disease (offline note)",
     "url": "https://medlineplus.gov/coronaryarterydisease.html",
     "text": "Coronary artery disease happens when the arteries that supply the heart narrow because of plaque. Treatment "
             "includes lifestyle changes, cholesterol-lowering statins, antiplatelet medicines, blood pressure control and "
             "procedures such as stents or bypass surgery. Cardiac rehabilitation helps recovery."},
    {"topic": "hypothyroidism", "source": "MedlinePlus - Hypothyroidism (offline note)",
     "url": "https://medlineplus.gov/hypothyroidism.html",
     "text": "Hypothyroidism means the thyroid gland does not make enough hormone, causing tiredness, weight gain and feeling "
             "cold. It is treated with daily levothyroxine, with blood TSH tests to adjust the dose."},
]
KNOWN_CONDITIONS = sorted({d["topic"] for d in OFFLINE_KB} | {"ckd", "diabetes", "kidney disease", "heart disease"},
                          key=len, reverse=True)


def strip_html(text):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


class HealthcareTools:
    """All external actions the agent can take. Each call is logged."""

    def __init__(self, conn, logger):
        self.conn = conn
        self.logger = logger

    # ---------- Patient DB / EHR ----------
    @logged_tool("identify_patient")
    def identify_patient(self, name=None, relation=None, age=None, condition=None, contact_name=None):
        """Find a patient by name, or by relation + age + condition described by the caller."""
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM patients").fetchall()]
        best, best_score = None, 0
        for r in rows:
            score = 0
            if name and name.lower() in r["name"].lower():
                score += 10
            if contact_name and contact_name.lower() in (r["contact_name"] or "").lower():
                score += 4
            if relation and relation.lower() == (r["relation_to_contact"] or "").lower():
                score += 2
            if age and abs(int(age) - int(r["age"])) <= 1:
                score += 3
            if condition:
                cond = condition.lower().replace("ckd", "kidney")
                if any(w in r["conditions"].lower() for w in cond.split() if len(w) > 3):
                    score += 3
            if score > best_score:
                best, best_score = r, score
        if best and best_score >= 5:
            return {"success": True, "patient": best, "confidence": best_score,
                    "message": f"Identified {best['name']} ({best['patient_id']})"}
        return {"success": False, "message": "No matching patient found"}

    @logged_tool("register_patient")
    def register_patient(self, name, age=None, gender=None, conditions="", contact_name=None, relation="self"):
        """Create a new patient profile when the person is not in the system yet."""
        pid = "P" + str(self.conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] + 1).zfill(3)
        self.conn.execute("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (pid, name, age, gender, None, contact_name, relation, conditions, "Unknown", now_iso()))
        self.conn.commit()
        patient = dict(self.conn.execute("SELECT * FROM patients WHERE patient_id=?", (pid,)).fetchone())
        return {"success": True, "patient": patient, "message": f"Registered new patient {name} ({pid})"}

    @logged_tool("get_medical_history")
    def get_medical_history(self, patient_id):
        """Return all records for a patient, oldest first."""
        recs = [dict(r) for r in self.conn.execute(
            "SELECT record_date, record_type, content FROM medical_records WHERE patient_id=? ORDER BY record_date",
            (patient_id,)).fetchall()]
        if not recs:
            return {"success": True, "records": [], "message": f"No previous records for {patient_id} (new patient)"}
        return {"success": True, "records": recs, "message": f"{len(recs)} records retrieved"}

    @logged_tool("add_medical_record")
    def add_medical_record(self, patient_id, content, record_type="note", structured=None, added_by="attendant"):
        """Add structured or unstructured history (attendant workflow)."""
        if not self.conn.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
            return {"success": False, "message": f"Unknown patient {patient_id}"}
        self.conn.execute(
            "INSERT INTO medical_records (patient_id, record_date, record_type, content, structured_json, added_by)"
            " VALUES (?,?,?,?,?,?)",
            (patient_id, dt.date.today().isoformat(), record_type, content,
             json.dumps(structured) if structured else None, added_by))
        self.conn.commit()
        return {"success": True, "message": f"Added {record_type} record for {patient_id}"}

    # ---------- Doctor Schedule API ----------
    @logged_tool("find_available_slots")
    def find_available_slots(self, specialty, preferred_date=None, limit=5):
        """Return the earliest open slots for a specialty, from preferred_date onwards."""
        start = preferred_date or (dt.date.today() + dt.timedelta(days=1)).isoformat()
        rows = [dict(r) for r in self.conn.execute(
            "SELECT s.slot_id, s.slot_start, d.doctor_id, d.name AS doctor, d.hospital, d.specialty "
            "FROM slots s JOIN doctors d ON d.doctor_id = s.doctor_id "
            "WHERE d.specialty = ? AND s.is_booked = 0 AND s.slot_start >= ? "
            "ORDER BY s.slot_start LIMIT ?", (specialty, start, limit)).fetchall()]
        if not rows:
            return {"success": False, "slots": [], "message": f"No open {specialty} slots from {start}"}
        return {"success": True, "slots": rows, "message": f"{len(rows)} {specialty} slots found"}

    @logged_tool("book_appointment")
    def book_appointment(self, patient_id, slot_id, reason=""):
        """Book a slot. The UPDATE only succeeds if the slot is still free (prevents double booking)."""
        cur = self.conn.execute("UPDATE slots SET is_booked = 1 WHERE slot_id = ? AND is_booked = 0", (slot_id,))
        if cur.rowcount == 0:
            self.conn.commit()
            return {"success": False, "message": f"Slot {slot_id} is no longer available"}
        slot = dict(self.conn.execute(
            "SELECT s.slot_start, d.doctor_id, d.name, d.hospital FROM slots s "
            "JOIN doctors d ON d.doctor_id = s.doctor_id WHERE s.slot_id = ?", (slot_id,)).fetchone())
        appt_id = "A" + uuid.uuid4().hex[:6].upper()
        self.conn.execute("INSERT INTO appointments VALUES (?,?,?,?,?,?,?,?)",
                          (appt_id, patient_id, slot["doctor_id"], slot_id, slot["slot_start"],
                           reason, "Confirmed", now_iso()))
        self.conn.commit()
        appt = {"appointment_id": appt_id, "doctor": slot["name"], "hospital": slot["hospital"],
                "slot_start": slot["slot_start"], "status": "Confirmed"}
        return {"success": True, "appointment": appt,
                "message": f"Booked {appt_id} with {slot['name']} on {slot['slot_start']}"}

    @logged_tool("cancel_appointment")
    def cancel_appointment(self, appointment_id):
        row = self.conn.execute("SELECT slot_id FROM appointments WHERE appointment_id=? AND status='Confirmed'",
                                (appointment_id,)).fetchone()
        if not row:
            return {"success": False, "message": f"No active appointment {appointment_id}"}
        self.conn.execute("UPDATE appointments SET status='Cancelled' WHERE appointment_id=?", (appointment_id,))
        self.conn.execute("UPDATE slots SET is_booked=0 WHERE slot_id=?", (row["slot_id"],))
        self.conn.commit()
        return {"success": True, "message": f"Cancelled {appointment_id}"}

    # ---------- Medical information search ----------
    @logged_tool("search_medical_info")
    def search_medical_info(self, query, max_results=4):
        """Search trusted sources: MedlinePlus web service (live), optional Tavily restricted
        to who.int / medlineplus.gov, then the offline reference notes as a fallback."""
        docs, used = [], []
        if REQUESTS_AVAILABLE:
            try:
                r = requests.get("https://wsearch.nlm.nih.gov/ws/query",
                                 params={"db": "healthTopics", "term": query, "retmax": max_results},
                                 timeout=HTTP_TIMEOUT)
                if r.ok:
                    for m in re.finditer(r'<document[^>]*url="([^"]+)"[^>]*>(.*?)</document>', r.text, re.S):
                        url, body = m.group(1), m.group(2)
                        title = re.search(r'<content name="title">(.*?)</content>', body, re.S)
                        summ = re.search(r'<content name="FullSummary">(.*?)</content>', body, re.S)
                        if summ:
                            docs.append({"source": "MedlinePlus - " + strip_html(title.group(1) if title else ""),
                                         "url": url, "text": strip_html(summ.group(1))})
                    if docs:
                        used.append("MedlinePlus live")
            except Exception:  # noqa: BLE001 - network unavailable
                pass
            if os.environ.get("TAVILY_API_KEY"):
                try:
                    r = requests.post("https://api.tavily.com/search", timeout=HTTP_TIMEOUT, json={
                        "api_key": os.environ["TAVILY_API_KEY"], "query": query, "max_results": max_results,
                        "include_domains": ["who.int", "medlineplus.gov", "nih.gov"]})
                    for item in r.json().get("results", []):
                        docs.append({"source": item.get("title", "Web"), "url": item.get("url"),
                                     "text": item.get("content", "")})
                    used.append("Tavily (WHO/NIH)")
                except Exception:  # noqa: BLE001
                    pass
        if not docs:
            q = query.lower().replace("ckd", "chronic kidney disease")
            for d in OFFLINE_KB:
                generic = {"disease", "chronic", "type"}
                if d["topic"] in q or any(w in q for w in d["topic"].split() if len(w) > 4 and w not in generic):
                    docs.append(dict(d))
            used.append("offline reference notes")
        if not docs:
            return {"success": False, "documents": [], "message": "No trusted sources found"}
        return {"success": True, "documents": docs[:max_results * 2],
                "message": f"{len(docs)} documents from {', '.join(used)}"}


# %% [section] 5. Vector store (FAISS) and long-term patient memory
class VectorStore:
    """FAISS inner-product index over normalised vectors (cosine similarity).
    Falls back to NumPy when faiss-cpu is not installed - same interface."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.matrix = None
        self.docs = []

    def add(self, texts, metadatas=None):
        if not texts:
            return
        metadatas = metadatas or [{} for _ in texts]
        vecs = self.embedder.embed(texts)
        if FAISS_AVAILABLE:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
        else:
            self.matrix = vecs if self.matrix is None else np.vstack([self.matrix, vecs])
        self.docs.extend({"text": t, **m} for t, m in zip(texts, metadatas))

    def search(self, query, k=4, where=None):
        if not self.docs:
            return []
        q = self.embedder.embed([query])
        if FAISS_AVAILABLE:
            scores, idx = self.index.search(q, len(self.docs))
            pairs = zip(idx[0], scores[0])
        else:
            sims = self.matrix @ q[0]
            order = np.argsort(-sims)
            pairs = ((i, sims[i]) for i in order)
        out = []
        for i, s in pairs:
            if i < 0:
                continue
            d = self.docs[i]
            if where and any(d.get(key) != val for key, val in where.items()):
                continue
            out.append((d, float(s)))
            if len(out) >= k:
                break
        return out


class PatientMemory:
    """Long-term memory = FAISS store of patient summaries and past interactions,
    persisted in SQLite and reloaded on start. Short-term memory = recent chat turns."""

    def __init__(self, conn, embedder, short_term_size=10):
        self.conn = conn
        self.store = VectorStore(embedder)
        self.short_term = []
        self.short_term_size = short_term_size
        rows = self.conn.execute("SELECT ts, patient_id, kind, text FROM memory ORDER BY id").fetchall()
        if rows:
            self.store.add([r["text"] for r in rows],
                           [{"patient_id": r["patient_id"], "kind": r["kind"], "ts": r["ts"]} for r in rows])

    def remember(self, patient_id, text, kind="interaction"):
        ts = now_iso()
        self.conn.execute("INSERT INTO memory (ts, patient_id, kind, text) VALUES (?,?,?,?)",
                          (ts, patient_id, kind, text))
        self.conn.commit()
        self.store.add([text], [{"patient_id": patient_id, "kind": kind, "ts": ts}])

    def recall(self, query, patient_id=None, k=3):
        where = {"patient_id": patient_id} if patient_id else None
        return self.store.search(query, k=k, where=where)

    def add_turn(self, role, content):
        self.short_term.append({"role": role, "content": content, "ts": now_iso()})
        self.short_term = self.short_term[-self.short_term_size:]


# %% [section] 6. Prompt templates (one per agentic sub-task)
TOOL_CATALOG = """
identify_patient      - find the patient (by name, or relation/age/condition described by the user)
get_medical_history   - load the patient's records from the EHR and summarise them
find_available_slots  - query the doctor schedule API for open slots of a specialty
book_appointment      - book the best slot for the patient
add_medical_record    - add or update patient history (attendant workflow)
search_medical_info   - search trusted sources (MedlinePlus, WHO) for disease information
rag_summarize         - retrieve the most relevant passages and summarise them for the user
""".strip()

PLANNER_SYSTEM = f"""You are the planning module of a healthcare assistant.
Break the user's request into ordered sub-goals and pick ONE tool per step from this list:
{TOOL_CATALOG}

Rules:
- Any task about a specific patient starts with identify_patient.
- Before booking, run get_medical_history, then find_available_slots, then book_appointment.
- Information questions use search_medical_info followed by rag_summarize.
- Map conditions to specialties (kidney -> Nephrologist, heart -> Cardiologist,
  diabetes/thyroid -> Endocrinologist, asthma/COPD -> Pulmonologist, else General Physician).
Return ONLY JSON:
{{"intent_summary": str,
  "entities": {{"patient_name": str|null, "relation": str|null, "age": int|null,
               "condition": str|null, "specialty": str|null, "preferred_date": "YYYY-MM-DD"|null,
               "info_query": str|null, "record_content": str|null, "record_type": str|null}},
  "steps": [{{"id": int, "goal": str, "tool": str}}]}}"""

PLANNER_USER = "Today is {today}. Recent conversation:\n{history}\n\nUser request: {query}"

HISTORY_SUMMARY_SYSTEM = """You are a clinical documentation assistant. Summarise the patient's
history for a doctor in under 120 words with three labelled parts:
Diagnoses, Current treatment, Alerts (allergies, drug cautions, abnormal labs).
Use only the records given. Do not invent facts."""

HISTORY_SUMMARY_USER = "Patient: {patient}\n\nRecords:\n{records}\n\nRelevant memory:\n{memory}"

RAG_SYSTEM = """You are a medical information assistant. Using ONLY the numbered passages,
write a short plain-language summary (max 150 words) answering the question.
Tailor it to the patient context when given. Cite passages like [1], [2].
End with: 'This is general information, not medical advice.'"""

RAG_USER = "Question: {question}\nPatient context: {context}\n\nPassages:\n{passages}"

RECORD_SYSTEM = """Convert the attendant's note into a structured medical record. Return ONLY JSON:
{"record_type": "diagnosis|medication|lab|alert|note", "content": str, "structured": {key: value}}"""

FINAL_SYSTEM = """You are a friendly virtual medical assistant. Write a clear reply to the user
covering every completed step: who the patient is, key history points, the appointment details,
and the information summary. Be concise. Mention any step that failed and what to do next."""

FINAL_USER = "User request: {query}\n\nStep results (JSON):\n{results}"


# %% [section] 7. Planner (goal decomposition)
class Planner:
    """Turns a free-text request into entities + ordered tool steps.
    Uses the LLM when available, otherwise a transparent rule-based planner."""

    RELATIONS = ["father", "mother", "son", "daughter", "wife", "husband", "brother", "sister",
                 "grandfather", "grandmother"]

    def __init__(self, llm):
        self.llm = llm

    def plan(self, query, history=""):
        if self.llm.available:
            try:
                raw = self.llm.invoke(PLANNER_SYSTEM,
                                      PLANNER_USER.format(today=dt.date.today().isoformat(),
                                                          history=history or "(none)", query=query),
                                      json_mode=True)
                plan = json.loads(raw)
                plan["planner"] = "llm"
                return self._validate(plan, query)
            except Exception as exc:  # noqa: BLE001
                fallback = self._rule_plan(query)
                fallback["planner"] = f"rules (LLM failed: {exc})"
                return fallback
        return self._rule_plan(query)

    def _validate(self, plan, query):
        allowed = {"identify_patient", "get_medical_history", "find_available_slots", "book_appointment",
                   "add_medical_record", "search_medical_info", "rag_summarize"}
        plan["steps"] = [s for s in plan.get("steps", []) if s.get("tool") in allowed]
        ent = plan.setdefault("entities", {})
        if not ent.get("specialty") and ent.get("condition"):
            ent["specialty"] = self.map_specialty(ent["condition"])
        if not plan["steps"]:
            return self._rule_plan(query)
        return plan

    @staticmethod
    def map_specialty(text):
        t = (text or "").lower()
        for word, spec in SPECIALTY_WORDS.items():
            if re.search(rf"\b{word}\b", t):
                return spec
        for key, spec in SPECIALTY_MAP.items():
            if key in t:
                return spec
        return "General Physician"

    @staticmethod
    def parse_date(q):
        today = dt.date.today()
        if "tomorrow" in q:
            return (today + dt.timedelta(days=1)).isoformat()
        if "next week" in q:
            return (today + dt.timedelta(days=7 - today.weekday())).isoformat()
        days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for i, d in enumerate(days):
            if d in q:
                ahead = (i - today.weekday()) % 7 or 7
                return (today + dt.timedelta(days=ahead)).isoformat()
        m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", q)
        return m.group(1) if m else None

    def _rule_plan(self, query):
        q = query.lower()
        ent = {"patient_name": None, "relation": None, "age": None, "condition": None, "specialty": None,
               "preferred_date": self.parse_date(q), "info_query": None, "record_content": None,
               "record_type": None}
        m = re.search(r"\b(\d{1,3})[- ]?(?:year|yr)", q)
        ent["age"] = int(m.group(1)) if m else None
        ent["relation"] = next((r for r in self.RELATIONS if re.search(rf"\bmy {r}\b|\b{r}\b", q)), None)
        name = re.search(r"(?:patient|for|of|named)\s+((?:[A-Z][a-z]+\s?){2,3})", query)
        ent["patient_name"] = name.group(1).strip() if name else None
        ent["condition"] = next((c for c in KNOWN_CONDITIONS if c in q), None)
        wants_booking = bool(re.search(r"\b(book|appointment|schedule|see a|consult|visit)\b", q))
        wants_history = bool(re.search(r"\b(history|medical records|summari[sz]e (his|her|the patient)|past diagnos)", q))
        wants_record = bool(re.search(r"\b(add|update|record that|note that|new diagnosis|prescribed)\b", q)) \
            and not wants_booking
        wants_info = bool(re.search(r"\b(treatment|latest|information|what is|symptoms|causes|options|research)\b", q))
        if wants_booking or ent["condition"]:
            ent["specialty"] = self.map_specialty(q if any(w in q for w in SPECIALTY_WORDS) else (ent["condition"] or q))
        if wants_info:
            topic = ent["condition"] or "the condition"
            ent["info_query"] = f"latest treatment options for {topic}" if "treat" in q else query
        if wants_record:
            ent["record_content"] = (query.split(":", 1)[1].strip() if ":" in query else
                                     re.sub(r"(?i)^.*?(add|update|record that|note that)\s*", "", query).strip())
            ent["record_type"] = ("medication" if re.search(r"prescrib|mg|medicine|tablet", q) else
                                  "lab" if re.search(r"egfr|lab|test|level", q) else
                                  "alert" if "allerg" in q else "diagnosis" if "diagnos" in q else "note")
        steps = []
        if wants_booking or wants_history or wants_record:
            steps.append(("Identify patient and context", "identify_patient"))
        if wants_record:
            steps.append(("Add the new information to the patient record", "add_medical_record"))
        if wants_booking or wants_history:
            steps.append(("Retrieve and summarise medical history", "get_medical_history"))
        if wants_booking:
            steps.append((f"Find open {ent['specialty']} slots", "find_available_slots"))
            steps.append(("Book the best available slot", "book_appointment"))
        if wants_info:
            steps.append(("Search trusted sources for disease information", "search_medical_info"))
            steps.append(("Summarise findings with RAG", "rag_summarize"))
        if not steps:
            ent["info_query"] = query
            steps = [("Search trusted sources", "search_medical_info"), ("Summarise findings", "rag_summarize")]
        intent = ", ".join(t for t, flag in [("book appointment", wants_booking), ("update record", wants_record),
                                              ("review history", wants_history), ("medical info", wants_info)] if flag)
        return {"intent_summary": intent or "medical information request", "entities": ent, "planner": "rules",
                "steps": [{"id": i + 1, "goal": g, "tool": t} for i, (g, t) in enumerate(steps)]}


# %% [section] 8. RAG pipeline (retrieve -> augment -> generate)
def chunk_text(text, size=60, overlap=15):
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]


class RAGPipeline:
    def __init__(self, llm, embedder):
        self.llm = llm
        self.embedder = embedder

    def retrieve(self, question, documents, k=4):
        store = VectorStore(self.embedder)
        texts, metas = [], []
        for d in documents:
            for c in chunk_text(d["text"]):
                texts.append(c)
                metas.append({"source": d.get("source"), "url": d.get("url")})
        store.add(texts, metas)
        return store.search(question, k=k)

    def summarize(self, question, documents, patient_context=""):
        hits = self.retrieve(question + " " + patient_context, documents)
        passages = "\n".join(f"[{i + 1}] ({h[0]['source']}) {h[0]['text']}" for i, h in enumerate(hits))
        sources = []
        for h in hits:
            if h[0]["source"] not in [s["source"] for s in sources]:
                sources.append({"source": h[0]["source"], "url": h[0]["url"]})
        if self.llm.available:
            summary = self.llm.invoke(RAG_SYSTEM, RAG_USER.format(question=question, context=patient_context or "none",
                                                                  passages=passages))
        else:
            used = {h[0]["source"] for h in hits}
            ordered = [d for d in documents if d.get("source") in used]
            summary = self._extractive(question, [(d, 0) for d in ordered])
        return {"summary": summary, "sources": sources, "passages": [h[0]["text"] for h in hits],
                "scores": [round(h[1], 3) for h in hits]}

    def _extractive(self, question, hits, max_sentences=5):
        """Offline mode: rank complete sentences by IDF-weighted overlap with the question."""
        stop = {"what", "which", "with", "have", "does", "from", "that", "this", "about", "people", "should"}
        q_terms = {w[:5] for w in re.findall(r"[a-z]{4,}", question.lower()) if w not in stop}
        if q_terms & {"treat", "manag", "optio", "medic", "thera"}:
            q_terms |= {"treat", "medic", "manag", "inhal", "thera", "contr"}
        if q_terms & {"lates", "recen", "newes"}:
            q_terms |= {"newer", "trial"}
        sents = []
        for rank, (doc, _) in enumerate(hits):
            for sent in re.split(r"(?<=[.!?])\s+", doc["text"]):
                sent = sent.strip()
                if sent.endswith((".", "!", "?")) and len(sent.split()) > 4:
                    sents.append((sent, rank + 1))
        if not sents:
            return "No matching information found in the trusted sources. This is general information, not medical advice."
        df = {t: sum(1 for s, _ in sents if t in s.lower()) for t in q_terms}
        scored = []
        for i, (sent, ref) in enumerate(sents):
            low = sent.lower()
            score = sum(1.0 / df[t] for t in q_terms if df[t] and t in low)
            scored.append((score - 0.05 * ref, i, sent, ref))
        picked, seen = [], set()
        for score, i, sent, ref in sorted(scored, key=lambda x: -x[0]):
            if score <= 0 or sent.lower() in seen:
                continue
            seen.add(sent.lower())
            picked.append((i, f"{sent} [{ref}]"))
            if len(picked) >= max_sentences:
                break
        body = " ".join(t for _, t in sorted(picked)) or "No matching information found in the trusted sources."
        return body + " This is general information, not medical advice."


# %% [section] 9. Agent executor (plan -> act -> observe -> respond)
class HealthcareAgent:
    def __init__(self, db_path=DB_PATH, reset_db=False):
        self.conn = init_database(db_path, reset=reset_db)
        self.llm = LLM()
        self.embedder = Embedder()
        self.logger = ToolLogger(self.conn)
        self.tools = HealthcareTools(self.conn, self.logger)
        self.memory = PatientMemory(self.conn, self.embedder)
        self.planner = Planner(self.llm)
        self.rag = RAGPipeline(self.llm, self.embedder)
        if not self.memory.store.docs:          # first run: index every patient's summary
            for p in self.conn.execute("SELECT patient_id FROM patients").fetchall():
                self._refresh_patient_summary(p["patient_id"])

    @property
    def mode(self):
        return (f"LLM={self.llm.backend} | embeddings={self.embedder.backend} | "
                f"vector store={'FAISS' if FAISS_AVAILABLE else 'NumPy fallback'}")

    # ---------- helpers ----------
    def _patient_header(self, p):
        return f"{p['name']}, {p['age']}y {p['gender']}; conditions: {p['conditions']}; allergies: {p['allergies']}"

    def summarize_history(self, patient, records):
        mem = self.memory.recall("recent visits concerns appointments", patient["patient_id"], k=3)
        mem_txt = "\n".join(f"- {m[0]['text']}" for m in mem if m[0]["kind"] != "summary") or "(none)"
        rec_txt = "\n".join(f"- {r['record_date']} [{r['record_type']}] {r['content']}" for r in records)
        if self.llm.available:
            return self.llm.invoke(HISTORY_SUMMARY_SYSTEM, HISTORY_SUMMARY_USER.format(
                patient=self._patient_header(patient), records=rec_txt, memory=mem_txt))
        dx = [r["content"].split(".")[0] for r in records if r["record_type"] == "diagnosis"]
        meds = [r["content"] for r in records if r["record_type"] == "medication"]
        alerts = [r["content"] for r in records if r["record_type"] in ("alert", "lab")]
        return (f"Diagnoses: {'; '.join(dx) or 'none recorded'}. "
                f"Current treatment: {' '.join(meds) or 'none recorded'} "
                f"Alerts: allergies - {patient['allergies']}. {' '.join(alerts[-2:])}")

    def _refresh_patient_summary(self, patient_id):
        p = dict(self.conn.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,)).fetchone())
        recs = [dict(r) for r in self.conn.execute(
            "SELECT record_date, record_type, content FROM medical_records WHERE patient_id=? ORDER BY record_date",
            (patient_id,)).fetchall()]
        if recs:
            text = f"Summary for {p['name']} ({patient_id}): " + self.summarize_history(p, recs)
            self.memory.remember(patient_id, text, kind="summary")

    def _structure_record(self, note):
        if self.llm.available:
            try:
                return json.loads(self.llm.invoke(RECORD_SYSTEM, note, json_mode=True))
            except Exception:  # noqa: BLE001
                pass
        return None

    # ---------- main loop ----------
    def run(self, query):
        run_id = "R" + uuid.uuid4().hex[:8].upper()
        t0 = time.perf_counter()
        self.logger.start_run(run_id)
        self.memory.add_turn("user", query)
        history = "\n".join(f"{t['role']}: {t['content']}" for t in self.memory.short_term[-6:-1])
        plan = self.planner.plan(query, history)
        ent = plan["entities"]
        ctx = {"patient": None}
        results = []

        for step in plan["steps"]:
            tool = step["tool"]
            out = self._execute_step(tool, ent, ctx, query)
            results.append({"id": step["id"], "goal": step["goal"], "tool": tool,
                            "success": out.get("success", False), "message": out.get("message", "")})

        final = self._compose_response(query, ctx, results)
        ok = all(r["success"] for r in results)
        latency = (time.perf_counter() - t0) * 1000
        if ctx.get("patient"):
            self.memory.remember(ctx["patient"]["patient_id"],
                                 f"{dt.date.today()}: request '{query[:120]}' -> "
                                 + "; ".join(r["message"] for r in results), kind="interaction")
        self.memory.add_turn("assistant", final)
        self.conn.execute("INSERT INTO agent_runs VALUES (?,?,?,?,?,?,?,?,?)",
                          (run_id, now_iso(), query, json.dumps(plan, default=str),
                           json.dumps(self.logger.trace, default=str), final, int(ok), latency, self.llm.backend))
        self.conn.commit()
        return {"run_id": run_id, "plan": plan, "steps": results, "context": ctx, "response": final,
                "trace": list(self.logger.trace), "success": ok, "latency_ms": round(latency, 1)}

    def _execute_step(self, tool, ent, ctx, query):
        t = self.tools
        if tool == "identify_patient":
            out = t.identify_patient(name=ent.get("patient_name"), relation=ent.get("relation"),
                                     age=ent.get("age"), condition=ent.get("condition"))
            if not out["success"] and (ent.get("patient_name") or ent.get("age")):
                label = ent.get("patient_name") or f"{(ent.get('relation') or 'patient').title()} of caller"
                out = t.register_patient(name=label, age=ent.get("age"), conditions=ent.get("condition") or "",
                                         relation=ent.get("relation") or "self")
            ctx["patient"] = out.get("patient")
            return out
        if tool in ("get_medical_history", "add_medical_record", "book_appointment") and not ctx.get("patient"):
            return {"success": False, "message": f"{tool} skipped: patient not identified"}
        if tool == "get_medical_history":
            out = t.get_medical_history(patient_id=ctx["patient"]["patient_id"])
            ctx["records"] = out.get("records", [])
            if out["success"] and ctx["records"]:
                ctx["history_summary"] = self.summarize_history(ctx["patient"], ctx["records"])
                out["message"] += " and summarised"
            return out
        if tool == "add_medical_record":
            note = ent.get("record_content") or query
            structured = self._structure_record(note)
            out = t.add_medical_record(patient_id=ctx["patient"]["patient_id"],
                                       content=(structured or {}).get("content", note),
                                       record_type=(structured or {}).get("record_type", ent.get("record_type") or "note"),
                                       structured=(structured or {}).get("structured"))
            if out["success"]:
                self._refresh_patient_summary(ctx["patient"]["patient_id"])
            return out
        if tool == "find_available_slots":
            spec = ent.get("specialty") or Planner.map_specialty(
                (ctx.get("patient") or {}).get("conditions", "") + " " + query)
            ent["specialty"] = spec
            out = t.find_available_slots(specialty=spec, preferred_date=ent.get("preferred_date"))
            if not out["success"] and ent.get("preferred_date"):      # relax the date and retry
                out = t.find_available_slots(specialty=spec)
            ctx["slots"] = out.get("slots", [])
            return out
        if tool == "book_appointment":
            for slot in ctx.get("slots", []):                       # try next slot on conflict
                out = t.book_appointment(patient_id=ctx["patient"]["patient_id"], slot_id=slot["slot_id"],
                                         reason=f"{ent.get('condition') or 'consultation'} - {ent.get('specialty')}")
                if out["success"]:
                    ctx["appointment"] = out["appointment"]
                    return out
            return {"success": False, "message": "No slot could be booked"}
        if tool == "search_medical_info":
            q = ent.get("info_query") or query
            out = t.search_medical_info(query=q)
            ctx["documents"] = out.get("documents", [])
            ctx["info_query"] = q
            return out
        if tool == "rag_summarize":
            if not ctx.get("documents"):
                return {"success": False, "message": "Nothing to summarise"}
            t0 = time.perf_counter()
            p = ctx.get("patient")
            pctx = f"{p['age']}-year-old with {p['conditions']}" if p else (
                f"{ent.get('age')}-year-old with {ent.get('condition')}" if ent.get("age") else "")
            res = self.rag.summarize(ctx["info_query"], ctx["documents"], pctx)
            ctx["info_summary"] = res
            self.conn.execute("INSERT INTO info_summaries (ts, query, summary, sources) VALUES (?,?,?,?)",
                              (now_iso(), ctx["info_query"], res["summary"], json.dumps(res["sources"])))
            self.conn.commit()
            msg = f"Summary generated from {len(res['sources'])} sources"
            self.logger.log("rag_summarize", {"query": ctx["info_query"]}, msg, True, (time.perf_counter() - t0) * 1000)
            return {"success": True, "message": msg}
        return {"success": False, "message": f"Unknown tool {tool}"}

    def _compose_response(self, query, ctx, results):
        if self.llm.available:
            payload = {"steps": results, "patient": ctx.get("patient"), "history_summary": ctx.get("history_summary"),
                       "appointment": ctx.get("appointment"),
                       "info_summary": (ctx.get("info_summary") or {}).get("summary")}
            try:
                return self.llm.invoke(FINAL_SYSTEM, FINAL_USER.format(query=query,
                                                                       results=json.dumps(payload, default=str)))
            except Exception:  # noqa: BLE001
                pass
        parts = []
        p = ctx.get("patient")
        if p:
            parts.append(f"**Patient:** {p['name']} ({p['patient_id']}), {p['age']} years.")
        if ctx.get("history_summary"):
            parts.append(f"**History summary:** {ctx['history_summary']}")
        if ctx.get("appointment"):
            a = ctx["appointment"]
            when = dt.datetime.fromisoformat(a["slot_start"]).strftime("%A %d %b %Y, %I:%M %p")
            parts.append(f"**Appointment confirmed:** {a['doctor']} at {a['hospital']} on {when} "
                         f"(ref {a['appointment_id']}).")
        if ctx.get("info_summary"):
            parts.append(f"**Latest information:** {ctx['info_summary']['summary']}")
        failed = [r for r in results if not r["success"]]
        for f in failed:
            parts.append(f"Note: step '{f['goal']}' did not complete ({f['message']}).")
        if not parts:
            parts.append("I could not complete that request. Please share the patient's name or more detail.")
        return "\n\n".join(parts)


# %% [section] 10. Evaluation (QAEvalChain + module metrics)
INFO_EVAL_SET = [
    {"query": "What are the latest treatment options for chronic kidney disease?",
     "answer": "Blood pressure control with ACE inhibitors or ARBs, SGLT2 inhibitors to slow progression, "
               "blood sugar control, diet changes, and dialysis or transplant if kidneys fail."},
    {"query": "Which medicines slow kidney function loss in chronic kidney disease?",
     "answer": "SGLT2 inhibitors such as dapagliflozin and empagliflozin; also ACE inhibitors or ARBs."},
    {"query": "What painkillers should people with chronic kidney disease avoid?",
     "answer": "NSAIDs such as ibuprofen should be avoided."},
    {"query": "How is hypertension treated?",
     "answer": "Lifestyle changes like less salt and more activity, plus medicines such as ACE inhibitors, "
               "ARBs, calcium channel blockers and diuretics."},
    {"query": "What is the main cause of COPD and how is it managed?",
     "answer": "Smoking is the main cause; management includes stopping smoking, bronchodilator inhalers, "
               "pulmonary rehabilitation and vaccines."},
    {"query": "How is asthma treated?",
     "answer": "Inhaled corticosteroid controllers, often with long-acting bronchodilators, quick-relief inhalers, "
               "and avoiding triggers."},
]

PLANNER_EVAL_SET = [
    ("My 70-year-old father has chronic kidney disease. I want to book a nephrologist for him. "
     "Also, can you summarize latest treatment methods?",
     {"identify_patient", "get_medical_history", "find_available_slots", "book_appointment",
      "search_medical_info", "rag_summarize"}),
    ("Book a cardiologist appointment for John Mathews next week",
     {"identify_patient", "get_medical_history", "find_available_slots", "book_appointment"}),
    ("Summarize the medical history of patient Fatima Al Mansoori",
     {"identify_patient", "get_medical_history"}),
    ("Update record for patient Priya Nair: prescribed levothyroxine 75 mcg daily",
     {"identify_patient", "add_medical_record"}),
    ("What are the symptoms and treatment options for asthma?",
     {"search_medical_info", "rag_summarize"}),
]

HISTORY_FACTS = {"P001": ["kidney", "38", "sulfa", "nsaid", "potassium", "losartan"]}


def _get_qa_eval_chain(llm):
    if not llm.available or llm.lc_llm is None:
        return None
    for path in ("langchain.evaluation.qa", "langchain_classic.evaluation.qa"):
        try:
            mod = __import__(path, fromlist=["QAEvalChain"])
            return mod.QAEvalChain.from_llm(llm.lc_llm)
        except Exception:  # noqa: BLE001
            continue
    return None


def evaluate_agent(agent, run_label=None):
    """Runs all evaluations, stores rows in eval_results, returns a dict of DataFrames."""
    run_label = run_label or "E" + dt.datetime.now().strftime("%m%d%H%M%S")
    rows = []
    agent.logger.start_run(run_label)

    # 1) Medical information accuracy (QAEvalChain or similarity fallback)
    predictions = []
    for ex in INFO_EVAL_SET:
        docs = agent.tools.search_medical_info(query=ex["query"]).get("documents", [])
        res = agent.rag.summarize(ex["query"], docs) if docs else {"summary": ""}
        predictions.append({"query": ex["query"], "result": res["summary"]})
    chain = _get_qa_eval_chain(agent.llm)
    if chain:
        graded = chain.evaluate(INFO_EVAL_SET, predictions, question_key="query",
                                answer_key="answer", prediction_key="result")
        grades = [g.get("results", g.get("text", "")).strip() for g in graded]
        method = "QAEvalChain"
    else:
        grades = []
        for ex, pred in zip(INFO_EVAL_SET, predictions):
            sim = float(agent.embedder.embed([ex["answer"]])[0] @ agent.embedder.embed([pred["result"]])[0])
            key_terms = set(re.findall(r"[a-z]{5,}", ex["answer"].lower()))
            recall = len([w for w in key_terms if w in pred["result"].lower()]) / max(len(key_terms), 1)
            score = 0.5 * sim + 0.5 * recall
            grades.append(f"{'CORRECT' if score >= 0.35 else 'INCORRECT'} ({score:.2f})")
        method = "similarity + key-term recall (offline)"
    for ex, pred, g in zip(INFO_EVAL_SET, predictions, grades):
        rows.append(("medical_info", ex["query"], ex["answer"], pred["result"], g,
                     1.0 if g.upper().startswith("CORRECT") else 0.0))

    # 2) Planner accuracy (tool-set precision / recall)
    for q, expected in PLANNER_EVAL_SET:
        got = {s["tool"] for s in agent.planner.plan(q)["steps"]}
        precision = len(got & expected) / max(len(got), 1)
        recall = len(got & expected) / len(expected)
        f1 = 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows.append(("planner", q, ", ".join(sorted(expected)), ", ".join(sorted(got)),
                     f"P={precision:.2f} R={recall:.2f}", round(f1, 3)))

    # 3) History summary fact recall
    for pid, facts in HISTORY_FACTS.items():
        p = dict(agent.conn.execute("SELECT * FROM patients WHERE patient_id=?", (pid,)).fetchone())
        recs = agent.tools.get_medical_history(patient_id=pid)["records"]
        summ = agent.summarize_history(p, recs).lower()
        hit = [f for f in facts if f in summ]
        rows.append(("history_summary", f"Summarise {p['name']}", ", ".join(facts), summ[:400],
                     f"{len(hit)}/{len(facts)} facts", len(hit) / len(facts)))

    ts = now_iso()
    agent.conn.executemany("INSERT INTO eval_results (ts, eval_run, module, question, expected, predicted, grade, score)"
                           " VALUES (?,?,?,?,?,?,?,?)", [(ts, run_label) + r for r in rows])
    agent.conn.commit()
    detail = pd.DataFrame(rows, columns=["module", "question", "expected", "predicted", "grade", "score"])
    summary = detail.groupby("module")["score"].agg(["count", "mean"]).rename(columns={"mean": "avg_score"})
    return {"method": method, "detail": detail, "summary": summary.reset_index(), "run": run_label}


def tool_metrics(conn):
    """Success rate and latency per tool, from the tool_logs table."""
    df = table_df(conn, "SELECT tool, success, latency_ms FROM tool_logs")
    if df.empty:
        return df
    return (df.groupby("tool").agg(calls=("success", "size"), success_rate=("success", "mean"),
                                   avg_latency_ms=("latency_ms", "mean"))
              .round({"success_rate": 3, "avg_latency_ms": 1}).reset_index())


def booking_metrics(conn):
    calls = table_df(conn, "SELECT success FROM tool_logs WHERE tool='book_appointment'")
    double = conn.execute("SELECT COUNT(*) FROM (SELECT slot_id FROM appointments WHERE status='Confirmed' "
                          "GROUP BY slot_id HAVING COUNT(*) > 1)").fetchone()[0]
    return {"booking_attempts": len(calls),
            "booking_success_rate": round(float(calls["success"].mean()), 3) if len(calls) else None,
            "double_bookings": double}
