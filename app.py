"""
Streamlit dashboard for the Agentic Healthcare Assistant.
Run:  streamlit run app.py
"""
import json
import datetime as dt

import pandas as pd
import streamlit as st

from healthcare_agent import (HealthcareAgent, evaluate_agent, tool_metrics, booking_metrics, table_df)

st.set_page_config(page_title="Agentic Healthcare Assistant", page_icon="🩺", layout="wide")

SCENARIOS = {
    "Sample: father with CKD (book + treatments)":
        "My 70-year-old father has chronic kidney disease. I want to book a nephrologist for him. "
        "Also, can you summarize latest treatment methods?",
    "Book cardiologist for a named patient":
        "Book a cardiologist appointment for John Mathews next week",
    "Summarise a patient's history":
        "Summarize the medical history of patient Fatima Al Mansoori",
    "Attendant updates a record":
        "Update record for patient Priya Nair: prescribed levothyroxine 75 mcg daily",
    "Disease information only":
        "What are the symptoms and treatment options for asthma?",
    "New patient (not in system)":
        "My 66-year-old mother has asthma, please book a pulmonologist for her on Monday",
}


@st.cache_resource
def load_agent():
    return HealthcareAgent()


agent = load_agent()
conn = agent.conn

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("🩺 Healthcare Agent")
    st.caption(agent.mode)
    page = st.radio("View", ["💬 Assistant", "🧑 Patient view", "👨‍⚕️ Doctor view", "📅 Appointment tracker",
                             "📚 Medical information", "📊 Evaluation", "🧠 Memory & logs"])
    st.divider()
    if st.button("Reset demo data", help="Recreates the database with fresh slots"):
        st.cache_resource.clear()
        HealthcareAgent(reset_db=True)
        st.session_state.clear()
        st.rerun()
    st.caption("Demo data only. Not for real clinical use.")


def show_run(result):
    st.markdown(result["response"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Steps", len(result["steps"]))
    c2.metric("Steps succeeded", sum(s["success"] for s in result["steps"]))
    c3.metric("Latency (ms)", result["latency_ms"])
    t1, t2, t3, t4 = st.tabs(["Plan breakdown", "Tool trace", "Memory", "Sources"])
    with t1:
        plan = result["plan"]
        st.write(f"**Intent:** {plan.get('intent_summary')}  |  **Planner:** {plan.get('planner')}")
        st.json(plan.get("entities", {}), expanded=False)
        steps = pd.DataFrame(result["steps"])
        steps["status"] = steps["success"].map({True: "✅", False: "❌"})
        st.dataframe(steps[["id", "goal", "tool", "status", "message"]], hide_index=True, use_container_width=True)
    with t2:
        st.dataframe(pd.DataFrame(result["trace"]), hide_index=True, use_container_width=True)
    with t3:
        st.write("**Short-term memory (recent turns)**")
        st.dataframe(pd.DataFrame(agent.memory.short_term), hide_index=True, use_container_width=True)
        p = result["context"].get("patient")
        if p:
            st.write(f"**Long-term memory recalled for {p['name']} (FAISS similarity)**")
            hits = agent.memory.recall("history appointments treatment", p["patient_id"], k=5)
            st.dataframe(pd.DataFrame([{"score": round(s, 3), "kind": d["kind"], "ts": d["ts"], "text": d["text"]}
                                       for d, s in hits]), hide_index=True, use_container_width=True)
    with t4:
        info = result["context"].get("info_summary")
        if info:
            for s in info["sources"]:
                st.markdown(f"- [{s['source']}]({s['url']})")
            st.caption(f"Retrieval scores: {info['scores']}")
        else:
            st.caption("No information search in this request.")


# ---------------- Pages ----------------
if page == "💬 Assistant":
    st.header("Virtual medical assistant")
    choice = st.selectbox("Try a test scenario", ["(type your own)"] + list(SCENARIOS))
    default = SCENARIOS.get(choice, "")
    query = st.text_area("Request", value=default, height=90,
                         placeholder="e.g. Book a nephrologist for my 70-year-old father with CKD")
    if st.button("Run agent", type="primary") and query.strip():
        with st.spinner("Planning and executing..."):
            st.session_state["last_run"] = agent.run(query.strip())
            st.session_state.setdefault("history", []).append(st.session_state["last_run"])
    if "last_run" in st.session_state:
        show_run(st.session_state["last_run"])
    if st.session_state.get("history"):
        with st.expander(f"Session history ({len(st.session_state['history'])} runs)"):
            for r in reversed(st.session_state["history"]):
                st.write(f"**{r['run_id']}** - {r['plan']['intent_summary']} - "
                         f"{'✅' if r['success'] else '⚠️'}")

elif page == "🧑 Patient view":
    st.header("Patient view")
    patients = table_df(conn, "SELECT * FROM patients ORDER BY patient_id")
    pid = st.selectbox("Patient", patients["patient_id"],
                       format_func=lambda x: f"{x} - {patients.set_index('patient_id').loc[x, 'name']}")
    p = patients.set_index("patient_id").loc[pid]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Age", int(p["age"]) if pd.notna(p["age"]) else "-")
    c2.metric("Gender", p["gender"] or "-")
    c3.metric("Contact", f"{p['contact_name'] or '-'} ({p['relation_to_contact']})")
    c4.metric("Allergies", p["allergies"] or "-")
    st.write(f"**Conditions:** {p['conditions']}")
    records = table_df(conn, "SELECT record_date, record_type, content, added_by FROM medical_records "
                             "WHERE patient_id=? ORDER BY record_date DESC", (pid,))
    if st.button("Generate AI history summary"):
        recs = records.sort_values("record_date").to_dict("records")
        st.info(agent.summarize_history(dict(p, patient_id=pid), recs) if recs else "No records yet.")
    st.subheader("Medical records")
    st.dataframe(records, hide_index=True, use_container_width=True)
    st.subheader("Appointments")
    st.dataframe(table_df(conn, "SELECT a.appointment_id, a.slot_start, d.name AS doctor, d.specialty, a.status "
                                "FROM appointments a JOIN doctors d ON d.doctor_id=a.doctor_id "
                                "WHERE a.patient_id=? ORDER BY a.slot_start", (pid,)),
                 hide_index=True, use_container_width=True)
    st.subheader("Attendant: add / update history")
    with st.form("add_record", clear_on_submit=True):
        rtype = st.selectbox("Record type", ["note", "diagnosis", "medication", "lab", "alert"])
        content = st.text_area("Details (free text is fine)")
        if st.form_submit_button("Save record") and content.strip():
            out = agent.tools.add_medical_record(patient_id=pid, content=content.strip(), record_type=rtype)
            agent._refresh_patient_summary(pid)
            st.success(out["message"]) if out["success"] else st.error(out["message"])

elif page == "👨‍⚕️ Doctor view":
    st.header("Doctor view")
    doctors = table_df(conn, "SELECT * FROM doctors")
    did = st.selectbox("Doctor", doctors["doctor_id"],
                       format_func=lambda x: " - ".join(doctors.set_index("doctor_id").loc[x, ["name", "specialty"]]))
    slots = table_df(conn, "SELECT slot_start, is_booked FROM slots WHERE doctor_id=? ORDER BY slot_start", (did,))
    c1, c2, c3 = st.columns(3)
    c1.metric("Total slots", len(slots))
    c2.metric("Booked", int(slots["is_booked"].sum()))
    c3.metric("Utilisation", f"{slots['is_booked'].mean():.0%}" if len(slots) else "-")
    st.subheader("Agent-booked appointments")
    st.dataframe(table_df(conn, "SELECT a.appointment_id, a.slot_start, p.name AS patient, p.age, p.conditions, "
                                "a.reason, a.status FROM appointments a JOIN patients p ON p.patient_id=a.patient_id "
                                "WHERE a.doctor_id=? ORDER BY a.slot_start", (did,)),
                 hide_index=True, use_container_width=True)
    st.subheader("Schedule by day (booked / total)")
    if len(slots):
        slots["day"] = pd.to_datetime(slots["slot_start"]).dt.date
        st.bar_chart(slots.groupby("day")["is_booked"].agg(["sum", "count"])
                     .rename(columns={"sum": "booked", "count": "total"}))

elif page == "📅 Appointment tracker":
    st.header("Real-time appointment tracking")

    def tracker():
        appts = table_df(conn, "SELECT a.appointment_id, a.booked_at, a.slot_start, p.name AS patient, "
                               "d.name AS doctor, d.specialty, a.status FROM appointments a "
                               "JOIN patients p ON p.patient_id=a.patient_id JOIN doctors d ON d.doctor_id=a.doctor_id "
                               "ORDER BY a.booked_at DESC")
        c1, c2, c3 = st.columns(3)
        c1.metric("Confirmed", int((appts["status"] == "Confirmed").sum()) if len(appts) else 0)
        c2.metric("Cancelled", int((appts["status"] == "Cancelled").sum()) if len(appts) else 0)
        c3.metric("Last refresh", dt.datetime.now().strftime("%H:%M:%S"))
        st.dataframe(appts, hide_index=True, use_container_width=True)
        return appts

    if hasattr(st, "fragment") and st.toggle("Auto-refresh every 5 seconds", value=True):
        appts = st.fragment(run_every=5)(tracker)()
    else:
        appts = tracker()
        st.button("Refresh")
    active = table_df(conn, "SELECT appointment_id FROM appointments WHERE status='Confirmed'")
    if len(active):
        cancel_id = st.selectbox("Cancel an appointment", active["appointment_id"])
        if st.button("Cancel selected"):
            out = agent.tools.cancel_appointment(appointment_id=cancel_id)
            st.success(out["message"]) if out["success"] else st.error(out["message"])
            st.rerun()

elif page == "📚 Medical information":
    st.header("Latest retrieved medical information")
    q = st.text_input("Quick search (MedlinePlus / WHO)", placeholder="e.g. treatment for type 2 diabetes")
    if st.button("Search & summarise") and q:
        res = agent.run(q)
        st.success("Done - see the newest entry below.")
    summaries = table_df(conn, "SELECT ts, query, summary, sources FROM info_summaries ORDER BY id DESC LIMIT 20")
    for _, row in summaries.iterrows():
        with st.expander(f"{row['ts']} - {row['query']}", expanded=_ == 0):
            st.write(row["summary"])
            for s in json.loads(row["sources"]):
                st.markdown(f"- [{s['source']}]({s['url']})")

elif page == "📊 Evaluation":
    st.header("Model evaluation & tool success")
    if st.button("Run evaluation suite", type="primary"):
        with st.spinner("Evaluating medical info (QAEvalChain), planner and history summaries..."):
            st.session_state["eval"] = evaluate_agent(agent)
    ev = st.session_state.get("eval")
    if ev:
        st.write(f"**Grading method:** {ev['method']}  |  **Run:** {ev['run']}")
        cols = st.columns(len(ev["summary"]))
        for col, (_, row) in zip(cols, ev["summary"].iterrows()):
            col.metric(row["module"], f"{row['avg_score']:.0%}", f"{int(row['count'])} cases")
        st.dataframe(ev["detail"], hide_index=True, use_container_width=True)
    st.subheader("Tool success rate & latency")
    tm = tool_metrics(conn)
    if len(tm):
        c1, c2 = st.columns(2)
        c1.bar_chart(tm.set_index("tool")["success_rate"])
        c2.bar_chart(tm.set_index("tool")["avg_latency_ms"])
        st.dataframe(tm, hide_index=True, use_container_width=True)
    st.subheader("Booking metrics")
    st.json(booking_metrics(conn))
    hist = table_df(conn, "SELECT eval_run, module, AVG(score) AS avg_score FROM eval_results GROUP BY eval_run, module")
    if len(hist):
        st.subheader("Evaluation history")
        st.line_chart(hist.pivot(index="eval_run", columns="module", values="avg_score"))

elif page == "🧠 Memory & logs":
    st.header("Agent memory traces, planning and tool logs")
    runs = table_df(conn, "SELECT run_id, ts, query, success, latency_ms, plan_json, trace_json "
                          "FROM agent_runs ORDER BY ts DESC")
    st.subheader("Agent runs")
    st.dataframe(runs[["run_id", "ts", "query", "success", "latency_ms"]], hide_index=True, use_container_width=True)
    if len(runs):
        rid = st.selectbox("Inspect run", runs["run_id"])
        row = runs.set_index("run_id").loc[rid]
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Planning breakdown**")
            st.json(json.loads(row["plan_json"]))
        with c2:
            st.write("**Execution trace**")
            st.dataframe(pd.DataFrame(json.loads(row["trace_json"])), hide_index=True, use_container_width=True)
    st.subheader("Tool usage: success vs failure")
    logs = table_df(conn, "SELECT ts, run_id, tool, success, latency_ms, output_summary, error FROM tool_logs "
                          "ORDER BY id DESC")
    if len(logs):
        counts = logs.assign(result=logs["success"].map({1: "success", 0: "failure"})) \
                     .pivot_table(index="tool", columns="result", values="ts", aggfunc="count", fill_value=0)
        st.bar_chart(counts)
        only_fail = st.checkbox("Show failures only")
        st.dataframe(logs[logs["success"] == 0] if only_fail else logs, hide_index=True, use_container_width=True)
    st.subheader("Long-term memory (stored in FAISS + SQLite)")
    st.caption(f"{len(agent.memory.store.docs)} vectors in the memory index")
    st.dataframe(table_df(conn, "SELECT ts, patient_id, kind, text FROM memory ORDER BY id DESC"),
                 hide_index=True, use_container_width=True)
