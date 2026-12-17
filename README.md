# Agentic Healthcare Assistant for Medical Task Automation

Capstone project - Applied Generative AI Specialisation (Simplilearn)

Repository: https://github.com/asknirajsharma-ctrl/agentic-healthcare-assistant

A virtual medical assistant that plans and executes multi-step healthcare tasks:
book appointments, manage and summarise patient history, and search trusted sources
(MedlinePlus, WHO) using an agent + RAG + FAISS memory, with a Streamlit LLMOps dashboard.

## Files
| File | What it is |
|---|---|
| `Agentic_Healthcare_Assistant.ipynb` | Main notebook: full source code, explanations, demo runs, evaluation |
| `healthcare_agent.py` | Agent core (same code as the notebook sections), imported by the app |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python packages |

## Quick start
```bash
git clone https://github.com/asknirajsharma-ctrl/agentic-healthcare-assistant.git
cd agentic-healthcare-assistant
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."   # optional - without it the project runs in offline demo mode
jupyter notebook Agentic_Healthcare_Assistant.ipynb   # run all cells
streamlit run app.py
```
On Windows use `set OPENAI_API_KEY=sk-...`.

## Modes
* **LLM mode** (`OPENAI_API_KEY` set): GPT planner, GPT summaries and RAG answers, OpenAI embeddings, QAEvalChain grading.
* **Offline mode** (no key): rule-based planner, hashing embeddings, extractive summaries, similarity-based grading.

Optional: `TAVILY_API_KEY` adds web search restricted to who.int / nih.gov / medlineplus.gov.

## Sample request
> My 70-year-old father has chronic kidney disease. I want to book a nephrologist for him.
> Also, can you summarize latest treatment methods?

The agent identifies the patient, summarises his history, books the earliest nephrologist slot,
and summarises current CKD treatments with cited sources.

## Dashboard views
Assistant (chat, plan breakdown, tool trace, memory) · Patient view · Doctor view ·
Real-time appointment tracker · Latest medical information · Evaluation metrics · Memory & logs

All patient data is synthetic. This is a learning project, not a medical device or medical advice.
