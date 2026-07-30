# Supply Chain Disruption Response System

A multi-agent system that takes a shipment disruption query (e.g. "shipment delays in the Middle East via Sea Freight"), retrieves similar historical incidents, looks up every real route option available, checks live weather/port/news conditions, and generates a written recommendation with real cost and transit time figures. Built as an MSc capstone project during a Computacenter internship.

## What this actually does

- **Tab 1 (Logistics Disruption Hub)**: for Sea Freight, Air Freight, Air Charter, Express Courier, and Rail Freight disruptions tied to a specific origin, destination, region, or port. Runs the full pipeline below.
- **Tab 2 (Incident Knowledge Base)**: for everything else (warehouse issues, documentation errors, system outages, and similar). RAG lookup only, no live intelligence.

## Architecture

```
React frontend
      │
FastAPI backend (main.py)
      │
LangGraph orchestration (pipeline.py)
      │
Query Parser → Retrieval Agent → Routing Agent → Supervisor
      → (Web Search / Weather / Port Status, category-dependent)
      → FX Agent → Prescriptive Analyzer → PDF Report Generator
      │
Data layer: utils.py (520k incident dataset, FAISS, embeddings, NetworkX)
            routing.py (synthetic_routes.csv, real coordinates, cost/transit lookup)
```

**Key design decision**: route recommendations do not come from a constraint solver. An earlier version used PuLP for linear-programming-based optimisation (kept in `legacy code/` for reference), but two simultaneous hard constraints (budget and transit time) made it fail on a large share of realistic queries, and the design conflicted with the system's actual goal: reasoning over live, uncertain conditions rather than solving a fixed math problem. The current routing agent instead returns every real route option with no filtering, and the prescriptive analyzer (Groq) judges which options are affected by current conditions, reading each route's real transit countries against live weather, port, and news data at query time. No route is ever pre-labelled as risky in the dataset itself.

## Tech stack

- **Backend**: Python, FastAPI, LangGraph, FAISS, sentence-transformers, pandas, ReportLab
- **Frontend**: React (Vite), Recharts, react-simple-maps
- **LLM / external APIs**: Groq (llama-3.3-70b-versatile), Tavily (news search), Open-Meteo (weather), open.er-api.com (FX rates)

## Folder structure

```
main.py                        FastAPI backend
pipeline.py                    LangGraph agent pipeline
routing.py                     Route lookup (replaces PuLP)
utils.py                       Shared data loading, FAISS, RAG, KPI calculation

supply_chain_incidents_enriched.zip    Main dataset, zipped (unzip before running)
synthetic_routes.csv                   Route reference dataset
node_coords.json                       Warehouse/country coordinates (legacy graph)
embeddings.npy, faiss_index.bin        NOT included, see Setup below

frontend/                      React app
legacy code/                   Retired PuLP models, old data pipeline stages, superseded notebooks
                                (intermediate CSVs not included, see Setup below)

phase1_clean.ipynb             Data cleaning
phase1_eda.ipynb               Exploratory analysis
phase1_embeddings.ipynb        Embedding generation (run once)
phase1_rag_pipeline.ipynb      RAG pipeline testing
phase2_langgraph.ipynb         Full agent pipeline (notebook form)
networkx.ipynb                 Route network visualisation
comparison.ipynb               Keyword vs RAG vs Full Agentic evaluation
```

Sample generated PDF reports are kept locally and are not part of this public repository.

## Setup

### 1. Clone and install Python dependencies

```powershell
git clone https://github.com/miloneemishra/CC-Internship-Assignment-6-Capstone-Supply-Chain-Disruption-System.git
cd CC-Internship-Assignment-6-Capstone-Supply-Chain-Disruption-System
pip install pandas numpy faiss-cpu networkx requests sentence-transformers python-dotenv fastapi uvicorn pulp reportlab tavily-python --break-system-packages
```

### 2. Unzip the main dataset

`supply_chain_incidents_enriched.csv` is 391MB uncompressed, over GitHub's 100MB file limit, so it's committed as `supply_chain_incidents_enriched.zip` (75MB) instead. Unzip it in the project root before running anything:

```powershell
Expand-Archive -Path supply_chain_incidents_enriched.zip -DestinationPath .
```

This should produce `supply_chain_incidents_enriched.csv` directly in the project root, the exact filename `utils.py` and every notebook expects.

### 3. Regenerate the embeddings and FAISS index

`embeddings.npy` and `faiss_index.bin` are not included either (also too large, and fully reproducible). Run `phase1_embeddings.ipynb` once against the unzipped CSV to regenerate both. This takes 2-3 hours on CPU.

### 4. Set up API keys

Copy `.env.example` to `.env` and fill in real values:
```
GROQ_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```
Get a free Groq key at console.groq.com and a free Tavily key at tavily.com.

### 5. Start the backend

```powershell
python -m uvicorn main:app --reload --port 8000
```
Confirm it's running at `http://localhost:8000/api/health`.

### 6. Start the frontend

```powershell
cd frontend
npm install --legacy-peer-deps
npm run dev
```
Open the printed local URL in your browser.

## Known limitations

- Runs on a synthetic training dataset (520,386 incidents), not real company shipment history.
- `synthetic_routes.csv` cost/transit figures are a mix of real historical averages (where the incident dataset had coverage), regional averages, and a distance-based formula calibrated against published industry rate ranges, not live carrier quotes. Each row is tagged with which of the three applies.
- Live news/weather coverage depends on a location being newsworthy enough to have recent articles; a quiet location will show less information, not necessarily because nothing is happening there.
- Tab 1 is scoped to Sea/Air/Air Charter/Express Courier/Rail Freight disruptions tied to a specific route. Queries outside this scope are meant to be redirected to Tab 2 by category classification, but this is not a hard backend block, the frontend states the scope directly to the user instead.
- The evaluation notebook (`comparison.ipynb`) currently covers 3 test cases, not the full 18-20 planned, due to Groq/Tavily free-tier API limits.
- Three earlier-stage dataset files (`legacy code/supply_chain_incidents_1500000.csv`, `_realistic.csv`, `_cleaned.csv`) are not included in this repository (each 290-570MB). They document the enrichment pipeline's progression but are not required to run anything current.

## Evaluation

See `comparison.ipynb` for a comparison of Keyword Search vs RAG-only vs the Full Agentic system across 3 test cases, scored on relevance, actionability, and completeness.