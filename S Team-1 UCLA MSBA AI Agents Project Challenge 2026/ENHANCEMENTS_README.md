# Enhancements: What-If Scenario + Human-in-the-Loop + Frontend

Built on top of the Self-Correction & Audit Loop by the team.
**Zero changes to teammate's nodes or prompt logic — everything is additive.**

---

## What was added

### 1. What-If Scenario Simulation (Enhancement #2)
- **`ScenarioAgent`** — new agent that simulates a user-supplied disruption
- Runs between the `weather` and `planner` nodes
- Produces a KPI delta table (Baseline vs Under Scenario), critical risks, contingency actions, and a GO/CONDITIONAL-GO/NO-GO recommendation
- Skipped automatically when `scenario_request` is empty (no overhead on standard runs)

### 2. Human-in-the-Loop Checkpoint (Enhancement #4)
- **`node_human_checkpoint`** — inserted between `audit` (pass) and `report`
- Blocks the background thread via `threading.Event` when route risk ≥ threshold
- Manager reviews the dispatch plan in the frontend and clicks Approve / Reject
- Decision + notes flow into the final HTML report ("Manager Review" section)
- Falls through silently when `require_human_approval=False` (backward-compatible with `main.py`)

### 3. FastAPI Server (`api.py`)
- `POST /start` — start a run with scenario + HITL config
- `GET  /status/{id}` — poll progress + outputs
- `GET  /stream/{id}` — Server-Sent Events for live node updates
- `POST /approve/{id}` — submit manager decision
- `GET  /report/{id}` — return the finished HTML report

### 4. Frontend (`frontend.html`)
- Sidebar: data source paths, scenario textarea, HITL toggle + threshold
- Pipeline progress tracker (live via SSE, polling fallback)
- Approval panel — appears automatically when pipeline is paused
- Report viewer (iframe) + "Open in new tab" button

---

## Files added / changed

| File | Change |
|------|--------|
| `hitl_store.py` | **NEW** — threading store for HITL events |
| `api.py` | **NEW** — FastAPI server |
| `frontend.html` | **NEW** — single-page UI |
| `prompts.py` | **ADDED** `SCENARIO_PROMPT` at bottom |
| `agents.py` | **ADDED** `run_scenario_agent()` + import |
| `graph.py` | **ADDED** AppState fields, `node_scenario`, `node_human_checkpoint`; `route_after_audit` returns `"human_checkpoint"` instead of `"report"`; `node_report` passes new fields to `run_report_agent` |

---

## Setup

### 1. Install new dependencies
```bash
pip install fastapi uvicorn "uvicorn[standard]"
# or add to requirements.txt:
# fastapi>=0.111.0
# uvicorn>=0.29.0
```

### 2. Drop the files into your project root
```
your-project/
├── hitl_store.py       ← new
├── api.py              ← new
├── frontend.html       ← new
├── prompts.py          ← replace (additive)
├── agents.py           ← replace (additive)
├── graph.py            ← replace (additive)
└── ... (everything else unchanged)
```

### 3. Start the API server
```bash
# Make sure your .env is present (OPENAI_API_KEY etc.)
uvicorn api:app --reload --port 8000
```

### 4. Open the frontend
Just open `frontend.html` in any browser — no build step needed.  
The API URL field defaults to `http://localhost:8000`.

### 5. `main.py` still works unchanged
The original CLI entry point is fully backward-compatible.  
`require_human_approval` defaults to `False`, so HITL is off.  
`scenario_request` defaults to `""`, so ScenarioAgent is skipped.

---

## Example scenario prompts to try

- `"One refrigerated truck is out of service. Simulate dispatch with 1 fewer cold-chain vehicle."`
- `"An urgent oncology request from Mass General adds 20% volume spike. All Tier 1 items."`
- `"A road closure on I-95 between New Haven and Providence forces a 45-min detour."`
- `"Driver shortage: only 2 of the 3 scheduled drivers are available today."`
