"""
api.py — FastAPI server for the SeeWeeS multi-agent dispatch system.

Exposes:
  POST /start          Start a pipeline run (with optional scenario + HITL)
  GET  /status/{id}    Poll run progress and outputs
  GET  /stream/{id}    Server-Sent Events stream for live progress
  POST /approve/{id}   Submit manager approval decision
  GET  /report/{id}    Return the finished HTML report
  GET  /health         Liveness check

Run with:
    uvicorn api:app --reload --port 8000
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

from tracing import init_langsmith_tracing
init_langsmith_tracing()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

import hitl_store
from graph import build_graph

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="SeeWeeS Dispatch API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build a single graph instance (thread-safe for multiple concurrent runs)
_graph = build_graph()

# In-memory run store  { run_id: RunRecord }
_runs: Dict[str, Dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    pdf_path: str = "data/SeeWeeS Specialty Dispatch Playbook.pdf"
    csv_path: str = "data/Incoming_shipment_03_06.csv"
    scenario_request: str = ""
    require_human_approval: bool = True
    human_review_threshold: int = 2


class ApprovalRequest(BaseModel):
    approval: str = "approved"   # "approved" or "rejected"
    notes: str = ""


# ---------------------------------------------------------------------------
# Internal: run the graph in a background thread
# ---------------------------------------------------------------------------

# Human-readable labels for each LangGraph node
_NODE_LABELS: Dict[str, str] = {
    "pdf_context":       "📄 Extracting PDF business context",
    "csv_analysis":      "📊 Analyzing shipment CSV + KPIs",
    "weather":           "🌦️  Fetching I-95 corridor weather",
    "scenario":          "🔮 Running what-if scenario simulation",
    "planner":           "🗺️  Building dispatch plan",
    "audit":             "🔍 Auditing plan against playbook",
    "human_checkpoint":  "👤 Waiting for manager approval",
    "report":            "📝 Generating leadership report",
    "email":             "📧 Sending report email",
}


def _run_graph_task(run_id: str, initial_state: dict) -> None:
    run = _runs[run_id]
    try:
        for chunk in _graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                label = _NODE_LABELS.get(node_name, node_name)

                # Human checkpoint: detect when pipeline is blocked waiting
                if node_name == "human_checkpoint" and node_output.get("human_review_required"):
                    _record_progress(run, node_name, "completed", label)
                elif node_name == "human_checkpoint":
                    _record_progress(run, node_name, "skipped", label + " (auto-pass)")
                else:
                    _record_progress(run, node_name, "completed", label)

                # Capture key outputs for the status endpoint
                for key in (
                    "weather_risk", "dispatch_plan", "ops_insights",
                    "audit_feedback", "audit_passed", "audit_iterations",
                    "scenario_analysis", "human_approval", "human_notes",
                    "human_review_required",
                ):
                    if key in node_output:
                        run["outputs"][key] = node_output[key]

                # Store report HTML separately (can be large)
                if "report_html" in node_output:
                    run["report_html"] = node_output["report_html"]

                # Broadcast event to SSE listeners
                _broadcast(run_id, {"type": "node_complete", "node": node_name, "label": label})

        run["status"] = "completed"
        _broadcast(run_id, {"type": "completed"})

    except Exception as exc:
        run["status"] = "error"
        run["error"] = str(exc)
        run["traceback"] = traceback.format_exc()
        _broadcast(run_id, {"type": "error", "message": str(exc)})


def _record_progress(run: dict, node: str, status: str, label: str) -> None:
    run["progress"].append({
        "node": node,
        "label": label,
        "status": status,
        "ts": time.time(),
    })


# ---------------------------------------------------------------------------
# SSE broadcast helpers
# ---------------------------------------------------------------------------

# run_id → list of SSE queues (one per connected browser tab)
_sse_queues: Dict[str, list] = {}


def _broadcast(run_id: str, event: dict) -> None:
    for q in _sse_queues.get(run_id, []):
        q.append(event)


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/start")
def start_run(req: RunRequest):
    run_id = uuid.uuid4().hex[:8]
    _runs[run_id] = {
        "status": "running",
        "progress": [],
        "outputs": {},
        "report_html": "",
        "error": None,
        "traceback": None,
        "started_at": time.time(),
    }
    _sse_queues[run_id] = []

    initial_state = {
        "pdf_path": req.pdf_path,
        "csv_path": req.csv_path,
        "scenario_request": req.scenario_request,
        "require_human_approval": req.require_human_approval,
        "human_review_threshold": req.human_review_threshold,
        "run_id": run_id,
    }

    thread = threading.Thread(
        target=_run_graph_task,
        args=(run_id, initial_state),
        daemon=True,
        name=f"graph-{run_id}",
    )
    thread.start()

    return {"run_id": run_id}


@app.get("/status/{run_id}")
def get_status(run_id: str):
    if run_id not in _runs:
        raise HTTPException(status_code=404, detail="Run not found")

    run = _runs[run_id]

    # Check if pipeline is currently blocked waiting for human approval
    pending_context = hitl_store.get_pending_context(run_id)
    awaiting_approval = pending_context is not None

    if awaiting_approval and run["status"] == "running":
        run["status"] = "awaiting_approval"

    return {
        "run_id": run_id,
        "status": run["status"],
        "progress": run["progress"],
        "awaiting_approval": awaiting_approval,
        "interrupt_context": pending_context,
        "outputs": {
            k: v for k, v in run["outputs"].items()
            if k not in ("dispatch_plan", "ops_insights")  # keep payload small
        },
        "has_report": bool(run["report_html"]),
        "error": run["error"],
    }


@app.get("/stream/{run_id}")
def stream_events(run_id: str):
    """Server-Sent Events endpoint for live pipeline progress."""
    if run_id not in _runs:
        raise HTTPException(status_code=404, detail="Run not found")

    queue: list = []
    _sse_queues[run_id].append(queue)

    def event_generator():
        try:
            # Send current state immediately on connect
            yield f"data: {json.dumps({'type': 'init', 'status': _runs[run_id]['status'], 'progress': _runs[run_id]['progress']})}\n\n"

            while True:
                if queue:
                    event = queue.pop(0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") in ("completed", "error"):
                        break
                # Check if run is done even if no events queued
                if _runs[run_id]["status"] in ("completed", "error") and not queue:
                    break
                time.sleep(0.3)
        finally:
            try:
                _sse_queues[run_id].remove(queue)
            except ValueError:
                pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/approve/{run_id}")
def approve_run(run_id: str, req: ApprovalRequest):
    if run_id not in _runs:
        raise HTTPException(status_code=404, detail="Run not found")

    submitted = hitl_store.submit_decision(run_id, req.approval, req.notes)
    if not submitted:
        raise HTTPException(
            status_code=400,
            detail="Run is not currently waiting for approval, or approval window has expired.",
        )

    # Update status so polling clients see it immediately
    _runs[run_id]["status"] = "running"
    _broadcast(run_id, {"type": "approved", "approval": req.approval})

    return {
        "status": "ok",
        "message": f"Decision '{req.approval}' submitted for run {run_id}.",
    }


@app.get("/report/{run_id}", response_class=HTMLResponse)
def get_report(run_id: str):
    if run_id not in _runs:
        raise HTTPException(status_code=404, detail="Run not found")
    html = _runs[run_id].get("report_html", "")
    if not html:
        raise HTTPException(status_code=404, detail="Report not yet generated.")
    return HTMLResponse(content=html)


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
