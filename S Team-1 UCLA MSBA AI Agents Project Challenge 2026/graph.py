from __future__ import annotations

import os
import re
from typing import TypedDict, Dict, Any, List

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from tools.pdf_tools import PdfRag
from tools.csv_tools import analyze_csv
from tools.weather_tools import get_weather_forecast, derive_dispatch_weather_risk
from tools.email_tools import send_email_smtp
from agents import (
    run_context_agent,
    run_ops_agent,
    run_planner_agent,
    run_audit_agent,
    run_report_agent,
    # Enhancement: What-If Scenario
    run_scenario_agent,
)

load_dotenv()

# Maximum number of planner→audit cycles before we accept the plan as-is.
# This prevents an infinite loop if the LLM keeps disagreeing with itself.
MAX_AUDIT_ITERATIONS = 3


class AppState(TypedDict, total=False):
    pdf_path: str
    csv_path: str

    business_context: str

    csv_summary: Dict[str, Any]
    csv_kpis: Dict[str, Any]
    anomalies_md: str
    ops_insights: str

    # In corridor mode we store a route-level dict in weather_risk;
    # in fallback mode it's single-location risk dict.
    weather_risk: Dict[str, Any]

    dispatch_plan: str

    # --- Audit loop fields (teammate's work) ---
    audit_feedback: str   # Violations text from AuditAgent (empty string = passed)
    audit_passed: bool    # True when AuditAgent returns PASS
    audit_iterations: int # Number of planner→audit cycles completed

    report_html: str

    # -----------------------------------------------------------------------
    # Enhancement: What-If Scenario Simulation
    # -----------------------------------------------------------------------
    scenario_request: str   # User-supplied disruption description (empty = skip)
    scenario_analysis: str  # ScenarioAgent output

    # -----------------------------------------------------------------------
    # Enhancement: Human-in-the-Loop
    # -----------------------------------------------------------------------
    run_id: str               # Unique run identifier (used by HITL store)
    require_human_approval: bool  # Enable/disable the checkpoint (default False)
    human_review_threshold: int   # Min risk_score to trigger approval (default 2)
    human_review_required: bool   # Whether approval was actually requested this run
    human_approval: str           # "approved" | "rejected" | "auto_approved" | "auto_approved_timeout"
    human_notes: str              # Manager's free-text notes


# ---------------------------------------------------------------------------
# Node: PDF context  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_pdf_context(state: AppState) -> AppState:
    rag = PdfRag(persist_dir="chroma_db")
    vectordb = rag.build(state["pdf_path"])
    retriever = rag.retriever(vectordb, k=6)

    query = "Extract KPI definitions, thresholds, SLAs, constraints, dispatch rules, exceptions."
    docs = retriever.invoke(query)
    snippets = "\n\n---\n\n".join(d.page_content for d in docs)

    business_context = run_context_agent(snippets)
    return {"business_context": business_context}


# ---------------------------------------------------------------------------
# Node: CSV analysis  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_csv_analysis(state: AppState) -> AppState:
    res = analyze_csv(state["csv_path"])

    anomalies_md = "(none detected or insufficient numeric data)"
    if not res.anomalies.empty:
        anomalies_md = res.anomalies.head(12).to_markdown(index=False)

    ops_insights = run_ops_agent(summary=res.summary, kpis=res.kpis, anomalies_md=anomalies_md)

    return {
        "csv_summary": res.summary,
        "csv_kpis": res.kpis,
        "anomalies_md": anomalies_md,
        "ops_insights": ops_insights,
    }


# ---------------------------------------------------------------------------
# Waypoint parsing helpers  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------
WAYPOINT_RE = re.compile(
    r"(W[1-9]\d*)\s+([A-Za-z][A-Za-z\s\-\.,]*)\s+([A-Z]{2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
    re.MULTILINE
)


def _parse_waypoints_from_text(text: str) -> List[Dict[str, Any]]:
    wps: List[Dict[str, Any]] = []
    for m in WAYPOINT_RE.finditer(text):
        wid, city, state, lat, lon = m.groups()
        wps.append(
            {
                "id": wid.strip(),
                "city": city.strip(),
                "state": state.strip(),
                "lat": float(lat),
                "lon": float(lon),
            }
        )

    def wp_key(w: Dict[str, Any]) -> int:
        n = re.sub(r"\D", "", w["id"])
        return int(n) if n else 0

    wps.sort(key=wp_key)
    return wps


# ---------------------------------------------------------------------------
# Node: Weather  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_weather(state: AppState) -> AppState:
    tz = os.getenv("WEATHER_TZ", "America/New_York")

    rag = PdfRag(persist_dir="chroma_db")
    vectordb = rag.build(state["pdf_path"])
    retriever = rag.retriever(vectordb, k=20)

    wp_query = (
        "Find the section titled 'Route Definition' or 'Waypoints' or 'I-95 Corridor Waypoints'. "
        "Return the waypoint list including W1, W2, W3, W4, W5 and their latitude and longitude."
    )
    docs = retriever.invoke(wp_query)
    wp_text = "\n".join(d.page_content for d in docs)
    print("\n===== WAYPOINT RETRIEVAL (RAW) =====")
    print(wp_text[:1200])
    print("===================================\n")
    waypoints = _parse_waypoints_from_text(wp_text)

    if len(waypoints) < 5:
        print(f"Waypoint extraction failed (found {len(waypoints)}). Falling back to WEATHER_LAT/LON.")
        lat = os.getenv("WEATHER_LAT", "40.7282")
        lon = os.getenv("WEATHER_LON", "-74.0776")
        forecast = get_weather_forecast(lat, lon, tz)
        risk = derive_dispatch_weather_risk(forecast)
        print("\n===== WEATHER_RISK DEBUG (FALLBACK) =====")
        print(forecast)
        print(risk)
        print("==========================================\n")
        return {"weather_risk": risk}

    per_waypoint: List[Dict[str, Any]] = []
    worst: Dict[str, Any] | None = None
    max_score = -1

    for wp in waypoints:
        forecast = get_weather_forecast(str(wp["lat"]), str(wp["lon"]), tz)
        risk = derive_dispatch_weather_risk(forecast)
        enriched = {"waypoint": wp["id"], "city": wp["city"], "state": wp["state"], **risk}
        per_waypoint.append(enriched)

        if enriched.get("risk_score_0_3", -1) > max_score:
            max_score = enriched["risk_score_0_3"]
            worst = enriched

    route_risk: Dict[str, Any] = {
        "route_risk_score_0_3": max_score,
        "worst_waypoint": worst,
        "per_waypoint": per_waypoint,
    }

    if worst:
        route_risk.update(
            {
                "max_precip_mm_day": worst.get("max_precip_mm_day"),
                "max_wind_gust_kmh": worst.get("max_wind_gust_kmh"),
                "min_temp_c": worst.get("min_temp_c"),
                "risk_flags": worst.get("risk_flags"),
                "risk_score_0_3": worst.get("risk_score_0_3"),
            }
        )
    print("\n===== WEATHER_RISK DEBUG =====")
    print(route_risk)
    print("==============================\n")
    return {"weather_risk": route_risk}


# ---------------------------------------------------------------------------
# Node: Planner  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_planner(state: AppState) -> AppState:
    audit_feedback = state.get("audit_feedback", "")
    current_iterations = state.get("audit_iterations", 0)

    if audit_feedback:
        print(f"\n===== PLANNER RETRY (iteration {current_iterations + 1}) =====")
        print("Audit violations to fix:\n", audit_feedback)
        print("=============================================\n")

    plan = run_planner_agent(
        business_context=state.get("business_context", ""),
        ops_insights=state.get("ops_insights", ""),
        weather_risk=state.get("weather_risk", {}),
        audit_feedback=audit_feedback,
    )
    return {
        "dispatch_plan": plan,
        "audit_iterations": current_iterations + 1,
    }


# ---------------------------------------------------------------------------
# Node: Audit  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_audit(state: AppState) -> AppState:
    """
    AuditAgent reviews the dispatch plan against the business rules in the PDF.
    Returns PASS (audit_passed=True) or FAIL with violation details.
    """
    result = run_audit_agent(
        business_context=state.get("business_context", ""),
        weather_risk=state.get("weather_risk", {}),
        dispatch_plan=state.get("dispatch_plan", ""),
    )

    passed = result.strip().upper().startswith("PASS")

    print("\n===== AUDIT RESULT =====")
    print(f"Iteration {state.get('audit_iterations', 1)} → {'PASS ✓' if passed else 'FAIL ✗'}")
    if not passed:
        print(result)
    print("========================\n")

    return {
        "audit_feedback": "" if passed else result,
        "audit_passed": passed,
    }


# ---------------------------------------------------------------------------
# Conditional edge: route after audit  ── TEAMMATE'S LOGIC (one-line change:
#   "report" → "human_checkpoint" so HITL sits between audit pass and report)
# ---------------------------------------------------------------------------

def route_after_audit(state: AppState) -> str:
    """
    If audit passed  → proceed to human_checkpoint (then report).
    If max iterations → same.
    Otherwise        → loop back to planner with violation feedback.
    """
    if state.get("audit_passed", False):
        print("Audit PASSED — proceeding to human checkpoint.")
        return "human_checkpoint"          # ← was "report" before HITL was added

    iterations = state.get("audit_iterations", 0)
    if iterations >= MAX_AUDIT_ITERATIONS:
        print(
            f"Max audit iterations ({MAX_AUDIT_ITERATIONS}) reached. "
            "Proceeding with best available plan."
        )
        return "human_checkpoint"          # ← was "report"

    print(f"Audit FAILED (iteration {iterations}) — looping back to planner.")
    return "planner"


# ---------------------------------------------------------------------------
# Node: Report  ── extended to pass scenario + HITL fields
# ---------------------------------------------------------------------------

def node_report(state: AppState) -> AppState:
    html = run_report_agent(
        business_context=state.get("business_context", ""),
        kpis=state.get("csv_kpis", {}),
        anomaly_highlights=state.get("anomalies_md", "(none)"),
        weather_risk=state.get("weather_risk", {}),
        dispatch_plan=state.get("dispatch_plan", ""),
        audit_iterations=state.get("audit_iterations", 1),
        # Enhancement fields (empty strings when not used)
        scenario_analysis=state.get("scenario_analysis", ""),
        human_approval=state.get("human_approval", "auto_approved"),
        human_notes=state.get("human_notes", ""),
    )
    return {"report_html": html}


# ---------------------------------------------------------------------------
# Node: Email  ── TEAMMATE'S CODE (unchanged)
# ---------------------------------------------------------------------------

def node_email(state: AppState) -> AppState:
    to_email = os.getenv("REPORT_EMAIL_TO", "").strip()
    if not to_email:
        print("REPORT_EMAIL_TO not set -> skipping email send.")
        return {}

    subject = "MSBA Ops Multi-Agent Dispatch Report"
    send_email_smtp(subject=subject, html_body=state["report_html"], to_email=to_email)
    return {}


# ===========================================================================
# ── ENHANCEMENT: What-If Scenario Simulation node ──────────────────────────
# ===========================================================================

def node_scenario(state: AppState) -> AppState:
    """
    ScenarioAgent: runs only when scenario_request is non-empty.
    Produces a structured what-if analysis that flows into the report.
    Skipped entirely in the standard (non-what-if) run path.
    """
    scenario_request = state.get("scenario_request", "").strip()
    if not scenario_request:
        print("No scenario request — skipping ScenarioAgent.")
        return {"scenario_analysis": ""}

    print(f"\n===== SCENARIO SIMULATION =====\nScenario: {scenario_request[:120]}...\n")
    analysis = run_scenario_agent(
        ops_insights=state.get("ops_insights", ""),
        weather_risk=state.get("weather_risk", {}),
        scenario_description=scenario_request,
    )
    print("ScenarioAgent complete.\n==============================\n")
    return {"scenario_analysis": analysis}


# ===========================================================================
# ── ENHANCEMENT: Human-in-the-Loop checkpoint node ─────────────────────────
# ===========================================================================

def node_human_checkpoint(state: AppState) -> AppState:
    """
    Pauses the pipeline and waits for manager approval when ALL of these are true:
      1. require_human_approval is True  (opt-in via API / main.py)
      2. The corridor risk score meets or exceeds human_review_threshold (default 2)

    Uses hitl_store.request_approval() which blocks the background thread via
    threading.Event — the API's POST /approve/{run_id} unblocks it.

    When running via main.py without require_human_approval=True, this node
    is a transparent pass-through and adds zero latency.
    """
    require = state.get("require_human_approval", False)
    threshold = state.get("human_review_threshold", 2)
    risk = state.get("weather_risk", {})
    risk_score = max(
        risk.get("route_risk_score_0_3", 0),
        risk.get("risk_score_0_3", 0),
    )
    run_id = state.get("run_id", "")

    if not require or risk_score < threshold or not run_id:
        # Auto-pass: HITL disabled, risk below threshold, or no run_id
        reason = (
            "HITL disabled" if not require
            else f"risk_score {risk_score} < threshold {threshold}" if risk_score < threshold
            else "no run_id (main.py run)"
        )
        print(f"\n===== HUMAN CHECKPOINT: auto-pass ({reason}) =====\n")
        return {
            "human_review_required": False,
            "human_approval": "auto_approved",
            "human_notes": "",
        }

    # ── Approval required ──────────────────────────────────────────────────
    from hitl_store import request_approval  # local import avoids circular at module load

    context = {
        "risk_score": risk_score,
        "threshold": threshold,
        "dispatch_plan": state.get("dispatch_plan", "")[:2000],  # truncate for UI
        "weather_risk": risk,
        "scenario_analysis": state.get("scenario_analysis", ""),
        "audit_iterations": state.get("audit_iterations", 1),
    }

    print(
        f"\n===== HUMAN CHECKPOINT: WAITING FOR APPROVAL =====\n"
        f"run_id={run_id}  risk_score={risk_score}  threshold={threshold}\n"
        "Pipeline is paused. Submit decision via POST /approve/{run_id}\n"
        "===================================================\n"
    )

    decision = request_approval(run_id, context, timeout_seconds=600)

    print(
        f"\n===== HUMAN CHECKPOINT: DECISION RECEIVED =====\n"
        f"approval={decision.get('approval')}  notes={decision.get('notes', '')[:80]}\n"
        "================================================\n"
    )

    return {
        "human_review_required": True,
        "human_approval": decision.get("approval", "approved"),
        "human_notes": decision.get("notes", ""),
    }


# ===========================================================================
# ── Graph assembly ──────────────────────────────────────────────────────────
# ===========================================================================

def build_graph():
    """
    Pipeline flow:
        pdf_context → csv_analysis → weather
        → scenario          [NEW — skips if no scenario_request]
        → planner → audit   [TEAMMATE — audit loop unchanged]
        → human_checkpoint  [NEW — blocks for approval when risk is high]
        → report → email → END
    """
    g = StateGraph(AppState)

    # ── Teammate's nodes (registered exactly as before) ───────────────────
    g.add_node("pdf_context",  node_pdf_context)
    g.add_node("csv_analysis", node_csv_analysis)
    g.add_node("weather",      node_weather)
    g.add_node("planner",      node_planner)
    g.add_node("audit",        node_audit)
    g.add_node("report",       node_report)
    g.add_node("email",        node_email)

    # ── Enhancement nodes ─────────────────────────────────────────────────
    g.add_node("scenario",          node_scenario)
    g.add_node("human_checkpoint",  node_human_checkpoint)

    # ── Edges ─────────────────────────────────────────────────────────────
    g.set_entry_point("pdf_context")
    g.add_edge("pdf_context",  "csv_analysis")
    g.add_edge("csv_analysis", "weather")
    g.add_edge("weather",      "scenario")          # NEW: weather → scenario → planner
    g.add_edge("scenario",     "planner")            # (was weather → planner)
    g.add_edge("planner",      "audit")

    # Teammate's conditional edge — audit loop (route_after_audit now returns
    # "human_checkpoint" instead of "report" for the pass/max-iter cases)
    g.add_conditional_edges(
        "audit",
        route_after_audit,
        {
            "planner":          "planner",
            "human_checkpoint": "human_checkpoint",
        },
    )

    g.add_edge("human_checkpoint", "report")
    g.add_edge("report", "email")
    g.add_edge("email",  END)

    return g.compile()
