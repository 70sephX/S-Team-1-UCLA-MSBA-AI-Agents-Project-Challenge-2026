from __future__ import annotations
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from prompts import (
    PDF_CONTEXT_PROMPT,
    OPS_ANALYSIS_PROMPT,
    PLANNER_PROMPT,
    AUDIT_PROMPT,
    REPORT_PROMPT,
    # Enhancement: What-If Scenario
    SCENARIO_PROMPT,
)

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    tags=["msba-demo", "multi-agent"],
    metadata={"repo": "MSBA_AI_Agents_Demo"},
)


# ===========================================================================
# ── ORIGINAL AGENTS (teammate's work — do not modify) ──────────────────────
# ===========================================================================

def run_context_agent(snippets: str) -> str:
    return llm.invoke(PDF_CONTEXT_PROMPT.format_messages(snippets=snippets)).content


def run_ops_agent(summary: Dict[str, Any], kpis: Dict[str, Any], anomalies_md: str) -> str:
    return llm.invoke(OPS_ANALYSIS_PROMPT.format_messages(
        summary=summary, kpis=kpis, anomalies_md=anomalies_md
    )).content


def run_planner_agent(
    business_context: str,
    ops_insights: str,
    weather_risk: Dict[str, Any],
    audit_feedback: str = "",
) -> str:
    # If the AuditAgent returned violations, inject them as a correction prompt
    if audit_feedback:
        audit_feedback_section = (
            "AUDIT VIOLATIONS FROM PREVIOUS ATTEMPT — YOU MUST FIX ALL OF THESE:\n"
            f"{audit_feedback}\n\n"
        )
    else:
        audit_feedback_section = ""

    return llm.invoke(PLANNER_PROMPT.format_messages(
        business_context=business_context,
        ops_insights=ops_insights,
        weather_risk=weather_risk,
        audit_feedback_section=audit_feedback_section,
    )).content


def run_audit_agent(
    business_context: str,
    weather_risk: Dict[str, Any],
    dispatch_plan: str,
) -> str:
    return llm.invoke(AUDIT_PROMPT.format_messages(
        business_context=business_context,
        weather_risk=weather_risk,
        dispatch_plan=dispatch_plan,
    )).content


def run_report_agent(
    business_context: str,
    kpis: Dict[str, Any],
    anomaly_highlights: str,
    weather_risk: Dict[str, Any],
    dispatch_plan: str,
    audit_iterations: int = 1,
    # Enhancement parameters (default to empty so original callers still work)
    scenario_analysis: str = "",
    human_approval: str = "auto_approved",
    human_notes: str = "",
) -> str:
    return llm.invoke(REPORT_PROMPT.format_messages(
        business_context=business_context,
        kpis=kpis,
        anomaly_highlights=anomaly_highlights,
        weather_risk=weather_risk,
        dispatch_plan=dispatch_plan,
        audit_iterations=audit_iterations,
        scenario_analysis=scenario_analysis,
        human_approval=human_approval,
        human_notes=human_notes,
    )).content


# ===========================================================================
# ── ENHANCEMENT: What-If Scenario Simulation (added by team) ───────────────
# ===========================================================================

def run_scenario_agent(
    ops_insights: str,
    weather_risk: Dict[str, Any],
    scenario_description: str,
) -> str:
    """
    ScenarioAgent: simulates the operational impact of a user-supplied
    hypothetical disruption (e.g. '20% demand spike', 'one truck unavailable').
    Returns a structured markdown analysis with KPI delta table and GO/NO-GO.
    """
    return llm.invoke(SCENARIO_PROMPT.format_messages(
        ops_insights=ops_insights,
        weather_risk=weather_risk,
        scenario_description=scenario_description,
    )).content
