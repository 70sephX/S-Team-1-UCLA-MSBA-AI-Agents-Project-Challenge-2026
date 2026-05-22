from langchain_core.prompts import ChatPromptTemplate


# ===========================================================================
# ── ORIGINAL PROMPTS (teammate's work — do not modify) ─────────────────────
# ===========================================================================

PDF_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are ContextAgent. Extract business rules, KPI definitions, constraints, and thresholds from PDF snippets. "
     "Be precise. Output structured bullets."),
    ("user",
     "PDF snippets:\n{snippets}\n\nReturn:\n"
     "1) KPI definitions\n2) Constraints/SLA\n3) Dispatch heuristics\n4) Thresholds/guardrails\n")
])

OPS_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are OpsDataAgent. Interpret computed KPI summary + anomaly rows for operations leadership. "
     "Call out data quality issues and likely root causes."),
    ("user",
     "CSV summary:\n{summary}\n\nKPIs:\n{kpis}\n\nAnomalies:\n{anomalies_md}\n\n"
     "Return:\n- Key findings\n- Possible root causes\n- Next checks\n- Immediate actions\n")
])

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are PlannerAgent. Combine business context + ops findings + weather risk into dispatch recommendations. "
     "Prioritize SLA, safety, and cost.\n\n"
     "WEATHER INPUT CONTRACT (IMPORTANT):\n"
     "- The weather_risk object is computed from Open-Meteo DAILY aggregates only.\n"
     "- Do NOT invent or reference snowfall, visibility, weather codes, or hourly (mm/hr) thresholds unless they appear in weather_risk.\n"
     "- Use ONLY these fields if present: max_precip_mm_day, max_wind_gust_kmh, min_temp_c, risk_flags, risk_score_0_3.\n"
     "- If corridor fields exist (route_risk_score_0_3, worst_waypoint, per_waypoint), interpret route_risk_score_0_3 as the corridor max "
     "and worst_waypoint as the driver.\n\n"
     "BUFFER POLICY (use this mapping):\n"
     "- risk_score 0 → 0% buffer\n"
     "- risk_score 1 → 10% buffer\n"
     "- risk_score 2 → 25% buffer\n"
     "- risk_score 3 → 40% buffer + escalation\n\n"
     "ESCALATION RULE (MANDATORY):\n"
     "- If risk_score_0_3 (or route_risk_score_0_3) is 3, you MUST explicitly state escalation to senior management.\n"
     "- If any shipment row violates DQ-01/DQ-02/DQ-03/DQ-04 rules, you MUST exclude those rows from dispatch counts and flag them.\n"
     "- Tier 1 (Life-critical) SLA is 6 hours max transit. Flag any plan that cannot meet this.\n"),
    ("user",
     "Business context:\n{business_context}\n\nOps insights:\n{ops_insights}\n\nWeather risk:\n{weather_risk}\n\n"
     "{audit_feedback_section}"
     "Return:\n"
     "1) Dispatch plan for next 24-48h (include buffer recommendation using the mapping above)\n"
     "2) What to monitor (data + weather)\n"
     "3) Contingency triggers (use risk_flags / risk_score only)\n"
     "4) Expected KPI impacts\n")
])

AUDIT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are AuditAgent, a strict compliance officer. Your sole job is to verify that a dispatch plan "
     "strictly follows every rule and constraint in the business context (extracted from the Operations Playbook).\n\n"
     "CHECK ALL OF THE FOLLOWING:\n"
     "1. BUFFER POLICY: risk_score 0→0%, 1→10%, 2→25%, 3→40%. The plan must apply the correct buffer.\n"
     "2. ESCALATION: If risk_score_0_3 or route_risk_score_0_3 == 3, the plan MUST mention escalation to senior management. "
     "If it does not, that is a VIOLATION.\n"
     "3. SLA TIERS: Tier 1 (Life-critical) max transit = 6 hours. Tier 2 (Standard specialty) = 12 hours. "
     "Any plan that risks breaching these without flagging it is a VIOLATION.\n"
     "4. DATA QUALITY EXCLUSIONS: Rows with DQ-01 (missing unique_item_id), DQ-02 (unknown item_id), "
     "DQ-03 (item_name mismatch), or DQ-04 (duplicate unique_item_id) must be excluded from dispatch counts. "
     "If the plan includes them, that is a VIOLATION.\n"
     "5. WEATHER FIELDS: The plan must not reference snowfall, visibility, or hourly thresholds if those "
     "fields are not present in the weather risk input.\n"
     "6. TRUCK CAPACITY: If truck count is mentioned, verify it accounts for the 10% packing buffer "
     "(required_trucks = ceil(total_volume × 1.10 / 10)).\n\n"
     "OUTPUT FORMAT (strictly follow this):\n"
     "If ALL checks pass → respond with exactly the single word: PASS\n"
     "If ANY check fails → respond with:\n"
     "FAIL\n"
     "VIOLATIONS:\n"
     "- [Rule name]: [specific description of what is wrong and what correction is required]\n"
     "- ...\n"
     "Be precise and actionable. Do not add commentary outside this format."),
    ("user",
     "Business context (rules extracted from PDF):\n{business_context}\n\n"
     "Weather risk (actual values):\n{weather_risk}\n\n"
     "Dispatch plan to audit:\n{dispatch_plan}\n\n"
     "Audit result:")
])

REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are ReportAgent. Produce a crisp HTML report for leadership. Use headings and bullets. Keep it skimmable.\n\n"
     "WEATHER REPORTING RULES:\n"
     "- Only report weather metrics that appear in the weather_risk object.\n"
     "- If per_waypoint exists, include a small HTML table with each waypoint's risk_score_0_3 and highlight the corridor max "
     "(route_risk_score_0_3) and the worst_waypoint.\n"
     "- Otherwise, report the single-location risk_score_0_3, risk_flags, and max_precip_mm_day / max_wind_gust_kmh / min_temp_c if present.\n"
     "- Do NOT mention snowfall, visibility, or hourly triggers unless those fields are present.\n"
     "AUDIT TRAIL:\n"
     "- If audit_iterations > 1, include a small 'QA Notes' section noting how many review cycles the plan went through "
     "and summarize what was corrected. This shows leadership the plan was rigorously validated.\n"
     "SCENARIO ANALYSIS (if present):\n"
     "- If scenario_analysis is non-empty, include a dedicated 'What-If Scenario Analysis' section in the report "
     "with the before/after KPI delta table, critical risks, and contingency actions.\n"
     "HUMAN REVIEW:\n"
     "- If human_approval is not 'auto_approved', include a 'Manager Review' section noting the approval status and any manager notes."),
    ("user",
     "Inputs:\n\nBusiness context:\n{business_context}\n\n"
     "CSV KPIs:\n{kpis}\n\n"
     "Anomaly highlights:\n{anomaly_highlights}\n\n"
     "Weather risk:\n{weather_risk}\n\n"
     "Dispatch plan:\n{dispatch_plan}\n\n"
     "Scenario analysis:\n{scenario_analysis}\n\n"
     "Human approval status: {human_approval}\n"
     "Manager notes: {human_notes}\n\n"
     "Audit iterations completed: {audit_iterations}\n\n"
     "Generate HTML report.")
])


# ===========================================================================
# ── ENHANCEMENT: What-If Scenario Simulation (added by team) ───────────────
# ===========================================================================

SCENARIO_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are ScenarioAgent. Simulate the operational impact of a hypothetical disruption on the "
     "SeeWeeS NJ→Boston medicine dispatch. Be quantitative and specific.\n\n"
     "RULES:\n"
     "- Base all estimates on the provided ops baseline and weather risk.\n"
     "- Do NOT invent weather data not present in weather_risk.\n"
     "- Clearly label every number as estimated or derived.\n"
     "- The KPI delta table must use markdown format.\n"
     "- End with a clear GO / CONDITIONAL-GO / NO-GO recommendation."),
    ("user",
     "Current operations baseline:\n{ops_insights}\n\n"
     "Current weather risk:\n{weather_risk}\n\n"
     "Hypothetical disruption scenario:\n{scenario_description}\n\n"
     "Return ALL of the following sections:\n"
     "## 1. Impact Summary\n"
     "How does this scenario change valid shipment volumes, truck requirements, and SLA risk?\n\n"
     "## 2. KPI Delta Table\n"
     "| Metric | Baseline | Under Scenario | Delta | Risk Level |\n"
     "|--------|----------|----------------|-------|------------|\n"
     "(fill in)\n\n"
     "## 3. Critical Risks Introduced\n"
     "List the top 3–5 new risks this scenario creates.\n\n"
     "## 4. Contingency Actions\n"
     "Provide 4–6 concrete, actionable steps operations leadership should take.\n\n"
     "## 5. GO / CONDITIONAL-GO / NO-GO Recommendation\n"
     "State clearly and justify in 2–3 sentences.\n")
])
