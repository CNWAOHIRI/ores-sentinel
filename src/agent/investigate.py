from pathlib import Path
from typing import TypedDict
import argparse
import json
import subprocess
import sys
import time
import urllib.request

import duckdb

from langgraph.graph import StateGraph, START, END

ROOT = Path(__file__).resolve().parents[2]

DATA = str(
    ROOT / "data/features/advanced_features.parquet"
)

MODEL = "qwen3.5:4b"
MAX_TOOL_CALLS = 3

parser = argparse.ArgumentParser()
parser.add_argument("--id", type=int, required=True)
args = parser.parse_args()

TX_ID = args.id

start = time.perf_counter()

con = duckdb.connect()
con.execute("SET memory_limit = '2GB'")

transaction = con.execute("""
    SELECT transaction_id, transaction_time,
           amount, card1, card2
    FROM read_parquet(?)
    WHERE transaction_id = ?
""", [DATA, TX_ID]).fetchone()

if transaction is None:
    raise SystemExit("Transaction not found.")

_, tx_time, amount, card1, card2 = transaction

def ask_model(prompt):

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 8192,
            "num_predict": 500
        }
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(
        request, timeout=180
    ) as response:

        result = json.loads(response.read())

    return json.loads(result["response"])


def get_model_evidence():

    subprocess.run([
        sys.executable,
        str(ROOT / "src/investigation/investigate.py"),
        "--id",
        str(TX_ID)
    ], check=True, capture_output=True, text=True)

    path = (
        ROOT / "reports/investigations"
        / f"{TX_ID}_evidence.json"
    )

    evidence = json.loads(path.read_text())

    # Only explicitly approved evidence fields.
    allowed = [
        "transaction_id",
        "amount",
        "product",
        "card_type",
        "card_network",
        "identity_available",
        "risk_score",
        "review_threshold",
        "decision",
        "model_explanations",
        "limitations"
    ]

    return {
        key: evidence[key]
        for key in allowed
        if key in evidence
    }


def get_card_history():

    if card1 is None or card2 is None:
        return {"status": "INSUFFICIENT_CARD_ATTRIBUTES"}

    result = con.execute("""
        SELECT
            COUNT(*) AS prior_transactions,
            COUNT(*) FILTER (
                WHERE transaction_time >= ? - 3600
            ) AS prior_hour,
            COUNT(*) FILTER (
                WHERE transaction_time >= ? - 86400
            ) AS prior_day,
            COUNT(*) FILTER (
                WHERE transaction_time >= ? - 604800
            ) AS prior_week
        FROM read_parquet(?)
        WHERE card1 = ?
          AND card2 = ?
          AND transaction_time < ?
    """, [
        tx_time, tx_time, tx_time,
        DATA, card1, card2, tx_time
    ]).fetchone()

    return {
        "prior_transactions": result[0],
        "prior_hour": result[1],
        "prior_day": result[2],
        "prior_week": result[3],
        "limitation": (
            "Matching card attributes do not "
            "establish a unique customer identity."
        )
    }


def get_amount_context():

    if card1 is None or card2 is None:
        return {"status": "INSUFFICIENT_CARD_ATTRIBUTES"}

    result = con.execute("""
        SELECT
            COUNT(*),
            AVG(amount),
            MEDIAN(amount),
            MAX(amount)
        FROM read_parquet(?)
        WHERE card1 = ?
          AND card2 = ?
          AND transaction_time < ?
    """, [
        DATA, card1, card2, tx_time
    ]).fetchone()

    count, average, median, maximum = result

    return {
        "current_amount": float(amount),
        "historical_count": count,
        "historical_average": (
            float(average) if average is not None else None
        ),
        "historical_median": (
            float(median) if median is not None else None
        ),
        "historical_maximum": (
            float(maximum) if maximum is not None else None
        ),
        "amount_to_average_ratio": (
            float(amount / average)
            if average and average > 0 else None
        ),
        "limitation": (
            "Historical comparisons use matching "
            "card attributes, not verified identity."
        )
    }


TOOLS = {
    "get_model_evidence": get_model_evidence,
    "get_card_history": get_card_history,
    "get_amount_context": get_amount_context
}


class InvestigationState(TypedDict):
    evidence: dict
    trace: list
    selected_tool: str
    assessment: dict
    final_decision: str
    verification: dict


def initialise(state):

    print("Retrieving primary model evidence...", flush=True)

    return {
        "evidence": {
            "get_model_evidence": get_model_evidence()
        },
        "trace": ["get_model_evidence"]
    }


def plan(state):

    available = [
        name for name in TOOLS
        if name not in state["trace"]
    ]

    if not available or len(state["trace"]) >= MAX_TOOL_CALLS:
        return {"selected_tool": "FINISH"}

    prompt = f"""
You are a fraud investigation assistant.

Transaction: {TX_ID}

Current evidence:
{json.dumps(state["evidence"], default=str)}

Available tools:
{json.dumps(available)}

Choose the next tool that would provide useful
additional evidence, or FINISH if sufficient.

Never assume that a high model score proves fraud.
Never invent customer identities or feature meanings.

Return JSON only:
{{"tool": "tool_name_or_FINISH"}}
"""

    try:
        response = ask_model(prompt)
        selected = response.get("tool", "FINISH")
    except Exception:
        selected = "INVALID"

    if selected not in available and selected != "FINISH":
        selected = "INVALID"

    print(f"Agent selected: {selected}", flush=True)

    return {"selected_tool": selected}


def execute_tool(state):

    name = state["selected_tool"]

    evidence = dict(state["evidence"])
    trace = list(state["trace"])

    try:
        evidence[name] = TOOLS[name]()
    except Exception:
        evidence[name] = {"status": "TOOL_ERROR"}

    trace.append(name)

    print(
        json.dumps(evidence[name], indent=2, default=str),
        flush=True
    )

    return {
        "evidence": evidence,
        "trace": trace
    }


def assess(state):

    prompt = f"""
You are a fraud investigation assistant reviewing
an alert from a machine learning system.

Evidence:
{json.dumps(state["evidence"], default=str)}

Recommend one decision:
ESCALATE
MONITOR
INSUFFICIENT_EVIDENCE

MONITOR is a simulated recommendation, not approval
of a payment or confirmation of legitimate activity.

Use only retrieved evidence.
Do not treat anonymised feature names as known
business concepts.
Do not treat model scores as calibrated probabilities.
Unusual activity alone does not prove fraud.
Missing evidence is not evidence of legitimacy.

Return JSON only in this structure:

{{
  "decision": "ESCALATE",
  "findings": [
    {{
      "claim": "short factual finding",
      "source": "exact tool name"
    }}
  ],
  "reason": "short explanation",
  "limitations": ["limitation"]
}}
"""

    print("Agent assessing evidence...", flush=True)

    try:
        assessment = ask_model(prompt)
    except Exception:
        assessment = {
            "decision": "INSUFFICIENT_EVIDENCE",
            "findings": [],
            "reason": "Model response failed validation."
        }

    return {"assessment": assessment}


def verify(state):

    assessment = state["assessment"]

    if not isinstance(assessment, dict):
        assessment = {}

    decision = assessment.get(
        "decision", "INSUFFICIENT_EVIDENCE"
    )

    findings = assessment.get("findings", [])

    valid_decisions = {
        "ESCALATE",
        "MONITOR",
        "INSUFFICIENT_EVIDENCE"
    }

    valid_references = (
        isinstance(findings, list)
        and len(findings) > 0
        and all(
            isinstance(f, dict)
            and f.get("source") in state["evidence"]
            and isinstance(f.get("claim"), str)
            for f in findings
        )
    )

    errors = []

    if decision not in valid_decisions:
        errors.append("Invalid decision")

    if not valid_references:
        errors.append("Missing or invalid evidence references")

    if state["selected_tool"] == "INVALID":
        errors.append("Invalid tool selection")

    if any(
        isinstance(value, dict)
        and value.get("status") == "TOOL_ERROR"
        for value in state["evidence"].values()
    ):
        errors.append("Evidence retrieval failure")

    if decision == "MONITOR":
        if len(state["trace"]) < 2:
            errors.append("No additional investigation")

    final = (
        "ESCALATE"
        if errors or decision == "INSUFFICIENT_EVIDENCE"
        else decision
    )

    return {
        "final_decision": final,
        "verification": {
            "structural_checks_passed": not errors,
            "errors": errors,
            "claim_level_verification": "NOT_IMPLEMENTED",
            "status": "SIMULATION_ONLY"
        }
    }


def route(state):

    if state["selected_tool"] in {"FINISH", "INVALID"}:
        return "assess"

    return "execute"


graph = StateGraph(InvestigationState)

graph.add_node("initialise", initialise)
graph.add_node("plan", plan)
graph.add_node("execute", execute_tool)
graph.add_node("assess", assess)
graph.add_node("verify", verify)

graph.add_edge(START, "initialise")
graph.add_edge("initialise", "plan")

graph.add_conditional_edges(
    "plan",
    route,
    {
        "execute": "execute",
        "assess": "assess"
    }
)

graph.add_edge("execute", "plan")
graph.add_edge("assess", "verify")
graph.add_edge("verify", END)

agent = graph.compile()

result = agent.invoke({
    "evidence": {},
    "trace": [],
    "selected_tool": "",
    "assessment": {},
    "final_decision": "",
    "verification": {}
})

report = {
    "transaction_id": TX_ID,
    "architecture": "AGENTIC_REVIEW",
    "model": MODEL,
    "status": "SIMULATION_ONLY",
    **result,
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    )
}

path = (
    ROOT / "reports/agent"
    / f"{TX_ID}_investigation.json"
)

path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(
    json.dumps(report, indent=2, default=str)
)

print("\nORES SENTINEL - AGENT INVESTIGATION")
print("=" * 60)
print(json.dumps(report, indent=2, default=str))
print(f"\nReport saved: {path}")

con.close()
