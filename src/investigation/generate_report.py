from pathlib import Path
import argparse
import json
import urllib.request
import time

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/investigations"

parser = argparse.ArgumentParser()
parser.add_argument("--id", type=int, required=True)
args = parser.parse_args()

source = REPORTS / f"{args.id}_evidence.json"

if not source.exists():
    raise SystemExit("Run investigate.py first.")

evidence = json.loads(source.read_text())

prompt = """
You are ORES Sentinel, a financial fraud
investigation assistant supporting a human analyst.

Use only the supplied structured evidence.

Rules:
- Never invent facts or customer identities.
- Do not interpret risk scores as fraud probabilities.
- Do not invent meanings for anonymised features.
- Explain SHAP contributions as model behaviour,
  not evidence of causation.
- Matching card attributes do not prove that
  transactions belong to the same customer.
- Never override the deterministic decision.
- Never declare fraud confirmed.
- Distinguish facts from hypotheses.
- Recommend practical verification steps.
- Write concise, professional, plain English.

Produce these sections:

1. Executive assessment
2. Transaction details
3. Reasons for the model's risk score
4. Historical evidence
5. Recommended analyst actions
6. Limitations and final review status

EVIDENCE:
""" + json.dumps(evidence, indent=2)

payload = {
    "model": "qwen3.5:4b",
    "prompt": prompt,
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 700
    }
}

request = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

print("Generating local AI investigation report...",
      flush=True)

start = time.perf_counter()

with urllib.request.urlopen(
    request, timeout=180
) as response:
    result = json.loads(response.read())

report = result["response"]
elapsed = time.perf_counter() - start

output = REPORTS / f"{args.id}_report.md"

header = (
    "# ORES Sentinel - Fraud Investigation\n\n"
    f"Transaction: {args.id}\n\n"
    f"System decision: {evidence['decision']}\n\n"
    "AI-generated analysis - human verification required.\n\n"
)

output.write_text(
    header + report,
    encoding="utf-8"
)

print("\n" + header + report)
print(f"\nGeneration time: {elapsed:.2f} seconds")
print(f"Report saved to: {output}")
