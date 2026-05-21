"""Console test for baseline (single-agent) and crew (multi-agent) modes."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from dotenv import load_dotenv
load_dotenv()

from src.agents.baseline import run_baseline
from src.agents.crew.crew import run_crew

print("Finance Assistant")
print("Select mode: 1 - baseline, 2 - crew")
mode = input("> ").strip()
while mode not in ("1", "2"):
    mode = input("Enter 1 or 2: ").strip()

if mode == "1":
    runner, label = run_baseline, "baseline"
else:
    runner, label = run_crew, "crew"

print(f"\nRunning in {label} mode. Type 'exit' to quit.\n")

history: list[dict] = []

while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in ["exit", "quit"]:
        print("Bye!")
        break

    result = runner(user_input, history)

    print(f"\nAssistant: {result['answer']}")

    tools = [c["tool"] for c in result["tool_calls"]]
    usage = result["usage"]
    meta = f"[tools: {tools} | tokens: {usage.input_tokens}→{usage.output_tokens} | ${usage.cost_usd:.5f}]"
    if label == "crew":
        meta += f" [route: {result.get('route_decision', '?')}]"
    print(meta + "\n")
