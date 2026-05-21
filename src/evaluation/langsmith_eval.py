"""LangSmith dataset upload and evaluation runner."""
from __future__ import annotations

import json
import os
from pathlib import Path

from langsmith import Client
from langsmith import evaluate as ls_evaluate
from openai import OpenAI

from src.evaluation.run_evaluation import check_facts

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.json"
DATASET_NAME = "finance-golden-set"

_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini")

_JUDGE_PROMPT = """\
You are evaluating a personal finance chatbot answer.

Query: {query}
Reference answer: {reference}
Model answer: {answer}

Score the model answer 0.0–1.0:
  1.0 — all key facts and numbers correct, nothing hallucinated
  0.7 — mostly correct, minor omissions or slight rounding
  0.4 — partially correct, missing key numbers or unnecessary hedging
  0.1 — wrong figures or hallucinated data
  0.0 — completely wrong, refused to answer, or pure filler

Return ONLY valid JSON, no extra text:
{{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}"""


# ── Evaluators ────────────────────────────────────────────────────────────────

def _fact_score(outputs: dict, reference_outputs: dict) -> dict:
    answer = outputs.get("answer", "")
    facts = reference_outputs.get("expected_facts", [])
    if not facts:
        return {"key": "fact_score", "score": 1.0}
    found = check_facts(answer, facts)
    return {"key": "fact_score", "score": round(sum(found) / len(facts), 3)}


def _route_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    expected = reference_outputs.get("route")
    actual = outputs.get("route_decision")
    if expected is None or actual is None:
        return {"key": "route_accuracy", "score": None}
    return {"key": "route_accuracy", "score": 1 if actual == expected else 0}


def _llm_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    reference = reference_outputs.get("reference_answer", "")
    if not reference:
        return {"key": "llm_judge", "score": None, "comment": "no reference_answer in dataset — re-upload dataset"}

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        return {"key": "llm_judge", "score": None, "comment": "OPENROUTER_API_KEY not set"}

    try:
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        prompt = _JUDGE_PROMPT.format(
            query=inputs.get("query", ""),
            reference=reference,
            answer=outputs.get("answer", ""),
        )
        response = client.chat.completions.create(
            model=_JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = (response.choices[0].message.content or "").strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)
        return {"key": "llm_judge", "score": float(parsed["score"]), "comment": parsed.get("reason", "")}
    except Exception as e:
        return {"key": "llm_judge", "score": None, "comment": f"error: {e}"}


def debug_judge(query: str, reference: str, answer: str) -> None:
    """Run the judge locally for a single example and print the result."""
    result = _llm_judge(
        inputs={"query": query},
        outputs={"answer": answer},
        reference_outputs={"reference_answer": reference},
    )
    print(f"score : {result['score']}")
    print(f"comment: {result.get('comment', '')}")


# ── Main class ─────────────────────────────────────────────────────────────────

class LangSmithEval:
    def __init__(self) -> None:
        self._client = Client()
        self._golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))

    def upload_dataset(self) -> str:
        """Upload golden set to LangSmith. Idempotent — returns URL either way."""
        existing = list(self._client.list_datasets(dataset_name=DATASET_NAME))
        if existing:
            return existing[0].url or f"dataset:{DATASET_NAME} (already exists)"

        dataset = self._client.create_dataset(
            DATASET_NAME,
            description="Personal Finance Coach — 18-item golden evaluation set",
        )
        inputs = [{"query": item["query"]} for item in self._golden]
        outputs = [
            {
                "route": item.get("route"),
                "expected_facts": item.get("expected_facts", []),
                "reference_answer": item.get("reference_answer", ""),
            }
            for item in self._golden
        ]
        self._client.create_examples(
            inputs=inputs,
            outputs=outputs,
            dataset_id=dataset.id,
        )
        return dataset.url or f"dataset:{DATASET_NAME}"

    def run_eval(self, architecture: str) -> str:
        """Run evaluation against the LangSmith dataset. Returns experiment URL."""
        if architecture == "baseline":
            from src.agents.baseline import run_baseline

            def runner(inputs: dict) -> dict:
                res = run_baseline(inputs["query"], [])
                return {
                    "answer": res.get("answer", ""),
                    "route_decision": res.get("route_decision"),
                }
        else:
            from src.agents.crew.crew import run_crew

            def runner(inputs: dict) -> dict:
                res = run_crew(inputs["query"], [])
                return {
                    "answer": res.get("answer", ""),
                    "route_decision": res.get("route_decision"),
                }

        results = ls_evaluate(
            runner,
            data=DATASET_NAME,
            evaluators=[_fact_score, _route_accuracy, _llm_judge],
            experiment_prefix=architecture,
        )

        try:
            project = self._client.read_project(name=results.experiment_name)
            return project.url or results.experiment_name
        except Exception:
            return results.experiment_name


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from dotenv import load_dotenv
    load_dotenv()

    debug_judge(
        query="How much did I spend on coffee in last month?",
        reference="You spent $76.44 on coffee in April 2026 across 17 transactions, averaging $4.50 per purchase.",
        answer="In April 2026, you spent $76.44 on coffee.",
    )
