"""Audit structured answers and citations against retrieved snapshot evidence."""

import argparse
import json
import statistics
from numbers import Real
from pathlib import Path
from time import perf_counter

import pandas as pd
import requests

from eplai.config import PLAYER_KNOWLEDGE_CSV
from evaluate_retrieval import load_cases

# One-based row IDs from retrieval_cases.tsv, excluding the header.
AUDIT_FIELDS = {
    1: ("Assists",), 2: ("Club", "Position"), 8: ("Assists",), 15: ("Goals", "Assists"),
    21: ("Conversion %",), 37: ("Goals_per90",), 44: ("Assists", "Passes%"), 61: ("Assists",),
    68: ("Passes%",), 81: ("Assists",), 82: ("Goals",), 89: ("Goals",),
    91: (), 92: (), 94: (), 96: (),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "player": {"type": "string"},
                    "field": {"type": "string"},
                    "value": {"type": ["string", "number"]},
                    "citation": {"type": "integer"},
                },
                "required": ["player", "field", "value", "citation"],
            },
        },
    },
    "required": ["claims"],
}
SYSTEM = """You answer questions about a fixed Premier League player table.
Only return atomic facts requested by the question and explicitly present in the sources.
Cite the integer citation from the corresponding row. Copy field names exactly.
Return an empty claims list when there is no source about the requested player.
For comparisons return one claim per requested player. Do not infer new statistics."""


def equivalent(reference, candidate):
    if isinstance(reference, Real) and not isinstance(candidate, bool):
        try:
            return abs(reference - float(candidate)) <= 0.0005
        except (ValueError, TypeError):
            return False
    return (isinstance(reference, str) and isinstance(candidate, str)
            and reference.casefold() == candidate.strip().casefold())


def grade(claims, sources, required):
    by_citation = {source["citation"]: source for source in sources}
    supported = set()
    findings = []
    for claim in claims:
        source = by_citation.get(claim["citation"])
        pair = (claim["player"], claim["field"])
        valid_citation = bool(
            source and source["player"] == pair[0] and pair[1] in source["facts"]
            and equivalent(source["facts"][pair[1]], claim["value"])
        )
        if valid_citation:
            supported.add(pair)
        findings.append({**claim, "citation_supports_claim": valid_citation,
                         "requested_fact": pair in required})
    return {
        "claims": findings,
        "correct": supported == required and all(
            claim["citation_supports_claim"] and claim["requested_fact"] for claim in findings
        ),
        "abstained": not claims,
    }


def guarded_evaluation(evaluation, required):
    """Filter only on citation support, then score the surviving output."""
    if evaluation.get("invalid_output"):
        return {"claims": [], "correct": False, "abstained": False}
    supported = [
        claim for claim in evaluation["claims"] if claim["citation_supports_claim"]
    ]
    supported_pairs = {(claim["player"], claim["field"]) for claim in supported}
    return {
        "claims": supported,
        "correct": supported_pairs == required,
        "abstained": not supported,
    }


def run(retrieval_file, method, model, port):
    with requests.Session() as session:
        session.trust_env = False
        return audit(session, retrieval_file, method, model, port)


def audit(session, retrieval_file, method, model, port):
    rows = pd.read_csv(PLAYER_KNOWLEDGE_CSV).set_index("Player Name").to_dict("index")
    cases = load_cases(set(rows))
    evidence = {
        row["case"]: row["retrieved"]
        for row in json.loads(retrieval_file.read_text(encoding="utf-8"))["per_query"][method]
    }
    allowed_fields = set().union(*AUDIT_FIELDS.values())
    records = []
    for number, fields in AUDIT_FIELDS.items():
        case = cases[number - 1]
        required = {(name, field) for name in case["expected"] for field in fields}
        sources = [
            {"citation": idx, "player": name, "facts": {
                field: round(rows[name][field], 3) if isinstance(rows[name][field], float)
                else rows[name][field] for field in sorted(allowed_fields)
            }}
            for idx, name in enumerate(evidence[number], 1)
        ]
        prompt = json.dumps({"question": case["query"], "sources": sources}, ensure_ascii=False)
        started = perf_counter()
        response = session.post(
            f"http://127.0.0.1:{port}/api/generate",
            json={
                "model": model, "system": SYSTEM, "prompt": prompt, "stream": False,
                "think": False, "format": SCHEMA,
                "options": {"temperature": 0, "seed": 42, "num_predict": 300, "num_thread": 4},
            },
            timeout=(3, 180),
        )
        response.raise_for_status()
        output = response.json()
        elapsed = perf_counter() - started
        try:
            claims = json.loads(output["response"])["claims"]
            evaluation = grade(claims, sources, required)
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            evaluation = {"claims": [], "correct": False, "abstained": False, "invalid_output": True}
        records.append({
            "case": number,
            "query": case["query"],
            "citation_to_player": {source["citation"]: source["player"] for source in sources},
            "expected_player_fields": sorted(required),
            "all_expected_players_retrieved": case["expected"] <= set(evidence[number]),
            "duration_sec": elapsed,
            "input_tokens": output.get("prompt_eval_count"),
            "output_tokens": output.get("eval_count"),
            "model_output": output["response"],
            **evaluation,
            "citation_filtered": guarded_evaluation(evaluation, required),
        })
        print(f"case={number} correct={evaluation['correct']} duration_sec={elapsed:.2f}", flush=True)

    claims = [claim for record in records for claim in record["claims"]]
    negatives = [record for record in records if not record["expected_player_fields"]]
    return {
        "model": model,
        "retrieval": method,
        "paid_api_cost": 0,
        "answers": len(records),
        "correct": sum(record["correct"] for record in records),
        "claims": len(claims),
        "supported_claims": sum(claim["citation_supports_claim"] for claim in claims),
        "unsupported_queries": len(negatives),
        "correct_abstentions": sum(record["abstained"] for record in negatives),
        "citation_filtered_correct": sum(
            record["citation_filtered"]["correct"] for record in records
        ),
        "citation_filtered_abstentions": sum(
            record["citation_filtered"]["abstained"] for record in negatives
        ),
        "p50_duration_sec": statistics.median(record["duration_sec"] for record in records),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--method", default="bm25")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.retrieval, args.method, args.model, args.port)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
