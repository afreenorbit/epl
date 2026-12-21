"""Compare BM25 with a conservative entity and season resolver on harder questions."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import pandas as pd

from eplai.config import PLAYER_KNOWLEDGE_CSV
from eplai.rag.documents import player_to_document
from evaluate_retrieval import BM25, metrics, summarize, tokens

SEASON = re.compile(r"(?<!\d)(20\d{2})\s*[/–-]\s*(20\d{2}|\d{2})(?!\d)")
CASES = Path(__file__).with_name("entity_scope_cases.json")


class SnapshotResolver:
    def __init__(self, player_names):
        aliases = defaultdict(set)
        for name in player_names:
            parts = tokens(name)
            aliases[" ".join(parts)].add(name)
            if len(parts[-1]) >= 4:
                aliases[parts[-1]].add(name)
        self.aliases = aliases
        matches = sorted(aliases, key=lambda alias: (-len(alias.split()), -len(alias), alias))
        self.pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, matches)) + r")\b")

    def search(self, query):
        seasons = {(int(start), int(end[-2:])) for start, end in SEASON.findall(query)}
        if seasons - {(2024, 25)}:
            return [], "outside_snapshot"
        names = []
        for match in self.pattern.finditer(" ".join(tokens(query))):
            candidates = self.aliases[match.group()]
            if len(candidates) > 1:
                return [], "ambiguous_name"
            name = next(iter(candidates))
            if name not in names:
                names.append(name)
        if not names:
            return [], "unresolved_name"
        # An explicit comparison needs at least two resolved players. Do not
        # quietly answer for one player when the other is outside the snapshot.
        comparison = re.search(r"\b(compare|vs|versus)\b", query, re.IGNORECASE)
        if comparison and len(names) < 2:
            return [], "incomplete_comparison"
        return names[:5], "resolved"


def run():
    players = pd.read_csv(PLAYER_KNOWLEDGE_CSV)
    documents = {row["Player Name"]: player_to_document(row) for _, row in players.iterrows()}
    bm25 = BM25(documents)
    resolver = SnapshotResolver(documents)
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    report = defaultdict(list)
    for number, (kind, query, expected) in enumerate(cases, 1):
        if set(expected) - documents.keys():
            raise ValueError(f"Unknown gold player in case {number}")
        for name, search in (
            ("bm25", lambda q: (bm25.search(q, 5), "ranked")),
            ("entity_scope", resolver.search),
        ):
            start = perf_counter()
            hits, reason = search(query)
            elapsed = (perf_counter() - start) * 1000
            report[name].append({
                "case": number, "slice": kind, "expected": expected, "retrieved": hits,
                "reason": reason, "latency_ms": elapsed, **metrics(set(expected), hits),
            })
    return {
        "cases": len(cases), "paid_api_calls": 0,
        "summary": {
            method: {"overall": summarize(rows), **{
                kind: summarize(rows, kind) for kind in sorted({row["slice"] for row in rows})
            }} for method, rows in report.items()
        },
        "per_query": dict(report),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
