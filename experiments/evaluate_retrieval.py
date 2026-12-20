"""Benchmark ranking on the committed player profiles without paid services."""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import pandas as pd

from eplai.config import PLAYER_KNOWLEDGE_CSV
from eplai.rag.documents import player_to_document
from eplai.rag.index import WebIndex

CASES = Path(__file__).with_name("retrieval_cases.tsv")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def tokens(text):
    folded = unicodedata.normalize("NFKD", text.casefold().replace("ø", "o"))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return re.findall(r"[a-z0-9]+", folded)


class BM25:
    """Inverted index with Okapi BM25 scoring and stable tie ordering."""

    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.lengths = {}
        for name, text in documents.items():
            words = tokens(text)
            self.lengths[name] = len(words)
            for term, count in Counter(words).items():
                self.postings[term].append((name, count))
        self.average_length = statistics.mean(self.lengths.values())

    def search(self, query, top_k):
        scores = defaultdict(float)
        for term in sorted(set(tokens(query))):
            postings = self.postings.get(term, ())
            idf = math.log1p((len(self.lengths) - len(postings) + 0.5) / (len(postings) + 0.5))
            for name, count in postings:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[name] / self.average_length)
                scores[name] += idf * count * 2.2 / (count + norm)
        return sorted(scores, key=lambda name: (-scores[name], name))[:top_k]


def reciprocal_rank_fusion(rankings, top_k):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, name in enumerate(ranking, start=1):
            scores[name] += 1 / (60 + rank)
    return sorted(scores, key=lambda name: (-scores[name], name))[:top_k]


def metrics(expected, retrieved):
    if not expected:
        return {"returned_candidates": bool(retrieved)}
    ranks = [rank for rank, name in enumerate(retrieved, start=1) if name in expected]
    return {
        "recall": len(ranks) / len(expected),
        "reciprocal_rank": 1 / ranks[0] if ranks else 0,
        "all_evidence": len(ranks) == len(expected),
    }


def load_cases(names):
    with CASES.open(encoding="utf-8", newline="") as handle:
        cases = list(csv.DictReader(handle, delimiter="\t"))
    if len({case["query"] for case in cases}) != len(cases):
        raise ValueError("Expected unique evaluation queries.")
    for case in cases:
        expected = set(filter(None, (case["players"] or "").strip().split("|")))
        if expected - names or bool(expected) == (case["slice"] == "unsupported"):
            raise ValueError(f"Invalid gold labels: {case}")
        case["expected"] = expected
    return cases


def build_dense(documents, model_name=MODEL):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    embedder = SentenceTransformer(
        model_name, revision=REVISION if model_name == MODEL else None, device="cpu"
    )
    chunks = [{"player": name, "text": text} for name, text in documents.items()]
    embeddings = embedder.encode(
        list(documents.values()), normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    )
    dense = WebIndex(chunks, embeddings, model_name)
    # Reuse the loaded model for WebIndex's query encoder and FAISS search.
    dense._model = embedder
    return dense


def summarize(rows, slice_name=None):
    rows = [row for row in rows if slice_name is None or row["slice"] == slice_name]
    answerable = [row for row in rows if "recall" in row]
    unsupported = [row for row in rows if "returned_candidates" in row]
    latencies = [row["latency_ms"] for row in rows]
    result = {
        "queries": len(rows),
        "p50_ms": statistics.median(latencies),
        "p95_ms": statistics.quantiles(latencies, n=100, method="inclusive")[94],
    }
    if answerable:
        for field in ("recall", "reciprocal_rank", "all_evidence"):
            result[field] = statistics.mean(row[field] for row in answerable)
    if unsupported:
        result["unsupported_candidate_rate"] = statistics.mean(
            row["returned_candidates"] for row in unsupported
        )
    return result


def run(top_k=5, model_name=MODEL):
    profiles = pd.read_csv(PLAYER_KNOWLEDGE_CSV)
    if profiles["Player Name"].duplicated().any():
        raise ValueError("Player labels require unique names in this snapshot.")
    documents = {row["Player Name"]: player_to_document(row) for _, row in profiles.iterrows()}
    cases = load_cases(set(documents))
    setup = perf_counter()
    lexical = BM25(documents)
    bm25_build_seconds = perf_counter() - setup
    setup = perf_counter()
    dense = build_dense(documents, model_name)
    dense.search("warmup", top_k=top_k)
    dense_setup_seconds = perf_counter() - setup
    candidate_k = max(top_k, 20)

    def vector_search(query, limit):
        return [hit["player"] for hit in dense.search(query, top_k=limit)]

    def hybrid_search(query):
        return reciprocal_rank_fusion(
            [lexical.search(query, candidate_k), vector_search(query, candidate_k)], top_k
        )

    retrievers = {
        "bm25": lambda query: lexical.search(query, top_k),
        "minilm_faiss": lambda query: vector_search(query, top_k),
        "hybrid_rrf": hybrid_search,
    }
    runs = defaultdict(list)
    for idx, case in enumerate(cases):
        # Rotate order so a method is not always timed first.
        methods = list(retrievers)
        for method in methods[idx % 3:] + methods[:idx % 3]:
            started = perf_counter()
            hits = retrievers[method](case["query"])
            elapsed = perf_counter() - started
            runs[method].append({
                "case": idx + 1,
                "slice": case["slice"],
                "expected": sorted(case["expected"]),
                "retrieved": hits,
                "latency_ms": elapsed * 1000,
                **metrics(case["expected"], hits),
            })
    return {
        "top_k": top_k,
        "profiles": len(documents),
        "model": model_name,
        "revision": REVISION if model_name == MODEL else None,
        "dataset_sha256": hashlib.sha256(PLAYER_KNOWLEDGE_CSV.read_bytes()).hexdigest(),
        "case_file_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "bm25_build_seconds": bm25_build_seconds,
        "dense_setup_seconds": dense_setup_seconds,
        "paid_api_cost": 0,
        "summary": {
            method: {"overall": summarize(rows), **{
                name: summarize(rows, name) for name in sorted({row["slice"] for row in rows})
            }} for method, rows in runs.items()
        },
        "per_query": dict(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default=MODEL, help="Model name or local model directory.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    report = run(args.top_k, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
