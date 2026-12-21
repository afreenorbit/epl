import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import pandas as pd

from audit_answers import grade, guarded_evaluation
from entity_scope import SnapshotResolver
from evaluate_retrieval import BM25, load_cases, metrics, reciprocal_rank_fusion
from eplai.config import PLAYER_KNOWLEDGE_CSV


def test_fixture_labels_are_unique_and_present_in_the_snapshot():
    names = set(pd.read_csv(PLAYER_KNOWLEDGE_CSV)["Player Name"])
    cases = load_cases(names)
    assert len(cases) == 100
    assert sum(not case["expected"] for case in cases) == 10
    assert sum(len(case["expected"]) == 2 for case in cases) == 10


def test_metrics_distinguish_the_first_hit_from_complete_comparison_evidence():
    result = metrics({"a", "b"}, ["c", "a"])
    assert result == {"recall": 0.5, "reciprocal_rank": 0.5, "all_evidence": False}
    assert metrics(set(), ["c"]) == {"returned_candidates": True}
    assert metrics(set(), []) == {"returned_candidates": False}


def test_bm25_folds_diacritics_and_rrf_rewards_agreement():
    index = BM25({"A": "Martin Ødegaard midfield", "B": "Martin defender"})
    assert index.search("Odegaard", 2) == ["A"]
    assert reciprocal_rank_fusion([["B", "A"], ["C", "A"]], 1) == ["A"]


def test_citation_audit_requires_the_cited_row_to_support_the_value():
    sources = [
        {"citation": 1, "player": "A", "facts": {"Goals": 8}},
        {"citation": 2, "player": "B", "facts": {"Goals": 8}},
    ]
    required = {("A", "Goals")}
    good = {"player": "A", "field": "Goals", "value": 8, "citation": 1}
    assert grade([good], sources, required)["correct"]
    assert not grade([{**good, "citation": 2}], sources, required)["correct"]
    assert not grade([{**good, "value": 9}], sources, required)["correct"]
    assert not grade([], sources, required)["correct"]
    assert grade([], sources, set())["correct"]


def test_citation_filter_does_not_use_gold_facts_to_remove_a_claim():
    sources = [{"citation": 1, "player": "A", "facts": {"Goals": 8, "Assists": 3}}]
    required = {("A", "Goals")}
    supported = {"player": "A", "field": "Goals", "value": 8, "citation": 1}
    unsupported = {**supported, "value": 9}
    extra_but_supported = {**supported, "field": "Assists", "value": 3}
    result = guarded_evaluation(grade([supported, unsupported], sources, required), required)
    assert result["correct"]
    assert len(result["claims"]) == 1
    result = guarded_evaluation(grade([supported, extra_but_supported], sources, required), required)
    assert not result["correct"]
    assert len(result["claims"]) == 2


def test_entity_scope_enforces_season_and_comparison_without_guessing():
    resolver = SnapshotResolver(["André Onana", "Amadou Onana", "Phil Foden"])
    assert resolver.search("Compare Andre Onana and Amadou Onana in 2024/25") == (
        ["André Onana", "Amadou Onana"], "resolved"
    )
    assert resolver.search("What did Onana do?") == ([], "ambiguous_name")
    assert resolver.search("Compare Phil Foden and Robert Lewandowski") == (
        [], "incomplete_comparison"
    )
    assert resolver.search("Show Phil Foden in 2023–2024.") == ([], "outside_snapshot")
