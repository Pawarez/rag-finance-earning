"""Regression checks for the integrated Dense pipeline, without model downloads."""
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest

from src.evaluation.retrieval_metrics import evaluate
from src.generation import context
from src.indexing.vector_store import check_ids, create_index, find_index, index_settings
from src.retrieval.dense import format_results


def test_index_versions_and_wrong_ids(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    chunks = [SimpleNamespace(chunk_id="a", text="One", metadata={"ticker": "A"})]
    vectors = np.array([[1.0, 0.0]])
    plain = index_settings({"model": "model", "company_prefix": False}, "sha")
    prefixed = index_settings({"model": "model", "company_prefix": True}, "sha")
    first = create_index(client, "naive", chunks, vectors, plain)
    second = create_index(client, "naive", chunks, vectors, prefixed)
    assert first.name != second.name
    for settings, collection in [(plain, first), (prefixed, second)]:
        assert find_index(client, "naive", settings, {"a"}).name == collection.name
    with pytest.raises(ValueError, match="Missing 1"):
        check_ids(second, {"b"})


def test_outdated_or_incomplete_index_is_not_used(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    chunks = [SimpleNamespace(chunk_id="a", text="One", metadata={"ticker": "A"})]
    embedding = {"model": "model", "company_prefix": True}
    create_index(client, "naive", chunks, np.array([[1.0, 0.0]]), index_settings(embedding, "old file"))
    assert find_index(client, "naive", index_settings(embedding, "new file"), {"a"}) is None
    assert find_index(client, "naive", index_settings(embedding, "old file"), {"a", "b"}) is None


def test_equal_distance_keeps_row_data_aligned():
    result = {"ids": [["b", "a"]], "documents": [["B", "A"]],
              "metadatas": [[{}, {}]], "distances": [[0.25, 0.25]]}
    rows = format_results(result)
    assert [(r["chunk_id"], r["text"], r["similarity"]) for r in rows] == [
        ("a", "A", 0.75), ("b", "B", 0.75)
    ]
    result["documents"] = [["B"]]
    with pytest.raises(ValueError):
        format_results(result)


def test_header_budget_and_citations(monkeypatch):
    monkeypatch.setattr(context, "count_tokens", lambda text, repo: len(text))
    meta = {"company": "Apple Inc.", "ticker": "AAPL", "fiscal_year": 2024, "block_type": "mixed"}
    rows = [{"chunk_id": cid, "text": "Revenue", "metadata": meta} for cid in ("a", "b")]
    expected = "[S1] Apple Inc. (AAPL) | 10-K report FY2024\nRevenue"
    text, citations, used = context.build_context(rows, len(expected), "test", "source")
    assert text == expected and used == len(expected)
    assert context.cited_chunk_ids("[S1, S2]", citations) == ["a"]
    assert context.build_context(rows, used - 1, "test", "source") == ("", {}, 0)
    assert context.build_context(rows[:1], used, "test", "label")[0] == "[S1]\nRevenue"


def test_candidate_recall_and_budget_are_distinct():
    gold = [{"question_id": "q", "question_type": "margin", "split": "main", "answerable": True,
             "evidence_ids": ["e1", "e2"], "fiscal_years": [2024], "tickers": ["AAPL"]}]
    emap = [{"evidence_id": "e1", "chunk_set": "naive", "chunk_ids": ["a", "b"]},
            {"evidence_id": "e2", "chunk_set": "naive", "chunk_ids": ["c"]}]
    evidence = [{"evidence_id": e, "fiscal_year": 2024} for e in ("e1", "e2")]
    prediction = {"question_id": "q", "ranked_chunks": ["a", "b", "c"],
                  "context_chunks": ["a", "b"], "context_tokens": 100}
    rows, summary = evaluate([prediction], gold, emap, evidence, "naive", budget=True, token_budget=100)
    assert rows[0]["full_recall@3"] == rows[0]["all_years@budget"] == 1
    assert rows[0]["recall@budget"] == 0.5
    assert summary["context"]["lost_full_recall_count"] == 1
    with pytest.raises(ValueError, match="context_tokens"):
        evaluate([prediction], gold, emap, evidence, "naive", budget=True, token_budget=99)
