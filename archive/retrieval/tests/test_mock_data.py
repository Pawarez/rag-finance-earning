"""Check the initial synthetic fixture, without requiring model downloads."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_mock_fixture() -> None:
    chunks = read_jsonl(DATA / "mock/chunks.jsonl")
    questions = read_jsonl(DATA / "benchmark/questions.jsonl")
    truth = read_jsonl(DATA / "benchmark/ground_truth.jsonl")

    chunk_ids = {chunk["chunk_id"] for chunk in chunks}
    question_ids = {question["question_id"] for question in questions}
    assert len(chunk_ids) == len(chunks) == 20
    assert len(question_ids) == len(questions) == 13
    assert {row["question_id"] for row in truth} == question_ids
    assert len(truth) == len(questions)
    assert all(chunk["metadata"]["synthetic"] for chunk in chunks)
    assert all(chunk["metadata"]["source_url"].startswith("https://example.invalid/") for chunk in chunks)

    categories = {question["question_id"]: question["category"] for question in questions}
    for row in truth:
        relevant = set(row["relevant_chunk_ids"])
        required = set(row["required_chunk_ids"])
        assert required <= relevant <= chunk_ids
        assert row["answerable"] == (categories[row["question_id"]] != "unanswerable")
        assert row["answerable"] == bool(required)
        assert row["answerable"] == (row["expected_answer"] is not None)
