# ทดสอบการให้คะแนนคำตอบด้วยข้อความสั้น ๆ ที่รู้ผลอยู่แล้ว
import json

import pytest

from src.evaluation.answer_metrics import find_outcome, is_correct, is_refusal, score_run


def gold(value, unit="USD millions", kind="lookup", inputs=None, answer_type="number"):
    return {"question_type": kind, "answer_type": answer_type, "unit": unit, "expected_value": value, "answerable": True,
            "expected_values": inputs, "calculation": "formula" if inputs else None, "tolerance": {"value": 0.005}}


REVENUE = gold(245122.0)
ASSETS = gold(-5739.0, kind="change", inputs={"2024": 364980.0, "2025": 359241.0})
GROWTH = gold(15.67, "percent", "growth", {"2023": 211915.0, "2024": 245122.0}, "percent")
EPS = gold(2.9, "USD per share")


@pytest.mark.parametrize("answer,expected,correct", [
    ("Revenue for the year ended June 30, 2024 was $245,122 million.", REVENUE, True),
    ("Revenue was $245.1 billion.", REVENUE, True),
    ("Revenue was ($245,122 million).", REVENUE, True),
    ("Revenue was $211,915 million in 2023 and $245,122 million in 2024.", REVENUE, False),
    ("Revenue was $211,915 million.\n\nAnswer: $245,122 million", REVENUE, True),
    ("Revenue was $245.1 million.", REVENUE, False),  # ผิดหน่วย
    ("Answer: It decreased from $364,980 million to $359,241 million, or $5,739 million.", ASSETS, True),
    ("Answer: The change was -$5,739 million.", ASSETS, True),
    ("Answer: (5,739)", ASSETS, True),
    ("Answer: It increased by $5,739 million.", ASSETS, False),  # ผิดทิศทาง
    ("It grew 10%. Recalculating gives 15.7%", GROWTH, True),
    ("It grew 10%.", GROWTH, False),
    ("Diluted EPS for 2023 was $2.90.", EPS, True),
])
def test_numbers(answer, expected, correct):
    assert is_correct(answer, expected) is correct


def test_every_year_must_be_right():
    expected = gold(None, kind="multi_year", inputs={"2024": 391035.0, "2025": 416161.0}, answer_type="number_list")
    assert is_correct("2024: $391,035 million\n2025: $416,161 million", expected)
    assert not is_correct("2024: $391,035 million", expected)
    assert not is_correct("2024: $416,161 million\n2025: $391,035 million", expected)


def test_company_comparison():
    expected = gold(None, kind="cross_company", inputs={"AAPL": 416161.0, "GOOGL": 402836.0}, answer_type="entity")
    assert is_correct("Apple reported higher revenue than Alphabet.", expected)
    assert not is_correct("Answer: Alphabet", expected)


@pytest.mark.parametrize("answer,refused", [
    ("Insufficient evidence.", True),
    ("There is insufficient information to determine it.\nRevenue was $5 million.", True),
    ("Some tables are insufficient data.\n\nAnswer: $245,122 million", False),
    ("Revenue was $245,122 million.", False),
])
def test_refusal(answer, refused):
    assert is_refusal(answer) is refused


def test_outcome_separates_misreading_from_bad_arithmetic():
    def outcome(answer, has_evidence=True, refused=False, cut_off=False):
        return find_outcome(GROWTH, answer, False, refused, has_evidence, cut_off)
    assert outcome("", has_evidence=False) == "evidence_missing"
    assert outcome("", refused=True) == "refused"
    assert outcome("", cut_off=True) == "cut_off"
    assert outcome("$211,915 million to $245,122 million is 12%") == "miscalculated"
    assert outcome("$211,915 million to $900 million is 12%") == "wrong_value"


def test_failed_calls_are_not_scored_as_wrong(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"chunk_set": "table_aware_sentence"}))
    (tmp_path / "predictions.jsonl").write_text(json.dumps({"question_id": "q-pilot-01", "error": "down"}) + "\n")
    with pytest.raises(SystemExit, match="1 จาก 1"):
        score_run(tmp_path)
    assert not (tmp_path / "answer_summary.json").exists()
