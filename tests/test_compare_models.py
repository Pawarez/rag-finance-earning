# ตรวจการเลือกคำถามและหลักฐานที่ใช้เทียบโมเดล
from collections import Counter

from src.evaluation.compare_models import pick_chunk, pick_questions


def chunk(name, doc, statement):
    return {"chunk_id": name, "metadata": {"doc_id": doc, "statement": statement}}


def test_pick_chunk_prefers_source_year_then_main_statement():
    candidates = [chunk("a", "fy2025", "income_statement"), chunk("b", "fy2024", "other"),
                  chunk("c", "fy2024", "cash_flow"), chunk("d", "fy2024", None)]
    assert pick_chunk(candidates, "fy2024")["chunk_id"] == "c"


def test_pick_questions_is_repeatable_and_covers_every_type():
    types = ["lookup", "change", "growth", "margin", "multi_year", "free_cash_flow", "cross_company"]
    golds = [{"question_id": f"{t}-{n}", "question_type": t} for t in types for n in range(10)]
    picked = pick_questions(golds)
    assert picked == pick_questions(golds[::-1]) and len(picked) == 30
    assert Counter(g["question_type"] for g in picked) == {t: 6 if t == "lookup" else 4 for t in types}
