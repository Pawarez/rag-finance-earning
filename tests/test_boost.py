"""ทดสอบการเรียงใหม่ด้วยปีและบริษัท โดยไม่เปิดดัชนีหรือโหลดโมเดล"""
import pytest

from src.evaluation.compare_boost import pick_best, split_questions
from src.retrieval.boost import boost, find_tickers, find_years


def make_chunks():
    rows = [("a", "AAPL", 2025, 0.75), ("b", "MSFT", 2024, 0.74), ("c", "AAPL", 2024, 0.72), ("d", "MSFT", 2023, 0.70)]
    return [{"rank": rank, "chunk_id": chunk_id, "text": "", "similarity": similarity,
             "metadata": {"ticker": ticker, "fiscal_year": year}}
            for rank, (chunk_id, ticker, year, similarity) in enumerate(rows, start=1)]


@pytest.mark.parametrize("question,years", [
    ("revenue for FY2024?", {2024}),
    ("from fiscal 2023 to fiscal 2024", {2023, 2024}),
    ("revenue of 120245 or 20245", set()),
    ("total revenue?", set()),
])
def test_find_years(question, years):
    assert find_years(question) == years


@pytest.mark.parametrize("question,tickers", [
    ("What was Apple's net income?", {"AAPL"}),
    ("AMD or Intel?", {"AMD", "INTC"}),
    ("msft revenue", {"MSFT"}),
    ("IBM's revenue and metadata", set()),  # ไม่อยู่ในรายชื่อ และ metadata ไม่ใช่ Meta
])
def test_find_tickers(question, tickers):
    assert find_tickers(question) == tickers


@pytest.mark.parametrize("year_bonus,company_bonus,order", [
    (0, 0, "abcd"),      # ปิด = อันดับเดิม
    (0.1, 0, "bcad"),    # เล่มปี 2024 ขึ้นก่อน
    (0, 0.1, "acbd"),    # Apple ขึ้นก่อน
    (0.1, 0.1, "cabd"),  # ตรงทั้งคู่ขึ้นก่อน
])
def test_boost_reorders_without_dropping(year_bonus, company_bonus, order):
    original = make_chunks()
    result = boost("Apple net income in FY2024?", original, year_bonus, company_bonus)
    assert "".join(chunk["chunk_id"] for chunk in result) == order
    assert [chunk["rank"] for chunk in result] == [1, 2, 3, 4]
    assert original == make_chunks()  # ไม่แก้ของเดิม


def test_boost_without_year_or_company_keeps_order():
    result = boost("total revenue?", make_chunks(), 0.1, 0.1)
    assert [chunk["chunk_id"] for chunk in result] == list("abcd")


def test_split_is_balanced_and_repeatable():
    gold = [{"question_id": f"{kind}-{i}", "question_type": kind} for kind in ("lookup", "growth") for i in range(10)]
    tune_ids, test_ids = split_questions(gold)
    assert split_questions(gold) == (tune_ids, test_ids)
    assert not set(tune_ids) & set(test_ids) and len(tune_ids + test_ids) == 20
    assert sum(q.startswith("lookup") for q in tune_ids) == 5


def test_best_bonus_ignores_test_questions_and_prefers_small():
    def rows(tune, test):
        return {"tune": {"recall@budget": tune}, "test": {"recall@budget": test}}
    scores = {(0, 0): rows(0.5, 0.5), (0.1, 0): rows(0.8, 0.1), (0.2, 0): rows(0.8, 0.9), (0.3, 0): rows(0.6, 1.0)}
    assert pick_best(scores, ["tune"], list(scores)) == (0.1, 0)
