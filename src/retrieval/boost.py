"""
เรียง chunk ใหม่ด้วย metadata: ชิ้นที่ปีหรือบริษัทตรงกับคำถามได้โบนัส

    คะแนนใหม่ = similarity + โบนัสปี + โบนัสบริษัท

ไม่ตัดชิ้นไหนทิ้ง แค่สลับอันดับ และอ่านปีกับบริษัทจากข้อความคำถามเท่านั้น ไม่ใช้เฉลย
"""
import csv
import re
from functools import lru_cache

COMPANIES_FILE = "data/catalog/companies.csv"


def boost(question: str, chunks: list[dict], year_bonus: float, company_bonus: float) -> list[dict]:
    """คืน chunk ชุดเดิมที่เรียงใหม่ โดยเพิ่ม score และแก้ rank ให้ตรง (โบนัส 0 ทั้งคู่ = อันดับเดิม)"""
    years, tickers = find_years(question), find_tickers(question)

    boosted = []
    for chunk in chunks:
        score = chunk["similarity"]
        if chunk["metadata"]["fiscal_year"] in years:  # ปีของเล่ม 10-K
            score += year_bonus
        if chunk["metadata"]["ticker"] in tickers:
            score += company_bonus
        boosted.append({**chunk, "score": score})

    boosted.sort(key=lambda chunk: -chunk["score"])  # คะแนนเท่ากันจะคงลำดับเดิมไว้
    for rank, chunk in enumerate(boosted, start=1):
        chunk["rank"] = rank
    return boosted


def find_years(question: str) -> set[int]:
    """'from FY2023 to fiscal 2024' -> {2023, 2024} ไม่ใช้ \\b เพราะจะอ่าน FY2024 ไม่ออก"""
    return {int(year) for year in re.findall(r"(?<!\d)(20\d\d)(?!\d)", question)}


def find_tickers(question: str) -> set[str]:
    """'Apple or AMD' -> {'AAPL', 'AMD'} บริษัทที่ไม่อยู่ในรายชื่อจะไม่ได้อะไรกลับมา"""
    return {ticker for name, ticker in company_names() if re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE)}


@lru_cache(maxsize=1)
def company_names() -> list[tuple[str, str]]:
    """คู่ (คำที่ใช้เรียก, ticker) จากรายชื่อบริษัท เช่น ('Apple', 'AAPL') และ ('AAPL', 'AAPL')"""
    with open(COMPANIES_FILE, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [(row[column], row["ticker"]) for row in rows for column in ("short_name", "ticker")]
