# ให้คะแนนคำตอบของโมเดลหนึ่งรอบทดลอง เทียบกับ gold.jsonl
#
#     python -m src.evaluation.answer_metrics --run experiments/dense/sentence/<run_id>
#
# กติกา
#   ตัวเลข         ค่าที่โมเดลสรุปต้องต่างจากเฉลยไม่เกิน 0.5% และทิศทางเพิ่ม/ลดต้องถูก
#   หลายปี         ต้องมีครบทุกปี และค่าต้องอยู่บรรทัดเดียวกับปีนั้น
#   เทียบบริษัท    ต้องเลือกบริษัทถูก
#   ไม่มีคำตอบ     ต้องบอกว่าหลักฐานไม่พอ
#
# ข้อที่ผิดแยกสาเหตุเป็น
#   evidence_missing  หลักฐานเข้า context ไม่ครบ (พลาดที่การค้น)
#   refused           หลักฐานครบ แต่โมเดลบอกว่าไม่พอ
#   cut_off           หลักฐานครบ แต่เขียนจนชนเพดาน token ก่อนสรุป
#   miscalculated     หลักฐานครบ หยิบตัวเลขตั้งต้นถูกครบ แต่คิดผลลัพธ์ผิด
#   wrong_value       หลักฐานครบ แต่หยิบตัวเลขหรือบริษัทผิด
#
# ผลลัพธ์: answer_scores.csv (รายข้อ) และ answer_summary.json (ภาพรวม)
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.retrieval_metrics import load_jsonl

BENCHMARK = Path("data/benchmark")
COMPANIES_FILE = Path("data/catalog/companies.csv")
REFUSAL = re.compile(r"insufficient (?:evidence|information|data)|evidence is insufficient|"
                     r"(?:cannot|can't|can not|impossible to) (?:be )?(?:determin|calculat|answer|compar)", re.IGNORECASE)
DOWN = re.compile(r"decreas|declin|\bfell\b|drop|reduc|negative|\bloss\b|lower|shrank|shrink", re.IGNORECASE)
NUMBER = re.compile(r"(?P<open>\()?(?P<minus>[-−–])?(?P<dollar>\$)?\s?(?P<minus2>[-−])?(?P<digits>\d[\d,]*(?:\.\d+)?)(?P<close>\))?"
                    r"\s*(?P<unit>%|percent|trillion|billion|million|thousand)?", re.IGNORECASE)
TO_MILLIONS = {"trillion": 1e6, "billion": 1e3, "million": 1, "thousand": 1e-3}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="ให้คะแนนคำตอบของโมเดล")
    parser.add_argument("--run", required=True, help="โฟลเดอร์รอบทดลอง")
    print_summary(score_run(Path(parser.parse_args(argv).run)))


def score_run(folder: Path) -> dict:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    predictions = {p["question_id"]: p for p in load_jsonl(folder / "predictions.jsonl")}
    failed = [question_id for question_id, p in predictions.items() if "raw_answer" not in p]
    if failed:  # ถ้าปล่อยผ่าน ข้อที่เรียกโมเดลไม่สำเร็จจะถูกนับเป็นตอบผิด
        raise SystemExit(f"{folder}: ไม่มีคำตอบของโมเดล {len(failed)} จาก {len(predictions)} ข้อ จึงยังไม่ให้คะแนน เช่น {failed[0]}")

    evidence = {m["evidence_id"]: set(m["chunk_ids"]) for m in load_jsonl(BENCHMARK / "evidence_map.jsonl")
                if m["chunk_set"] == config["chunk_set"]}
    limit = config.get("max_output_tokens") or 512
    rows = [score_question(gold, predictions[gold["question_id"]], evidence, limit)
            for gold in load_jsonl(BENCHMARK / "gold.jsonl") if gold["question_id"] in predictions]

    summary = summarize(rows)
    with (folder / "answer_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "answer_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------- ให้คะแนนหนึ่งข้อ ----------
def score_question(gold: dict, prediction: dict, evidence: dict, output_limit: int) -> dict:
    answer = clean(prediction.get("raw_answer", ""))
    refused = is_refusal(answer)
    correct = refused if not gold["answerable"] else not refused and is_correct(answer, gold)

    needed = [evidence[evidence_id] for evidence_id in gold["evidence_ids"]]
    context, cited = set(prediction["context_chunks"]), set(prediction.get("cited_ids", []))
    has_evidence = all(chunks & context for chunks in needed)
    cut_off = prediction.get("output_tokens", 0) >= output_limit
    return {
        "question_id": gold["question_id"], "question_type": gold["question_type"], "answerable": gold["answerable"],
        "correct": correct, "refused": refused, "has_evidence": has_evidence,
        "cited_evidence": any(chunks & cited for chunks in needed), "hit_output_limit": cut_off,
        "outcome": find_outcome(gold, answer, correct, refused, has_evidence, cut_off),
    }


def find_outcome(gold, answer, correct, refused, has_evidence, cut_off) -> str:
    if correct:
        return "correct"
    if not gold["answerable"]:
        return "should_refuse"  # ไม่มีข้อมูล แต่โมเดลตอบมา
    if not has_evidence:
        return "evidence_missing"
    if refused:
        return "refused"
    if cut_off:
        return "cut_off"
    if gold["calculation"] and gold["answer_type"] != "entity" and has_all_inputs(answer, gold):
        return "miscalculated"
    return "wrong_value"


def has_all_inputs(answer: str, gold: dict) -> bool:
    found = [abs(n["value"]) for n in read_numbers(answer, "USD millions")]
    return all(any(is_close(value, abs(expected)) for value in found) for expected in gold["expected_values"].values())


def is_correct(answer: str, gold: dict) -> bool:
    if gold["answer_type"] == "entity":
        return chosen_company(answer, gold) == max(gold["expected_values"], key=gold["expected_values"].get)
    if gold["answer_type"] == "number_list":
        return all(year_has_value(answer, year, value) for year, value in gold["expected_values"].items())
    final = final_number(answer, gold)
    return final is not None and matches(final, gold)


# ---------- อ่านคำตอบ ----------
def clean(answer: str) -> str:
    # ตัดป้าย [S1] และเครื่องหมายตกแต่งออก เพื่อไม่ให้เลขในป้ายปนกับคำตอบ
    answer = re.sub(r"\[[^\]]*\bS\d+[^\]]*\]", "", answer)
    answer = re.sub(r"\\text\{([^}]*)\}", r"\1", answer).replace("\\%", "%").replace("\\$", "$")
    return re.sub(r"[*_`]|\$\$", "", answer)


def conclusion(answer: str) -> str:
    # ส่วนที่โมเดลเขียนไว้หลังคำว่า Answer: อันสุดท้าย ถ้าไม่มีคืนค่าว่าง
    parts = re.split(r"(?:^|\n)\W*(?:final\s+)?(?:answer|conclusion)\s*:", answer, flags=re.IGNORECASE)
    return parts[-1].strip() if len(parts) > 1 else ""


def is_refusal(answer: str) -> bool:
    # ดูเฉพาะส่วนสรุป ถ้าไม่มีส่วนสรุป ดูประโยคแรกกับย่อหน้าสุดท้าย
    final = conclusion(answer)
    if final:
        return bool(REFUSAL.search(final))
    paragraphs = [p for p in answer.split("\n") if p.strip()] or [""]
    return bool(REFUSAL.search(paragraphs[0]) or REFUSAL.search(paragraphs[-1]))


def read_numbers(text: str, unit: str) -> list[dict]:
    # ตัวเลขทุกตัวในข้อความที่เป็นหน่วยเดียวกับเฉลย แปลงเงินเป็นหน่วยล้าน
    numbers = []
    for match in NUMBER.finditer(text):
        digits, found_unit = match["digits"].rstrip(","), (match["unit"] or "").lower()
        is_percent = found_unit in ("%", "percent")
        # เลขเปล่า ๆ เช่น 30 ใน "June 30" หรือปี 2024 ไม่ใช่ตัวเงิน
        is_money = not is_percent and (match["dollar"] or found_unit or "," in digits or (unit == "USD per share" and "." in digits))
        if not (is_percent if unit == "percent" else is_money):
            continue
        value = float(digits.replace(",", ""))
        if unit == "USD millions":
            value *= TO_MILLIONS.get(found_unit, 1)
            if not found_unit and value >= 1e8:  # เขียนเป็นดอลลาร์เต็ม เช่น 245,122,000,000
                value /= 1e6
        negative = match["minus"] or match["minus2"] or (match["open"] and match["close"])  # -5,739 หรือ (5,739)
        numbers.append({"value": -value if negative else value, "start": match.start(), "text": text})
    return numbers


def final_number(answer: str, gold: dict) -> dict | None:
    # ค่าที่โมเดลสรุป: ดูหลังคำว่า Answer: ก่อน ถ้าไม่มี คำถามคำนวณใช้ตัวสุดท้าย คำถามหาค่าใช้ตัวแรก
    # คำถามคำนวณจะข้ามตัวเลขตั้งต้น เช่น "ลดลงจาก 364,980 เป็น 359,241 คือ 5,739" ให้ใช้ 5,739
    inputs = list(gold["expected_values"].values()) if gold["calculation"] else []

    def results_in(text):
        return [n for n in read_numbers(text, gold["unit"]) if not any(is_close(abs(n["value"]), abs(i)) for i in inputs)]

    numbers = results_in(conclusion(answer))
    if numbers:
        return numbers[0]
    numbers = results_in(answer)
    if not numbers:
        return None
    return numbers[-1] if gold["calculation"] else numbers[0]


def matches(number: dict, gold: dict) -> bool:
    value, expected = number["value"], gold["expected_value"]
    if not is_close(abs(value), abs(expected), gold["tolerance"]["value"]):
        return False
    sentence = sentence_around(number["text"], number["start"])
    says_down = value < 0 or bool(DOWN.search(sentence))
    if expected < 0:
        return says_down
    return value > 0 and not (gold["question_type"] in ("change", "growth") and says_down)


def sentence_around(text: str, position: int) -> str:
    start = max(text.rfind("\n", 0, position), text.rfind(". ", 0, position)) + 1
    ends = [end for end in (text.find("\n", position), text.find(". ", position)) if end != -1]
    return text[start:min(ends, default=len(text))]


def year_has_value(answer: str, year: str, expected: float) -> bool:
    lines = [line for line in answer.split("\n") if year in line]
    return any(is_close(abs(n["value"]), expected) for line in lines for n in read_numbers(line, "USD millions"))


def chosen_company(answer: str, gold: dict) -> str | None:
    # บริษัทแรกที่เอ่ยถึงในส่วนสรุป หรือในประโยคที่บอกว่าใครมากกว่า
    names = {ticker: name for ticker, name in company_names().items() if ticker in gold["expected_values"]}
    sentences = [conclusion(answer)] + [s for s in re.split(r"\n|\. ", answer)
                                        if re.search(r"higher|more|greater|exceed|larger", s, re.IGNORECASE)]
    for sentence in sentences:
        positions = {ticker: sentence.lower().find(name.lower()) for ticker, name in names.items()}
        mentioned = {ticker: position for ticker, position in positions.items() if position >= 0}
        if mentioned:
            return min(mentioned, key=mentioned.get)
    return None


def company_names() -> dict[str, str]:
    with COMPANIES_FILE.open(encoding="utf-8", newline="") as file:
        return {row["ticker"]: row["short_name"] for row in csv.DictReader(file)}


def is_close(value: float, expected: float, tolerance: float = 0.005) -> bool:
    return abs(value - expected) <= tolerance * abs(expected) + 1e-9


# ---------- สรุปผล ----------
def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    with_evidence = [r for r in answerable if r["has_evidence"]]
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    return {
        "n_questions": len(rows),
        "n_answerable": len(answerable), "correct": count(answerable, "correct"), "accuracy": share(answerable, "correct"),
        "n_with_evidence": len(with_evidence), "accuracy_with_evidence": share(with_evidence, "correct"),
        "n_unanswerable": len(unanswerable), "refused_correctly": count(unanswerable, "correct"),
        "outcomes": dict(Counter(r["outcome"] for r in answerable).most_common()),
        "correct_with_evidence_cited": sum(r["correct"] and r["cited_evidence"] for r in answerable),
        "hit_output_limit": count(rows, "hit_output_limit"),
        "by_question_type": {kind: {"n": len(rs), "correct": count(rs, "correct")} for kind, rs in sorted(by_type.items())},
    }


def count(rows: list[dict], field: str) -> int:
    return sum(row[field] for row in rows)


def share(rows: list[dict], field: str) -> float:
    return round(count(rows, field) / len(rows), 4) if rows else 0.0


def print_summary(summary: dict) -> None:
    print(f"ตอบถูก {summary['correct']}/{summary['n_answerable']} ({summary['accuracy']:.1%}) | "
          f"เฉพาะข้อที่หลักฐานครบ {summary['accuracy_with_evidence']:.1%} จาก {summary['n_with_evidence']} ข้อ | "
          f"บอกว่าไม่มีข้อมูลถูก {summary['refused_correctly']}/{summary['n_unanswerable']}")
    print("ผลของข้อที่มีคำตอบ:", summary["outcomes"])


if __name__ == "__main__":
    main()
