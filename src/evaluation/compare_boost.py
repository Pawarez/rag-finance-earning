# หาค่าโบนัสของ metadata boosting แล้ววัดผลเทียบ 4 แบบ (ไม่เรียก LLM)
#
#     python -m src.evaluation.compare_boost
#
#   1. แบ่งคำถามที่มีคำตอบเป็นชุดจูนกับชุดวัดผล อย่างละครึ่ง
#   2. ค้น 50 ชิ้นต่อข้อครั้งเดียว แล้วลองโบนัสทุกค่ากับชิ้นเดิม
#   3. เลือกโบนัสจากชุดจูนเท่านั้น
#   4. รายงานคะแนนของชุดวัดผล
#
# เฉลยใช้ตอนให้คะแนนเท่านั้น ไม่ได้ส่งเข้าระบบค้น
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from src.config import load_config
from src.evaluation.retrieval_metrics import evaluate, load_jsonl
from src.rag_system import apply_boost, load_rag, make_context, ms_since, search

BONUSES = (0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)
TUNE_METRIC = "recall@budget"  # หลักฐานที่ LLM ได้อ่านจริง
METRICS = ("recall@3", "recall@5", "recall@10", "recall@budget")
SEED = 0
FOLDER = Path("experiments/boost")


def main() -> None:
    rag = load_rag(load_config("configs/rag.yaml", "sentence"), use_llm=False)
    gold = [g for g in load_jsonl("data/benchmark/gold.jsonl") if g["answerable"]]
    questions = {q["question_id"]: q["question"] for q in load_jsonl("data/benchmark/questions.jsonl")}
    tune_ids, test_ids = split_questions(gold)

    found = {g["question_id"]: search(rag, questions[g["question_id"]]) for g in gold}
    contexts = {}  # จำ context ของลำดับที่เคยประกอบแล้ว เพราะโบนัสหลายคู่ให้ลำดับเดียวกัน
    scores = {(year, company): score_all(rag, gold, questions, found, contexts, year, company)
              for year in BONUSES for company in BONUSES}

    chosen = {
        "ไม่ boost": (0, 0),
        "บริษัท": pick_best(scores, tune_ids, [(0, company) for company in BONUSES]),
        "ปี": pick_best(scores, tune_ids, [(year, 0) for year in BONUSES]),
        "ทั้งคู่": pick_best(scores, tune_ids, list(scores)),
    }
    speed = measure_speed(rag, [questions[q] for q in test_ids], chosen)
    report = {
        "seed": SEED, "tune_metric": TUNE_METRIC, "bonuses": BONUSES,
        "tune_ids": tune_ids, "test_ids": test_ids,
        "methods": {name: describe(scores, bonus, tune_ids, test_ids) | speed[name] for name, bonus in chosen.items()},
        "tune_grid": [{"year_bonus": y, "company_bonus": c, TUNE_METRIC: average(scores[y, c], tune_ids, TUNE_METRIC)}
                      for y, c in scores],
    }
    # ชื่อไฟล์บอกงบ token เพื่อไม่ให้ผลของงบหนึ่งเขียนทับอีกงบ
    output = FOLDER / f"sentence_b{rag['cfg']['context']['max_evidence_tokens']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nบันทึกที่ {output}")


def split_questions(gold: list[dict]) -> tuple[list[str], list[str]]:
    # แบ่งครึ่งภายในแต่ละประเภทคำถาม เพื่อให้สองชุดยากง่ายใกล้กัน
    by_type = defaultdict(list)
    for g in gold:
        by_type[g["question_type"]].append(g["question_id"])
    shuffle = random.Random(SEED).shuffle
    tune_ids, test_ids = [], []
    for _, ids in sorted(by_type.items()):
        shuffle(ids)
        half = len(ids) // 2
        tune_ids += ids[:half]
        test_ids += ids[half:]
    return sorted(tune_ids), sorted(test_ids)


def score_all(rag, gold, questions, found, contexts, year_bonus, company_bonus) -> dict:
    # คืน {question_id: คะแนนของข้อนั้น} ของโบนัสหนึ่งคู่ ใช้สูตรเดียวกับ retrieval_metrics
    set_bonus(rag, year_bonus, company_bonus)
    predictions = []
    for question_id, chunks in found.items():
        chunks = apply_boost(rag, questions[question_id], chunks)
        order = tuple(c["chunk_id"] for c in chunks)
        if order not in contexts:
            contexts[order] = make_context(rag, chunks)
        _, citations, n_tokens = contexts[order]
        predictions.append({"question_id": question_id, "ranked_chunks": list(order),
                            "context_chunks": [c["chunk_id"] for c in citations.values()], "context_tokens": n_tokens})
    rows, _ = evaluate(predictions, gold, load_jsonl("data/benchmark/evidence_map.jsonl"),
                       load_jsonl("data/benchmark/evidence.jsonl"), rag["cfg"]["retrieval"]["chunk_set"],
                       ks=(3, 5, 10), budget=True, token_budget=rag["cfg"]["context"]["max_evidence_tokens"])
    return {row["question_id"]: row for row in rows}


def set_bonus(rag: dict, year_bonus: float, company_bonus: float) -> None:
    rag["cfg"]["retrieval"] |= {"year_bonus": year_bonus, "company_bonus": company_bonus}


def average(rows: dict, ids: list[str], metric: str) -> float:
    return mean(rows[question_id][metric] for question_id in ids)


def pick_best(scores: dict, tune_ids: list[str], candidates: list[tuple]) -> tuple:
    # คู่โบนัสที่คะแนนชุดจูนสูงสุด ถ้าเท่ากันเอาโบนัสรวมน้อยกว่า
    return max(candidates, key=lambda bonus: (round(average(scores[bonus], tune_ids, TUNE_METRIC), 9), -sum(bonus)))


def describe(scores: dict, bonus: tuple, tune_ids: list[str], test_ids: list[str]) -> dict:
    # คะแนนของวิธีหนึ่ง และจำนวนข้อในชุดวัดผลที่ดีขึ้นหรือแย่ลงเทียบกับไม่ boost
    change = [scores[bonus][q][TUNE_METRIC] - scores[0, 0][q][TUNE_METRIC] for q in test_ids]
    return {"year_bonus": bonus[0], "company_bonus": bonus[1],
            "tune": {metric: average(scores[bonus], tune_ids, metric) for metric in METRICS},
            "test": {metric: average(scores[bonus], test_ids, metric) for metric in METRICS},
            "test_better": sum(c > 0 for c in change), "test_worse": sum(c < 0 for c in change)}


def measure_speed(rag: dict, questions: list[str], chosen: dict) -> dict:
    # จับเวลาค้น + boost ใหม่จริงทุกวิธี สลับวิธีไปทีละคำถามเพื่อให้เจอสภาพเครื่องเดียวกัน
    total, boost_only = defaultdict(list), defaultdict(list)
    for question in questions:
        for name, bonus in chosen.items():
            set_bonus(rag, *bonus)
            start = time.perf_counter()
            chunks = search(rag, question)
            boost_start = time.perf_counter()
            apply_boost(rag, question, chunks)
            boost_only[name].append(ms_since(boost_start))
            total[name].append(ms_since(start))
    return {name: {"search_ms_median": median(total[name]), "boost_ms_median": median(boost_only[name])} for name in chosen}


def print_report(report: dict) -> None:
    print(f"ชุดจูน {len(report['tune_ids'])} ข้อ | ชุดวัดผล {len(report['test_ids'])} ข้อ")
    for part in ("tune", "test"):
        print(f"\n[{part}] " + " | ".join(METRICS))
        for name, m in report["methods"].items():
            print(f"  {name} (ปี {m['year_bonus']}, บริษัท {m['company_bonus']}): "
                  + " | ".join(f"{m[part][metric]:.1%}" for metric in METRICS))
    print("\nชุดวัดผล เทียบกับไม่ boost")
    for name, m in report["methods"].items():
        print(f"  {name}: ดีขึ้น {m['test_better']} แย่ลง {m['test_worse']} ข้อ | "
              f"ค้น {m['search_ms_median']:.1f} ms (เฉพาะ boost {m['boost_ms_median']:.2f} ms)")


if __name__ == "__main__":
    main()
