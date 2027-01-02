# เทียบโมเดลโดยส่งหลักฐานจริงให้เลย ไม่ผ่านการค้น จึงเห็นความสามารถของตัวโมเดลล้วน ๆ
#
#     python -m src.evaluation.compare_models --models qwen3.5:2b-q4_K_M qwen3.5:4b-q4_K_M
#
# ใช้ 30 ข้อจากชุดจูน กระจายทุกประเภท ทุกโมเดลได้ prompt เดียวกัน
# ผลอยู่ใน experiments/models/evidence_only/
import argparse
import json
import random
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from src.config import load_config
from src.evaluation.answer_metrics import BENCHMARK, load_jsonl, score_question
from src.evaluation.resources import llm_ram_mb, ollama_memory
from src.experiment import TUNE_LIST, append_line
from src.generation.context import build_context, cited_chunk_ids
from src.generation.llm import build_prompt, check_ollama, generate_answer, unload_model

FOLDER = Path("experiments/models/evidence_only")
SEED = 0
N_LOOKUP, N_OTHER = 6, 4  # lookup 6 ข้อ + อีก 6 ประเภท ประเภทละ 4 ข้อ = 30
SKILLS = {"lookup": "read", "multi_year": "read", "cross_company": "compare"}  # ประเภทที่เหลือต้องคำนวณ
# ถ้าตัวเลขเดียวกันอยู่หลายตาราง ให้หยิบจากงบหลักก่อน
STATEMENT_ORDER = ("income_statement", "balance_sheet", "cash_flow", "comprehensive_income", "equity", "other")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="เทียบโมเดลโดยส่งหลักฐานจริงให้เลย")
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args(argv)

    cfg = load_config("configs/rag.yaml")
    for model in args.models:
        check_ollama(cfg["generation"] | {"model": model})
    tasks = make_tasks(cfg)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        report = run_model(model, tasks, cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


# ---------- เตรียมคำถามและหลักฐาน ----------
def make_tasks(cfg: dict) -> list[dict]:
    chunk_set = cfg["retrieval"]["chunk_set"]
    evidence_map = {m["evidence_id"]: m["chunk_ids"] for m in load_jsonl(BENCHMARK / "evidence_map.jsonl")
                    if m["chunk_set"] == chunk_set}
    source_doc = {e["evidence_id"]: e["source_doc_id"] for e in load_jsonl(BENCHMARK / "evidence.jsonl")}
    chunks = {c["chunk_id"]: c for c in load_jsonl(Path(cfg["data"]["chunks"]))}
    questions = {q["question_id"]: q["question"] for q in load_jsonl(BENCHMARK / "questions.jsonl")}
    tune_ids = set(json.loads(TUNE_LIST.read_text(encoding="utf-8"))["tune_ids"])

    tasks = []
    for gold in pick_questions([g for g in load_jsonl(BENCHMARK / "gold.jsonl") if g["question_id"] in tune_ids]):
        picked = [pick_chunk([chunks[i] for i in evidence_map[e]], source_doc[e]) for e in gold["evidence_ids"]]
        picked = list({chunk["chunk_id"]: chunk for chunk in picked}.values())  # ตัวเลขสองตัวอาจอยู่ชิ้นเดียวกัน
        settings = cfg["context"]
        context, citations, n_tokens = build_context(picked, settings["max_evidence_tokens"],
                                                     settings["tokenizer"], settings["header"])
        if len(citations) != len(picked):
            raise ValueError(f"{gold['question_id']}: หลักฐานใส่ในงบ token ไม่ครบ")
        tasks.append({"gold": gold, "evidence": {e: set(evidence_map[e]) for e in gold["evidence_ids"]},
                      "citations": citations, "context_tokens": n_tokens,
                      "prompt": build_prompt(questions[gold["question_id"]], context)})
    return tasks


def pick_questions(golds: list[dict]) -> list[dict]:
    # สุ่มแบบกำหนด seed ให้ครบทุกประเภท รันกี่ครั้งก็ได้ข้อเดิม
    by_type = defaultdict(list)
    for gold in sorted(golds, key=lambda g: g["question_id"]):
        by_type[gold["question_type"]].append(gold)
    rng = random.Random(SEED)
    picked = []
    for question_type in sorted(by_type):
        picked += rng.sample(by_type[question_type], N_LOOKUP if question_type == "lookup" else N_OTHER)
    return picked


def pick_chunk(candidates: list[dict], source_doc: str) -> dict:
    # เลือก 1 ชิ้น: เล่มของปีนั้นก่อน แล้วงบหลักก่อนหมายเหตุ
    def order(chunk):
        statement = chunk["metadata"].get("statement")
        rank = STATEMENT_ORDER.index(statement) if statement in STATEMENT_ORDER else len(STATEMENT_ORDER)
        return chunk["metadata"]["doc_id"] != source_doc, rank, chunk["chunk_id"]
    return min(candidates, key=order)


# ---------- รันหนึ่งโมเดล ----------
def run_model(model: str, tasks: list[dict], cfg: dict) -> dict:
    settings = cfg["generation"] | {"model": model}
    path = FOLDER / (model.replace(":", "_").replace("/", "_") + ".jsonl")
    path.unlink(missing_ok=True)
    unload_model(settings)
    wait_for_free_gpu()
    vram_before = gpu_memory_mb()

    rows = []
    for number, task in enumerate(tasks):
        if number and number % settings["unload_every"] == 0:
            unload_model(settings)
            wait_for_free_gpu()
        start = time.perf_counter()
        result = generate_answer(task["prompt"], settings)  # ถ้าล้มเหลวให้หยุดเลย ไม่นับเป็นตอบผิด
        total_ms = round((time.perf_counter() - start) * 1000, 1)
        row = score_answer(task, result, settings["max_output_tokens"])
        row |= {"first_after_load": number % settings["unload_every"] == 0, "total_ms": total_ms,
                "gpu_used_mb": gpu_memory_mb(), "llm_ram_mb": llm_ram_mb()} | ollama_memory(settings)
        append_line(path, row)
        rows.append(row)
    unload_model(settings)

    report = summarize(model, rows, vram_before, settings["context_window"])
    path.with_suffix(".summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def score_answer(task: dict, result: dict, output_limit: int) -> dict:
    prediction = {"raw_answer": result["answer"], "output_tokens": result["output_tokens"],
                  "context_chunks": [c["chunk_id"] for c in task["citations"].values()],
                  "cited_ids": cited_chunk_ids(result["answer"], task["citations"])}
    row = score_question(task["gold"], prediction, task["evidence"], output_limit)
    return row | prediction | {"input_tokens": result["input_tokens"], "context_tokens": task["context_tokens"],
                               "expected_answer": task["gold"]["expected_answer"]}


def summarize(model: str, rows: list[dict], vram_before: int | None, context_window: int) -> dict:
    timed = [r["total_ms"] for r in rows if not r["first_after_load"]]  # ไม่นับข้อที่รวมเวลาโหลดโมเดล
    outcomes = Counter(row["outcome"] for row in rows)
    return {
        "model": model, "n_questions": len(rows), "correct": sum(r["correct"] for r in rows),
        "correct_by_skill": count_correct(rows, lambda r: SKILLS.get(r["question_type"], "calculate")),
        "correct_by_type": count_correct(rows, lambda r: r["question_type"]),
        "outcomes": dict(outcomes),
        "context_window": context_window, "mean_ms": round(mean(timed)), "median_ms": round(median(timed)), "max_ms": round(max(timed)),
        "mean_output_tokens": round(mean(r["output_tokens"] for r in rows)),
        "gpu_used_before_mb": vram_before, "gpu_used_peak_mb": max(r["gpu_used_mb"] or 0 for r in rows),
        "llm_ram_peak_mb": max(r["llm_ram_mb"] or 0 for r in rows),
        # total มากกว่า vram = บางส่วนของโมเดลล้นไปอยู่ฝั่ง CPU
        "llm_vram_mb": max(r["llm_vram_mb"] or 0 for r in rows), "llm_total_mb": max(r["llm_total_mb"] or 0 for r in rows),
        "n_on_cpu_partly": sum((r["llm_total_mb"] or 0) > (r["llm_vram_mb"] or 0) for r in rows),
    }


def count_correct(rows: list[dict], group_of) -> dict:
    # เช่น {"read": "9/10", "calculate": "10/16"}
    groups = defaultdict(list)
    for row in rows:
        groups[group_of(row)].append(row["correct"])
    return {name: f"{sum(results)}/{len(results)}" for name, results in groups.items()}


def wait_for_free_gpu(wait_seconds: int = 30) -> None:
    # หลัง unload VRAM จะคืนช้ากว่าที่ Ollama บอก ถ้าโหลดต่อทันที Ollama อาจคิดว่าที่ไม่พอแล้วย้ายงานไป CPU
    lowest = gpu_memory_mb()
    steady = 0
    for _ in range(wait_seconds):
        if lowest is None or steady >= 3:  # ไม่ลดลงอีก 3 วินาทีติดกัน = คืนหมดแล้ว
            return
        time.sleep(1)
        now = gpu_memory_mb()
        steady = steady + 1 if now >= lowest - 20 else 0
        lowest = min(lowest, now)


def gpu_memory_mb() -> int | None:
    # VRAM ที่ใช้อยู่ทั้งเครื่อง (รวมโปรแกรมอื่น)
    try:
        command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()[0])
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
