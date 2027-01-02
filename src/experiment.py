# รันคำถามทั้งชุด บันทึกผล แล้วให้คะแนนการค้นและคำตอบ
#
# ผลอยู่ใน experiments/{วิธีค้น}/{ชุด chunk}/{run_id}/
#   config.json              ตั้งค่าอะไรไว้
#   predictions.jsonl        ผลของแต่ละคำถาม
#   retrieval_scores.csv     คะแนนรายข้อ
#   retrieval_summary.json   คะแนนรวม
#   answer_summary.json      คะแนนคำตอบ (answer_scores.csv = รายข้อ)
#   resources.json           token เวลา RAM และ VRAM
#
# ไฟล์นี้อ่านแค่คำถาม ไม่ส่งเฉลยเข้าระบบ RAG (เฉลยใช้ตอนให้คะแนนเท่านั้น)
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation import answer_metrics, retrieval_metrics
from src.evaluation.resources import save_resources
from src.generation.context import cited_chunk_ids
from src.indexing.vector_store import HNSW
from src.rag_system import answer, load_rag


def run_experiment(cfg: dict, use_llm: bool, run_id: str | None = None,
                   experiment: str | None = None, overwrite: bool = False) -> Path:
    chunk_set = cfg["retrieval"]["chunk_set"]
    experiment = experiment or ("C" if chunk_set == "naive" else "lab01")
    if experiment == "C" and chunk_set != "naive":
        raise SystemExit("ชุด C ใช้ chunk_set naive เท่านั้น ถ้าใช้ชุดอื่นให้ระบุ --experiment")

    run_id = run_id or new_run_id(cfg, use_llm)
    folder = run_folder(cfg, run_id)
    if (folder / "predictions.jsonl").exists() and not overwrite:
        raise SystemExit(f"{folder} มีผลอยู่แล้ว ใช้ชื่ออื่น หรือใส่ --overwrite")

    questions = read_questions(cfg["data"]["questions"])
    rag = load_rag(cfg, use_llm)

    folder.mkdir(parents=True, exist_ok=True)
    save_run_config(folder, describe_run(rag, run_id, experiment))
    save_predictions(folder, rag, questions)
    save_resources(folder, cfg, use_llm)
    score_retrieval(folder, cfg)
    if use_llm:
        answer_metrics.print_summary(answer_metrics.score_run(folder))
    return folder


# ---------- เตรียมก่อนรัน ----------
def short_name(chunk_set: str) -> str:
    return chunk_set.removeprefix("table_aware_")


def new_run_id(cfg: dict, use_llm: bool) -> str:
    # เช่น dense_sentence_20270101_093000_123456_llm
    retrieval = cfg["retrieval"]
    time_now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = "_llm" if use_llm else ""
    return f"{retrieval['method']}_{short_name(retrieval['chunk_set'])}_{time_now}{suffix}"


def run_folder(cfg: dict, run_id: str) -> Path:
    retrieval = cfg["retrieval"]
    return Path(cfg["runs_dir"]) / retrieval["method"] / short_name(retrieval["chunk_set"]) / run_id


def read_questions(path: str) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    ids = {q["question_id"] for q in questions}
    if not questions or len(ids) != len(questions):
        raise ValueError(f"{path}: ไม่มีคำถาม หรือมี question_id ซ้ำ")
    return questions


# ---------- บันทึกผล (รูปแบบตาม schemas/run_config และ schemas/prediction) ----------
def describe_run(rag: dict, run_id: str, experiment: str) -> dict:
    # จดทุกค่าที่มีผลต่อคะแนน เพื่อให้รันซ้ำและเทียบกันได้
    cfg = rag["cfg"]
    retrieval, embedding, context = cfg["retrieval"], cfg["embedding"], cfg["context"]
    filter_ticker = bool(retrieval.get("filter_ticker"))
    filter_year = bool(retrieval.get("filter_year"))
    return {
        "run_id": run_id,
        "experiment": experiment,
        "chunk_set": retrieval["chunk_set"],
        "retriever": retrieval["method"],
        "embedding_model": embedding["model"],
        "top_k": retrieval["top_k"],
        "metadata_filter": filter_ticker or filter_year,
        "filter_ticker": filter_ticker,
        "filter_year": filter_year,
        "year_bonus": retrieval.get("year_bonus", 0),
        "company_bonus": retrieval.get("company_bonus", 0),
        "context_token_budget": context["max_evidence_tokens"],
        "budget_tokenizer": context["tokenizer"],
        "context_window": cfg["generation"].get("context_window"),
        "max_output_tokens": cfg["generation"].get("max_output_tokens"),
        "llm_model": cfg["generation"]["model"] if rag["use_llm"] else None,
        "benchmark_split": "all",
        "chunks_dataset_sha256": rag["chunks_sha"],
        "benchmark_sha256": hashlib.sha256(Path(cfg["data"]["questions"]).read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": f"embedding company_prefix={embedding['company_prefix']}",
        "company_prefix": embedding["company_prefix"],
        "context_header": context["header"],
        "collection": rag["collection"].name,
        "verified_chunk_count": rag["collection"].count(),
        "hnsw": HNSW,
        "query_device": str(rag["model"].device),
    }


def save_run_config(folder: Path, config: dict) -> None:
    text = json.dumps(config, ensure_ascii=False, indent=2)
    (folder / "config.json").write_text(text + "\n", encoding="utf-8")


def save_predictions(folder: Path, rag: dict, questions: list[dict]) -> None:
    # เขียนทีละข้อ ถ้าหยุดกลางทาง ข้อที่ทำไปแล้วยังอยู่
    failed = 0
    with (folder / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for number, question in enumerate(questions, start=1):
            prediction = to_prediction(question["question_id"], answer(rag, question["question"]))
            failed += "error" in prediction
            file.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            file.flush()
            if number % 50 == 0 or number == len(questions):
                print(f"[run] {number}/{len(questions)}")
    print(f"[run] เสร็จ ล้มเหลว {failed} ข้อ -> {folder}")


def to_prediction(question_id: str, result: dict) -> dict:
    # แปลงผลหนึ่งคำถามเป็นหนึ่งบรรทัดของ predictions.jsonl
    prediction = {
        "question_id": question_id,
        "ranked_chunks": [chunk["chunk_id"] for chunk in result["results"]],
        "scores": [round(chunk["score"], 6) for chunk in result["results"]],
        "context_chunks": [source["chunk_id"] for source in result["citations"].values()],
        "context_tokens": result["context_tokens"],
        "retrieval_ms": round(result["retrieval_ms"], 2),
    }
    if "answer" in result:
        prediction |= {
            "raw_answer": result["answer"],
            "cited_ids": cited_chunk_ids(result["answer"], result["citations"]),
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_ms": round(result["total_ms"], 2),
        }
    if "error" in result:
        prediction["error"] = result["error"]
    return prediction


def score_retrieval(folder: Path, cfg: dict) -> None:
    benchmark_folder = Path(cfg["data"]["questions"]).parent
    retrieval_metrics.main(["--run", str(folder), "--benchmark", str(benchmark_folder),
                            "--chunks", cfg["data"]["chunks"]])
