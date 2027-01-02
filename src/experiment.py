# รันคำถามทั้งชุด บันทึกผล แล้วให้คะแนนการค้นและคำตอบ
#
# ผลอยู่ใน experiments/{วิธีค้น}/{ชุด chunk}/{run_id}/
#   config.json              ตั้งค่าอะไรไว้
#   predictions.jsonl        ผลของแต่ละคำถาม
#   retrieval_scores.csv     คะแนนรายข้อ
#   retrieval_summary.json   คะแนนรวม
#   answer_summary.json      คะแนนคำตอบ (answer_scores.csv = รายข้อ)
#   resources.json           token เวลา RAM และ VRAM
#   memory.jsonl             RAM หลังตอบแต่ละข้อ และข้อไหนเพิ่งโหลดโมเดล
#
# ไฟล์นี้อ่านแค่คำถาม ไม่ส่งเฉลยเข้าระบบ RAG (เฉลยใช้ตอนให้คะแนนเท่านั้น)
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.evaluation import answer_metrics, retrieval_metrics
from src.evaluation.resources import free_ram_mb, llm_ram_mb, save_resources
from src.generation.context import cited_chunk_ids
from src.generation.llm import unload_model
from src.indexing.vector_store import HNSW
from src.rag_system import answer, load_rag

TUNE_LIST = Path("experiments/boost/sentence_b2048.json")  # รายชื่อข้อของชุดจูนและชุดวัดผล


def run_experiment(cfg: dict, use_llm: bool, run_id: str | None = None,
                   experiment: str | None = None, overwrite: bool = False,
                   resume: bool = False, subset: str = "all", limit: int | None = None) -> Path:
    chunk_set = cfg["retrieval"]["chunk_set"]
    experiment = experiment or ("C" if chunk_set == "naive" else "lab01")
    if experiment == "C" and chunk_set != "naive":
        raise SystemExit("ชุด C ใช้ chunk_set naive เท่านั้น ถ้าใช้ชุดอื่นให้ระบุ --experiment")

    run_id = run_id or new_run_id(cfg, use_llm)
    folder = run_folder(cfg, run_id)
    if (folder / "predictions.jsonl").exists() and not (overwrite or resume):
        raise SystemExit(f"{folder} มีผลอยู่แล้ว ใช้ชื่ออื่น หรือใส่ --resume (ทำต่อ) หรือ --overwrite (เขียนทับ)")
    if resume and not (folder / "predictions.jsonl").exists():
        raise SystemExit(f"{folder} ยังไม่มีผลให้ทำต่อ")

    all_questions = read_questions(cfg["data"]["questions"])
    questions = choose_questions(all_questions, subset, limit)
    rag = load_rag(cfg, use_llm)
    config = describe_run(rag, run_id, experiment) | {"question_subset": subset, "question_limit": limit}

    folder.mkdir(parents=True, exist_ok=True)
    if resume:
        check_same_config(folder, config)
        keep_finished(folder, use_llm)
    else:
        save_run_config(folder, config)
        for name in ("predictions.jsonl", "memory.jsonl"):
            (folder / name).unlink(missing_ok=True)
    save_predictions(folder, rag, questions)
    save_resources(folder, cfg, use_llm)
    if len(questions) == len(all_questions):
        score_retrieval(folder, cfg)
    else:  # ตัวให้คะแนนการค้นนับข้อที่ไม่ได้รันเป็น 0 คะแนนรวมจึงใช้ไม่ได้
        print("[run] รันแค่บางข้อ จึงข้ามการให้คะแนนการค้น")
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


def choose_questions(questions: list[dict], subset: str, limit: int | None) -> list[dict]:
    # subset "tune" = เฉพาะชุดจูน ส่วน limit = เอาแค่กี่ข้อแรก
    if subset == "tune":
        tune_ids = set(json.loads(TUNE_LIST.read_text(encoding="utf-8"))["tune_ids"])
        questions = [q for q in questions if q["question_id"] in tune_ids]
    return questions[:limit]


# ---------- ทำต่อจากรอบที่ค้าง ----------
def check_same_config(folder: Path, config: dict) -> None:
    # ถ้าค่าตั้งเปลี่ยน ผลครึ่งแรกกับครึ่งหลังจะเทียบกันไม่ได้
    old = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    new = json.loads(json.dumps(config))
    changed = [key for key in old.keys() | new.keys() if key != "created_at" and old.get(key) != new.get(key)]
    if changed:
        raise SystemExit(f"ทำต่อไม่ได้ เพราะค่าตั้งไม่ตรงกับรอบเดิม: {', '.join(sorted(changed))}")


def keep_finished(folder: Path, use_llm: bool) -> None:
    # เก็บเฉพาะข้อที่เสร็จ ข้อที่ error หรือเขียนไม่จบบรรทัดจะถูกรันใหม่
    path = folder / "predictions.jsonl"
    finished = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            prediction = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in prediction and ("raw_answer" in prediction or not use_llm):
            finished.append(line + "\n")
    temporary = folder / "predictions.tmp"
    temporary.write_text("".join(finished), encoding="utf-8", newline="\n")
    temporary.replace(path)


def finished_ids(folder: Path) -> set[str]:
    path = folder / "predictions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {json.loads(line)["question_id"] for line in lines}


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
        "unload_every": cfg["generation"].get("unload_every", 0),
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
    # เขียนทีละข้อ ถ้าหยุดกลางทาง ข้อที่ทำไปแล้วยังอยู่ และข้ามข้อที่เสร็จแล้ว
    done = finished_ids(folder)
    todo = [q for q in questions if q["question_id"] not in done]
    if done:
        print(f"[run] มีผลแล้ว {len(done)} ข้อ เหลืออีก {len(todo)} ข้อ")

    unload_every = rag["cfg"]["generation"].get("unload_every", 0)
    failed = 0
    first_after_load = True
    for number, question in enumerate(todo):
        if rag["use_llm"] and (number == 0 or (unload_every and number % unload_every == 0)):
            free_model_memory(rag, number)
            first_after_load = True
        prediction = to_prediction(question["question_id"], answer(rag, question["question"]))
        append_line(folder / "predictions.jsonl", prediction)
        if rag["use_llm"]:
            append_line(folder / "memory.jsonl", {
                "question_id": question["question_id"], "first_after_load": first_after_load,
                "llm_ram_mb": llm_ram_mb(), "free_ram_mb": free_ram_mb()})
        first_after_load = "error" in prediction  # ถ้าโมเดลล้ม ข้อถัดไปต้องโหลดใหม่
        if "error" in prediction:
            failed += 1
            print(f"[run] ข้อ {question['question_id']} ล้มเหลว: {prediction['error']}", flush=True)
        if (number + 1) % 25 == 0 or number + 1 == len(todo):
            print(f"[run] {number + 1}/{len(todo)} ล้มเหลว {failed}", flush=True)
    print(f"[run] เสร็จ ล้มเหลว {failed} ข้อ -> {folder}")
    if failed:
        print("[run] ใส่ --resume กับ --run-id เดิม เพื่อรันเฉพาะข้อที่ล้มเหลวใหม่")


def free_model_memory(rag: dict, number: int) -> None:
    # ปล่อยโมเดล แล้วพิมพ์ RAM ก่อนและหลัง ให้เห็นว่าคืนจริง
    before = (llm_ram_mb(), free_ram_mb())
    unload_model(rag["cfg"]["generation"])
    after = (llm_ram_mb(), free_ram_mb())
    print(f"[ram] หลังข้อ {number} | โมเดลใช้ {before[0]} -> {after[0]} MB | เครื่องเหลือ {before[1]} -> {after[1]} MB", flush=True)


def append_line(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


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
