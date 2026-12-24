"""
pipeline.py
ประกอบ RAG ทั้งเส้น: chunk ของฮีโร่ -> ดัชนี -> ค้น -> context -> Qwen -> ไฟล์ผลให้ฮีโร่ให้คะแนน

ที่มา: retrieval/experiments/baseline/stage08_rag.py (เจ)

วิธีใช้
    python -m src.pipeline index                      # สร้างดัชนีตาม config (ทำครั้งเดียวต่อชุด)
    python -m src.pipeline ask "What was ...?"        # ถามหนึ่งข้อ
    python -m src.pipeline run --run-id dense_sentence # รันคำถามทั้งชุด -> experiments/{run_id}/
เพิ่ม --no-llm เพื่อค้นอย่างเดียว (ไม่ต้องมี Ollama) และ --chunk-set เพื่อเปลี่ยนชุด chunk

ไฟล์นี้อ่านแค่ questions.jsonl ไม่แตะเฉลย
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

from src.generation.context import build_context, cited_chunk_ids
from src.generation.llm import build_prompt, check_ollama, generate_answer
from src.indexing.embedder import encode_chunks, load_model
from src.indexing.loader import load_chunks
from src.indexing.vector_store import HNSW, build_index, file_sha256, is_current, open_client, open_index
from src.retrieval.dense import search


def dataset_identity(path: str, chunk_set: str) -> tuple[str, set[str]]:
    """อ่านครั้งเดียวเพื่อเทียบทั้ง hash และ ID กับดัชนี รวมถึงดัชนีที่สร้างไว้ก่อนหน้า"""
    digest = hashlib.sha256()
    ids = set()
    with open(path, "rb") as source:
        for line_no, line in enumerate(source, 1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["metadata"]["chunk_set"] != chunk_set:
                raise ValueError(f"{path}:{line_no} expected chunk_set={chunk_set}")
            if row["chunk_id"] in ids:
                raise ValueError(f"{path}:{line_no} duplicate chunk ID {row['chunk_id']}")
            ids.add(row["chunk_id"])
    if not ids:
        raise ValueError(f"Empty chunk dataset: {path}")
    return digest.hexdigest(), ids


def cmd_index(cfg: dict, chunk_set: str) -> None:
    path = cfg["data"]["chunks"].format(chunk_set=chunk_set)
    sha, ids = dataset_identity(path, chunk_set)
    model_name = cfg["embedding"]["model"]
    prefix = cfg["embedding"]["company_prefix"]
    client = open_client(cfg["index"]["path"])
    if is_current(client, chunk_set, sha, model_name, prefix, ids):
        print(f"[index] {chunk_set}: verified all {len(ids)} chunk IDs")
        return
    chunks = load_chunks(path)
    model = load_model(model_name, cfg["embedding"]["index_device"])
    embeddings = encode_chunks(chunks, model, cfg["embedding"]["batch_size"], prefix)
    if file_sha256(path) != sha:
        raise RuntimeError(f"Dataset changed during indexing: {path}")
    collection = build_index(client, chunk_set, chunks, embeddings, sha, model_name, prefix)
    print(f"[index] {collection.name}: verified {collection.count()}/{len(ids)} IDs, {embeddings.shape[1]} dimensions")


class Rag:
    """เปิดดัชนีและโมเดลครั้งเดียว แล้วตอบได้หลายคำถาม"""

    def __init__(self, cfg: dict, chunk_set: str, use_llm: bool):
        if cfg["retrieval"]["method"] != "dense":
            raise ValueError("This pipeline supports retrieval.method=dense only.")
        self.cfg, self.use_llm = cfg, use_llm
        if use_llm:
            check_ollama(cfg["generation"])
        path = cfg["data"]["chunks"].format(chunk_set=chunk_set)
        self.sha, ids = dataset_identity(path, chunk_set)
        model_name = cfg["embedding"]["model"]
        self.collection = open_index(open_client(cfg["index"]["path"]), chunk_set, self.sha, model_name,
                                     cfg["embedding"]["company_prefix"], ids)
        self.model = load_model(model_name, cfg["embedding"]["query_device"])
        search("warm up", self.model, self.collection, 1)  # ครั้งแรกช้ากว่าปกติ ไม่นับรวมในเวลาของคำถาม

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        results = search(question, self.model, self.collection, self.cfg["retrieval"]["top_k"])
        t1 = time.perf_counter()
        ctx = self.cfg["context"]
        context, citations, tokens = build_context(
            results, ctx["max_evidence_tokens"], ctx["tokenizer"], ctx.get("header", "company")
        )
        out = {"results": results, "citations": citations, "context_tokens": tokens,
               "prompt": build_prompt(question, context), "retrieval_ms": (t1 - t0) * 1000}
        if self.use_llm:
            try:
                out.update(generate_answer(out["prompt"], self.cfg["generation"]))
            except requests.RequestException as e:  # Ollama หลุดหรือหมดเวลา: เก็บผลค้นไว้ แล้วบันทึก error
                out["error"] = str(e)[:300]
            out["total_ms"] = (time.perf_counter() - t0) * 1000
        return out


def cmd_ask(cfg: dict, chunk_set: str, question: str, use_llm: bool) -> None:
    r = Rag(cfg, chunk_set, use_llm).answer(question)
    print("=== Question ===\n" + question)
    if "error" in r:
        raise SystemExit(f"เรียก Qwen ไม่สำเร็จ: {r['error']}")
    print("\n=== Answer ===\n" + r["answer"] if use_llm else "\n=== Prompt (ไม่ได้เรียก Qwen) ===\n" + r["prompt"])
    print("\n=== Available Sources ===\n" + json.dumps(r["citations"], indent=2, ensure_ascii=False))
    print(f"\n=== Debug ===\nRetrieved chunks: {len(r['results'])}\nSelected chunks: {len(r['citations'])}"
          f"\nContext tokens: {r['context_tokens']}")


def to_prediction(question_id: str, r: dict) -> dict:
    """แปลงผลเป็นหนึ่งบรรทัดของ predictions.jsonl ตาม schemas/prediction.schema.json"""
    p = {
        "question_id": question_id,
        "ranked_chunks": [x["chunk_id"] for x in r["results"]],
        "scores": [round(x["similarity"], 6) for x in r["results"]],
        "context_chunks": [c["chunk_id"] for c in r["citations"].values()],
        "context_tokens": r["context_tokens"],
        "retrieval_ms": round(r["retrieval_ms"], 2),
    }
    if "answer" in r:
        p |= {"raw_answer": r["answer"], "cited_ids": cited_chunk_ids(r["answer"], r["citations"]),
              "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "total_ms": round(r["total_ms"], 2)}
    if "error" in r:
        p["error"] = r["error"]
    return p


def cmd_run(cfg: dict, chunk_set: str, run_id: str, experiment: str, use_llm: bool, overwrite: bool) -> None:
    out = Path(cfg["runs_dir"]) / run_id
    if (out / "predictions.jsonl").exists() and not overwrite:
        raise SystemExit(f"{out} มีผลอยู่แล้ว ใช้ชื่ออื่น หรือใส่ --overwrite")
    if experiment == "C" and chunk_set != "naive":
        raise SystemExit("ชุด C ใช้ chunk_set naive เท่านั้น ถ้าใช้ชุดอื่นให้ระบุ --experiment")
    question_bytes = Path(cfg["data"]["questions"]).read_bytes()
    questions = [json.loads(line) for line in question_bytes.splitlines() if line.strip()]
    if not questions or len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Expected non-empty questions with unique IDs.")
    rag = Rag(cfg, chunk_set, use_llm)
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id, "experiment": experiment, "chunk_set": chunk_set,
        "retriever": cfg["retrieval"]["method"], "embedding_model": cfg["embedding"]["model"],
        "top_k": cfg["retrieval"]["top_k"], "metadata_filter": False, "filter_ticker": False, "filter_year": False,
        "context_token_budget": cfg["context"]["max_evidence_tokens"], "budget_tokenizer": cfg["context"]["tokenizer"],
        "llm_model": cfg["generation"]["model"] if use_llm else None, "benchmark_split": "all",
        "chunks_dataset_sha256": rag.sha, "benchmark_sha256": hashlib.sha256(question_bytes).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": f"embedding company_prefix={cfg['embedding']['company_prefix']}",
        "company_prefix": cfg["embedding"]["company_prefix"],
        "context_header": cfg["context"].get("header", "company"),
        "collection": rag.collection.name,
        "verified_chunk_count": rag.collection.count(),
        "hnsw": HNSW,
        "query_device": str(rag.model.device),
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failed = 0
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for i, q in enumerate(questions, start=1):
            p = to_prediction(q["question_id"], rag.answer(q["question"]))
            failed += "error" in p
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(questions):
                print(f"[run] {i}/{len(questions)}")
    print(f"[run] เสร็จ ล้มเหลว {failed} ข้อ -> {out}\nให้คะแนน: python -m src.evaluation.retrieval_metrics --run {out.as_posix()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="RAG: สร้างดัชนี / ถาม / รันคำถามทั้งชุด")
    ap.add_argument("--config", default="configs/rag.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("index", "ask", "run"):
        p = sub.add_parser(name)
        p.add_argument("--chunk-set", help="ค่าเริ่มต้นตาม data.default_chunk_set ใน config")
        if name != "index":
            p.add_argument("--no-llm", action="store_true", help="ค้นอย่างเดียว ไม่เรียก Qwen")
        if name == "ask":
            p.add_argument("question")
        if name == "run":
            p.add_argument("--run-id", required=True)
            p.add_argument("--experiment", help="ค่าเริ่มต้น C สำหรับ naive และ lab01 สำหรับ table-aware")
            p.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    chunk_set = a.chunk_set or cfg["data"]["default_chunk_set"]
    if a.cmd == "index":
        cmd_index(cfg, chunk_set)
    elif a.cmd == "ask":
        cmd_ask(cfg, chunk_set, a.question, not a.no_llm)
    else:
        experiment = a.experiment or ("C" if chunk_set == "naive" else "lab01")
        cmd_run(cfg, chunk_set, a.run_id, experiment, not a.no_llm, a.overwrite)


if __name__ == "__main__":
    main()
