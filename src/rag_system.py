"""
หัวใจของระบบ: คำถาม -> ค้นและเรียงใหม่ -> เลือก context -> ประกอบ prompt -> โมเดลตอบ

ใช้งาน
    rag = load_rag(cfg)              โหลดดัชนีและโมเดลครั้งเดียว
    result = answer(rag, "คำถาม")    ถามกี่ครั้งก็ได้
"""
import time

import requests

from src.generation.context import build_context
from src.generation.llm import build_prompt, check_ollama, generate_answer
from src.indexing.build import open_index
from src.indexing.embedder import load_model
from src.retrieval import get_retriever
from src.retrieval.boost import boost


def load_rag(cfg: dict, use_llm: bool = True) -> dict:
    """โหลดของที่ใช้ซ้ำทุกคำถาม แล้วคืนเป็น dict เพื่อส่งให้ฟังก์ชันอื่นใช้ต่อ"""
    get_retriever(cfg["retrieval"])  # หยุดก่อนโหลด ถ้าเลือกวิธีค้นที่ยังไม่มี
    if use_llm:
        check_ollama(cfg["generation"])

    collection, chunks_sha = open_index(cfg)
    if collection is None:
        name = cfg["retrieval"]["chunk_set"]
        raise SystemExit(f"ดัชนี '{name}' ยังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบัน ให้รัน: python rag.py index --chunk-set {name}")

    rag = {
        "cfg": cfg,                # ค่าตั้งจาก configs/rag.yaml
        "use_llm": use_llm,        # False = ค้นอย่างเดียว
        "collection": collection,  # ดัชนี ChromaDB
        "chunks_sha": chunks_sha,  # รหัสของไฟล์ chunk ใช้จดลงผลการทดลอง
        "model": load_model(cfg["embedding"]["model"], cfg["embedding"]["query_device"]),  # MiniLM
    }
    search(rag, "warm up")  # ครั้งแรกช้ากว่าปกติ จึงค้นทิ้งหนึ่งครั้งก่อนจับเวลาจริง
    return rag


def answer(rag: dict, question: str) -> dict:
    start = time.perf_counter()
    chunks = search(rag, question)                            # 1. ค้นชิ้นที่เกี่ยวข้อง
    chunks = apply_boost(rag, question, chunks)               #    ดันชิ้นที่ปี/บริษัทตรงขึ้นมา
    retrieval_ms = ms_since(start)
    context, citations, n_tokens = make_context(rag, chunks)  # 2. เลือกใส่จนเต็มงบ token
    prompt = build_prompt(question, context)                  # 3. ประกอบคำสั่ง

    result = {"results": chunks, "citations": citations, "context_tokens": n_tokens,
              "prompt": prompt, "retrieval_ms": retrieval_ms}
    if rag["use_llm"]:
        result |= ask_llm(rag, prompt)                        # 4. ให้โมเดลตอบ
        result["total_ms"] = ms_since(start)
    return result


def search(rag: dict, question: str) -> list[dict]:
    """คืน top_k ชิ้น เรียงจากใกล้คำถามที่สุด"""
    settings = rag["cfg"]["retrieval"]
    retriever = get_retriever(settings)
    return retriever(question, rag["model"], rag["collection"], settings["top_k"])


def apply_boost(rag: dict, question: str, chunks: list[dict]) -> list[dict]:
    """เรียงชิ้นเดิมใหม่ตามโบนัสใน config (0 ทั้งคู่ = อันดับเดิม)"""
    settings = rag["cfg"]["retrieval"]
    return boost(question, chunks, settings.get("year_bonus", 0), settings.get("company_bonus", 0))


def make_context(rag: dict, chunks: list[dict]):
    """คืน (ข้อความ context, ที่มาของแต่ละป้าย, จำนวน token)"""
    settings = rag["cfg"]["context"]
    return build_context(chunks, settings["max_evidence_tokens"], settings["tokenizer"], settings["header"])


def ask_llm(rag: dict, prompt: str) -> dict:
    """ถ้าเรียกโมเดลไม่สำเร็จ ให้คืนข้อความ error แทน เพื่อไม่ให้ผลค้นหายไปด้วย"""
    try:
        return generate_answer(prompt, rag["cfg"]["generation"])
    except requests.RequestException as error:
        return {"error": str(error)[:300]}


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000
