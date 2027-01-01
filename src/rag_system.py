"""
หัวใจของระบบ: คำถาม -> ค้น -> เลือก context -> ประกอบ prompt -> โมเดลตอบ
"""
import time

import requests

from src.generation.context import build_context
from src.generation.llm import build_prompt, check_ollama, generate_answer
from src.indexing.build import open_index
from src.indexing.embedder import load_model
from src.retrieval import get_retriever


class RagSystem:
    """โหลดดัชนีและโมเดลครั้งเดียว แล้วใช้ตอบได้หลายคำถาม"""

    def __init__(self, cfg: dict, use_llm: bool = True):
        self.cfg = cfg
        self.use_llm = use_llm
        self.retriever = get_retriever(cfg["retrieval"])
        if use_llm:
            check_ollama(cfg["generation"])

        self.collection, self.chunks_sha = open_index(cfg)
        if self.collection is None:
            name = cfg["retrieval"]["chunk_set"]
            raise SystemExit(f"ดัชนี '{name}' ยังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบัน ให้รัน: python rag.py index --chunk-set {name}")

        self.model = load_model(cfg["embedding"]["model"], cfg["embedding"]["query_device"])
        self.search("warm up")  # ครั้งแรกช้ากว่าปกติ จึงค้นทิ้งหนึ่งครั้งก่อนจับเวลาจริง

    def answer(self, question: str) -> dict:
        start = time.perf_counter()
        chunks = self.search(question)                             # 1. ค้นชิ้นที่เกี่ยวข้อง
        retrieval_ms = ms_since(start)
        context, citations, n_tokens = self.make_context(chunks)   # 2. เลือกใส่จนเต็มงบ token
        prompt = build_prompt(question, context)                   # 3. ประกอบคำสั่ง

        result = {"results": chunks, "citations": citations, "context_tokens": n_tokens,
                  "prompt": prompt, "retrieval_ms": retrieval_ms}
        if self.use_llm:
            result |= self.ask_llm(prompt)                         # 4. ให้โมเดลตอบ
            result["total_ms"] = ms_since(start)
        return result

    def search(self, question: str) -> list[dict]:
        return self.retriever(question, self.model, self.collection, self.cfg["retrieval"]["top_k"])

    def make_context(self, chunks: list[dict]):
        settings = self.cfg["context"]
        return build_context(chunks, settings["max_evidence_tokens"], settings["tokenizer"], settings["header"])

    def ask_llm(self, prompt: str) -> dict:
        """ถ้าเรียกโมเดลไม่สำเร็จ ให้คืนข้อความ error แทน เพื่อไม่ให้ผลค้นหายไปด้วย"""
        try:
            return generate_answer(prompt, self.cfg["generation"])
        except requests.RequestException as error:
            return {"error": str(error)[:300]}


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000
