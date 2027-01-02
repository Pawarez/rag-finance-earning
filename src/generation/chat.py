"""ถามตอบผ่าน RAG ใน Terminal โดยเก็บคำถามล่าสุดไว้เฉพาะในหน่วยความจำ"""
import re

import requests

from src.rag_system import answer

from .context import cited_chunk_ids
from .llm import generate_answer


def standalone_question(question: str, previous: str, cfg: dict) -> str:
    """ขยายคำถามต่อเนื่องก่อนค้น โดยไม่ใช้คำตอบเก่าเป็นหลักฐาน"""
    if not previous or not re.match(r"(?i)^(?:(?:how about|what about|and)\b|แล้ว)", question):
        return question
    prompt = (
        "Rewrite the follow-up as one standalone financial question. "
        "Keep the previous metric, company and fiscal year unless the follow-up replaces them. "
        "Output only the rewritten question, without answering it.\n"
        f"Previous question: {previous}\nFollow-up: {question}\nStandalone question:"
    )
    return generate_answer(prompt, cfg)["answer"].strip() or question


def chat(rag: dict) -> None:
    print("ถาม Qwen ผ่าน RAG ได้เลย  |  /reset เริ่มเรื่องใหม่  |  exit ออก")
    previous = ""
    while True:
        question = input("\nYou> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "/exit", "/quit"}:
            return
        if question.lower() == "/reset":
            previous = ""
            print("ล้างคำถามก่อนหน้าแล้ว")
            continue
        try:
            query = standalone_question(question, previous, rag["cfg"]["generation"])
            if query != question:
                print(f"ค้นหา> {query}")
            result = answer(rag, query)
        except (ValueError, requests.RequestException) as exc:
            print(f"ถามไม่สำเร็จ ลองอีกครั้งได้ครับ ({exc})")
            continue
        if "error" in result:
            print(f"เรียก Qwen ไม่สำเร็จ ({result['error']})")
            continue
        previous = query
        print(f"Qwen> {result['answer']}")
        citations = result["citations"]
        cited = cited_chunk_ids(result["answer"], citations)
        for label, source in citations.items():
            if source["chunk_id"] in cited:
                print(f"  [{label}] {source['chunk_id']}")
