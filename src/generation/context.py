"""
context.py
เลือก chunk ใส่ context ตามอันดับจนเต็มงบ token และจำว่า [S1], [S2] คือ chunk ไหน

ที่มา: retrieval/experiments/baseline/stage07_context.py (เจ) กติกาเติมเหมือนเดิม: เกินงบเมื่อไรหยุดทันที
ต่างจากเดิม
  - นับ token ด้วย tokenizer ของ Qwen แทนการประมาณ ตัวอักษร / 4
  - แหล่งอ้างอิงใช้ชื่อ field ของฮีโร่ (page แทน page_pdf) และเพิ่มชื่องบกับลิงก์ SEC
"""
import re
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

SOURCE_FIELDS = ("ticker", "doc_id", "fiscal_year", "page", "section", "statement_title", "source_url")


@lru_cache(maxsize=2)
def load_tokenizer(repo: str) -> Tokenizer:
    """โหลด tokenizer.json (ครั้งแรกจาก Hugging Face ครั้งต่อไปใช้ cache)"""
    try:
        path = hf_hub_download(repo, "tokenizer.json", local_files_only=True)
    except Exception:
        path = hf_hub_download(repo, "tokenizer.json")
    tok = Tokenizer.from_file(path)
    tok.no_padding()
    tok.no_truncation()
    return tok


def count_tokens(text: str, repo: str) -> int:
    return len(load_tokenizer(repo).encode(text, add_special_tokens=False).ids)


def build_context(results, max_tokens: int, tokenizer: str):
    """คืน (context, citations, จำนวน token) โดยนับรวมป้าย [S1] และบรรทัดคั่นด้วย"""
    sections, citations, context, used = [], {}, "", 0
    for result in results:
        label = f"S{len(sections) + 1}"
        section = f"[{label}]\n{result['text']}"
        candidate = "\n\n".join(sections + [section])
        tokens = count_tokens(candidate, tokenizer)
        if tokens > max_tokens:
            break
        sections.append(section)
        context, used = candidate, tokens
        metadata = result.get("metadata", {})
        citations[label] = {"chunk_id": result["chunk_id"], **{k: metadata.get(k) for k in SOURCE_FIELDS}}
    return context, citations, used


def cited_chunk_ids(answer: str, citations: dict) -> list[str]:
    """แปลงป้ายในคำตอบ เช่น [S1] หรือ [S1, S2] เป็น chunk_id (ป้ายที่ไม่มีจริงถูกข้าม)"""
    labels = [x for group in re.findall(r"\[([^\]]*)\]", answer) for x in re.findall(r"\bS\d+\b", group)]
    return list(dict.fromkeys(citations[x]["chunk_id"] for x in labels if x in citations))
