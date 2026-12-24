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

SOURCE_FIELDS = ("ticker", "company", "doc_id", "fiscal_year", "page", "section", "statement_title", "unit", "source_url")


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


def source_header(label: str, metadata: dict, mode: str) -> str:
    header = f"[{label}]"
    if mode == "label":
        return header
    company, ticker = metadata.get("company"), metadata.get("ticker")
    if company:
        header += f" {company}"
    if ticker:
        header += f" ({ticker})" if company else f" {ticker}"
    # ปีของเล่มอาจต่างจากปีในแต่ละคอลัมน์ ส่วนหน่วยใช้เฉพาะตารางที่ระบุไว้
    if mode == "source":
        if metadata.get("fiscal_year"):
            header += f" | 10-K report FY{metadata['fiscal_year']}"
        if metadata.get("block_type") == "table" and metadata.get("unit"):
            header += f" | Table scale: {metadata['unit']}"
    return header


def build_context(results, max_tokens: int, tokenizer: str, header_mode: str = "company"):
    """รวมป้ายแหล่งที่มาและตัวคั่นในงบ แล้วหยุดที่ชิ้นแรกที่ใส่ไม่ได้"""
    if header_mode not in {"label", "company", "source"}:
        raise ValueError(f"Unknown context header: {header_mode}")
    citations, context, used = {}, "", 0
    for result in results:
        label = f"S{len(citations) + 1}"
        metadata = result.get("metadata") or {}
        # Table-aware มีชื่อบริษัท ปี และหน่วยในหัวตารางอยู่แล้ว
        company = metadata.get("company")
        ticker = metadata.get("ticker")
        table_prefix = f"{company} ({ticker}) Form 10-K fiscal year "
        has_header = metadata.get("block_type") == "table" and result["text"].startswith(table_prefix)
        header = source_header(label, metadata, "label" if has_header else header_mode)
        section = f"{header}\n{result['text']}"
        candidate = f"{context}\n\n{section}" if context else section
        tokens = count_tokens(candidate, tokenizer)
        if tokens > max_tokens:
            break
        context, used = candidate, tokens
        citations[label] = {"chunk_id": result["chunk_id"], **{k: metadata.get(k) for k in SOURCE_FIELDS}}
    return context, citations, used


def cited_chunk_ids(answer: str, citations: dict) -> list[str]:
    """แปลงป้ายในคำตอบ เช่น [S1] หรือ [S1, S2] เป็น chunk_id (ป้ายที่ไม่มีจริงถูกข้าม)"""
    labels = [x for group in re.findall(r"\[([^\]]*)\]", answer) for x in re.findall(r"\bS\d+\b", group)]
    return list(dict.fromkeys(citations[x]["chunk_id"] for x in labels if x in citations))
