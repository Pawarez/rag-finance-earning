"""
เลือก chunk ใส่ context ตามอันดับจนเต็มงบ token และจำว่าป้าย [S1], [S2] คือ chunk ไหน
"""
import re
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HEADER_MODES = ("label", "company", "source")
SOURCE_FIELDS = ("ticker", "company", "doc_id", "fiscal_year", "page", "section", "statement_title", "unit", "source_url")


def build_context(results, max_tokens: int, tokenizer: str, header_mode: str = "company"):
    """คืน (ข้อความ context, ที่มาของแต่ละป้าย, จำนวน token) เจอชิ้นแรกที่เกินงบแล้วหยุดทันที"""
    if header_mode not in HEADER_MODES:
        raise ValueError(f"Unknown context header: {header_mode}")

    context, citations, used_tokens = "", {}, 0
    for result in results:
        label = f"S{len(citations) + 1}"
        section = f"{source_header(label, result, header_mode)}\n{result['text']}"
        longer_context = f"{context}\n\n{section}" if context else section
        n_tokens = count_tokens(longer_context, tokenizer)
        if n_tokens > max_tokens:
            break
        context, used_tokens = longer_context, n_tokens
        metadata = result.get("metadata") or {}
        citations[label] = {"chunk_id": result["chunk_id"], **{key: metadata.get(key) for key in SOURCE_FIELDS}}
    return context, citations, used_tokens


def source_header(label: str, result: dict, mode: str) -> str:
    """
    บรรทัดบอกที่มาเหนือแต่ละชิ้น
      label   -> [S1]
      company -> [S1] Apple Inc. (AAPL)
      source  -> [S1] Apple Inc. (AAPL) | 10-K report FY2024 | Table scale: USD millions
    """
    metadata = result.get("metadata") or {}
    header = f"[{label}]"
    if mode == "label" or already_has_header(result["text"], metadata):
        return header

    company, ticker = metadata.get("company"), metadata.get("ticker")
    if company:
        header += f" {company}"
    if ticker:
        header += f" ({ticker})" if company else f" {ticker}"
    if mode == "source":
        if metadata.get("fiscal_year"):  # ปีของเล่ม อาจไม่ใช่ปีของตัวเลขทุกตัวในชิ้น
            header += f" | 10-K report FY{metadata['fiscal_year']}"
        if metadata.get("block_type") == "table" and metadata.get("unit"):
            header += f" | Table scale: {metadata['unit']}"
    return header


def already_has_header(text: str, metadata: dict) -> bool:
    """ตารางแบบ table-aware มีบริษัท ปี และหน่วยอยู่บรรทัดแรกแล้ว ไม่ต้องเติมซ้ำ"""
    first_words = f"{metadata.get('company')} ({metadata.get('ticker')}) Form 10-K fiscal year "
    return metadata.get("block_type") == "table" and text.startswith(first_words)


def cited_chunk_ids(answer: str, citations: dict) -> list[str]:
    """แปลงป้ายในคำตอบ เช่น [S1] หรือ [S1, S2] เป็น chunk_id โดยข้ามป้ายที่ไม่มีจริง"""
    labels = []
    for inside_brackets in re.findall(r"\[([^\]]*)\]", answer):
        labels += re.findall(r"\bS\d+\b", inside_brackets)
    chunk_ids = [citations[label]["chunk_id"] for label in labels if label in citations]
    return list(dict.fromkeys(chunk_ids))  # ตัดตัวซ้ำ คงลำดับเดิม


def count_tokens(text: str, tokenizer: str) -> int:
    return len(load_tokenizer(tokenizer).encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=2)
def load_tokenizer(name: str) -> Tokenizer:
    """ใช้ไฟล์ในเครื่องก่อน ถ้าไม่มีค่อยโหลดจาก Hugging Face"""
    try:
        path = hf_hub_download(name, "tokenizer.json", local_files_only=True)
    except Exception:
        path = hf_hub_download(name, "tokenizer.json")
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer
