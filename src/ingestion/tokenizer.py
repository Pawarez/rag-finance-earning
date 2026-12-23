"""
tokenizer.py
นับ token ด้วย tokenizer ตัวเดียวกับโมเดล embedding (all-MiniLM-L6-v2)
ใช้ไลบรารี `tokenizers` โดยตรง จึงไม่ต้อง import torch (เร็วและเบากว่า)
"""
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    """โหลด tokenizer.json ของ MiniLM (โหลดจาก Hugging Face ครั้งแรก แล้วใช้ cache)"""
    try:  # ใช้ไฟล์ใน cache ก่อน ไม่ต้องต่อเน็ตทุกครั้ง
        path = hf_hub_download(EMBED_MODEL, "tokenizer.json", local_files_only=True)
    except Exception:
        path = hf_hub_download(EMBED_MODEL, "tokenizer.json")
    tok = Tokenizer.from_file(path)
    # ไฟล์ต้นฉบับตั้ง padding/truncation ไว้ที่ 128 ต้องปิด ไม่งั้นนับ token ผิด
    tok.no_padding()
    tok.no_truncation()
    return tok


def count_tokens(text: str) -> int:
    """จำนวน token ที่โมเดลจะเห็นจริง (รวม [CLS] และ [SEP])"""
    return len(get_tokenizer().encode(text).ids)


def count_tokens_batch(texts: list[str]) -> list[int]:
    """นับหลายข้อความพร้อมกัน (เร็วกว่าเรียกทีละข้อความ)"""
    return [len(e.ids) for e in get_tokenizer().encode_batch(texts)]


def content_tokens(text: str) -> int:
    """จำนวน token ของเนื้อหาอย่างเดียว (ไม่รวม [CLS]/[SEP]) ใช้ตอนรวมหลายบรรทัด"""
    return len(get_tokenizer().encode(text, add_special_tokens=False).ids)


def token_offsets(text: str) -> list[tuple[int, int]]:
    """ตำแหน่งตัวอักษร (start, end) ของแต่ละ token ใช้ตัดข้อความเดิมตามช่วง token"""
    return get_tokenizer().encode(text, add_special_tokens=False).offsets
