"""อ่าน configs/rag.yaml แล้วเติมชื่อชุด chunk ให้พร้อมใช้"""
from pathlib import Path

import yaml

from src.ingestion.chunker import TABLE_FORMATS

PLAIN_TEXT_NAMES = ("plain", "plain_text", "plain-text", "plain text")


def load_config(path: str, chunk_set: str | None = None) -> dict:
    """ถ้าไม่ระบุ chunk_set ให้ใช้ค่าใน config"""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name = full_chunk_set_name(chunk_set or cfg["retrieval"]["chunk_set"])
    cfg["retrieval"]["chunk_set"] = name
    cfg["data"]["chunks"] = cfg["data"]["chunks"].format(chunk_set=name)
    return cfg


def full_chunk_set_name(name: str) -> str:
    """sentence -> table_aware_sentence ส่วน naive ใช้ชื่อเดิม"""
    if name == "naive":
        return name
    short = name.removeprefix("table_aware_")
    if short in PLAIN_TEXT_NAMES:
        short = "flat"
    if short not in TABLE_FORMATS:
        raise ValueError(f"ไม่รู้จัก chunk_set '{name}' เลือก naive หรือ {', '.join(TABLE_FORMATS)}")
    return f"table_aware_{short}"
