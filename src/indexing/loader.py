"""
loader.py
อ่านไฟล์ chunk และตรวจทุกบรรทัดก่อนนำไปสร้างดัชนี

ที่มา: retrieval/experiments/baseline/stage02_schema.py (เจ)
ต่างจากเดิม: ตรวจ metadata ด้วย schemas/chunk.schema.json ของฮีโร่ แทนคลาส ChunkMetadata 26 field
metadata จึงเป็น dict ธรรมดา (ค่าเดี่ยวทั้งหมด ใส่ ChromaDB ได้ทันที)
"""
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import BaseModel, field_validator

CHUNK_SCHEMA = Path("schemas/chunk.schema.json")


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]

    # ป้องกัน Chunk ID และ Text ที่ไม่มีเนื้อหา
    @field_validator("text", "chunk_id")
    @classmethod
    def validate_not_blank(cls, v):
        if not v.strip():
            raise ValueError("Field must not be blank")
        return v


def load_chunks(path) -> list[Chunk]:
    """อ่าน JSONL แล้วตรวจทีละบรรทัด ผิดบรรทัดไหนบอกเลขบรรทัดนั้น"""
    validator = Draft202012Validator(json.loads(CHUNK_SCHEMA.read_text(encoding="utf-8")))
    chunks, ids = [], set()
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            error = next(validator.iter_errors(row), None)
            if error:
                where = "/".join(map(str, error.absolute_path)) or "(root)"
                raise ValueError(f"Invalid chunk at line {line_no} @ {where}: {error.message[:200]}")
            c = Chunk.model_validate(row)
            if c.chunk_id in ids:
                raise ValueError(f"Duplicate chunk ID at line {line_no}: {c.chunk_id}")
            ids.add(c.chunk_id)
            chunks.append(c)
    return chunks
