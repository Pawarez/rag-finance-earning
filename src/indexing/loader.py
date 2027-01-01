"""
อ่านไฟล์ chunk ของฮีโร่ และตรวจทุกบรรทัดก่อนนำไปสร้างดัชนี
"""
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import BaseModel, field_validator

CHUNK_SCHEMA = Path("schemas/chunk.schema.json")


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]

    @field_validator("text", "chunk_id")
    @classmethod
    def must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Field must not be blank")
        return value


def load_chunks(path) -> list[Chunk]:
    """อ่านทีละบรรทัด ถ้าผิดจะบอกเลขบรรทัด"""
    validator = Draft202012Validator(json.loads(CHUNK_SCHEMA.read_text(encoding="utf-8")))
    chunks, ids = [], set()
    with open(path, encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            error = next(validator.iter_errors(row), None)
            if error:
                where = "/".join(map(str, error.absolute_path)) or "(root)"
                raise ValueError(f"Invalid chunk at line {line_no} @ {where}: {error.message[:200]}")
            chunk = Chunk.model_validate(row)
            if chunk.chunk_id in ids:
                raise ValueError(f"Duplicate chunk ID at line {line_no}: {chunk.chunk_id}")
            ids.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks


def chunk_file_identity(path, chunk_set: str) -> tuple[str, set[str]]:
    """คืน (sha256 ของไฟล์, chunk_id ทั้งหมด) ใช้เช็กว่าดัชนีตรงกับไฟล์นี้จริง"""
    digest, ids = hashlib.sha256(), set()
    with open(path, "rb") as file:
        for line_no, line in enumerate(file, start=1):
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
