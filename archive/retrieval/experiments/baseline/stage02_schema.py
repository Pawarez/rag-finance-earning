from datetime import date
from pathlib import Path

from pydantic import BaseModel, field_validator, ValidationError
from sentence_transformers import SentenceTransformer
import numpy as np


# ==================== Schema ====================

# กำหนดโครงสร้าง Metadata ของแต่ละ Chunk
class ChunkMetadata(BaseModel):
    doc_id: str
    cik: str
    ticker: str
    company_name: str
    form_type: str
    fiscal_year: int
    fiscal_year_end: date
    item: str
    section: str
    chunk_type: str
    chunk_index: int
    page_report: int
    page_pdf: int
    accounting_standard: str
    accounting_basis: str
    unit: str
    scale: str
    currency: str
    years_covered: list[int]
    is_restated: bool
    metric_key: str
    row_group: str
    is_total: bool
    note_refs: list[str]
    source_hash_sha256: str
    parser_version: str


# กำหนดโครงสร้างหลักของ Chunk
class Chunk(BaseModel):
    chunk_id: str
    parent_chunk_id: str
    text: str
    metadata: ChunkMetadata

    # ป้องกัน Chunk ID และ Text ที่ไม่มีเนื้อหา
    @field_validator("text", "chunk_id")
    @classmethod
    def validate_not_blank(cls, v):
        if not v.strip():
            raise ValueError("Field must not be blank")

        return v


# ==================== Data Loading ====================

# อ่าน JSONL และ Validate ข้อมูลทีละ Chunk
def load_chunks(path):
    chunks = []
    ids = set()

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):

            try:
                c = Chunk.model_validate_json(line)

            except ValidationError as e:
                raise ValueError(
                    f"Invalid chunk at line {line_no}: {e}"
                ) from e

            # ตรวจสอบ Chunk ID ซ้ำ
            if c.chunk_id in ids:
                raise ValueError(
                    f"Duplicate chunk ID at line {line_no}: {c.chunk_id}"
                )

            ids.add(c.chunk_id)
            chunks.append(c)

    return chunks


# ==================== Token Validation ====================

# นับ Tokens รวม Special Tokens โดยไม่ตัดข้อความ
def check_token_length(text, model):
    encoded = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )

    token_count = len(encoded["input_ids"])

    return token_count <= model.max_seq_length


# ==================== Embedding ====================

# ตรวจสอบและสร้าง Embeddings ให้กับทุก Chunk
def encode_chunks(chunks, model):
    texts = []

    for c in chunks:

        # ป้องกันข้อความที่ยาวเกินข้อจำกัดของโมเดล
        if not check_token_length(c.text, model):
            raise ValueError(f"Chunk is too long: {c.chunk_id}")

        texts.append(c.text)

    # สร้าง Embeddings หลายข้อความพร้อมกัน
    embeddings = model.encode(
        texts,
        batch_size=2,
        normalize_embeddings=True
    )

    return embeddings


# ==================== Embedding Validation ====================

# ตรวจสอบความถูกต้องทางคณิตศาสตร์ของ Embeddings
def validate_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1)

    return (
        np.isfinite(embeddings).all()
        and np.allclose(norms, 1)
    )


# ==================== Main ====================

def main():

    # 1. อ่านข้อมูลและ Validate Schema
    path = Path("data/mock/sample_chunks.jsonl")
    chunks = load_chunks(path)

    if not chunks:
        raise ValueError("No chunks found")

    print("Total chunks:", len(chunks))

    # 2. โหลด Pretrained Embedding Model เพียงครั้งเดียว
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    # 3. ตรวจสอบ Token Length และสร้าง Embeddings
    embeddings = encode_chunks(chunks, model)

    # 4. ตรวจสอบผลลัพธ์
    print("Embedding shape:", embeddings.shape)
    print("Embedding dtype:", embeddings.dtype)
    print("Embedding valid:", validate_embeddings(embeddings))

    # 5. แสดง Chunk ID คู่กับ Embedding
    for i in range(len(chunks)):
        print(chunks[i].chunk_id, embeddings[i][:5])


if __name__ == "__main__":
    main()