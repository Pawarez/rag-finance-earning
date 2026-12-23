"""
embedder.py
แปลงข้อความเป็นเวกเตอร์ 384 มิติด้วย MiniLM

ที่มา: retrieval/experiments/baseline/stage02_schema.py (เจ)
ต่างจากเดิม
  - เลือกเครื่องประมวลผล (cpu / cuda / auto) และ batch_size ได้
  - เติมชื่อบริษัทให้ข้อความที่ใช้ทำเวกเตอร์ (ข้อความจริงของ chunk ไม่เปลี่ยน)
"""
import numpy as np
from sentence_transformers import SentenceTransformer


def load_model(name: str, device: str = "auto") -> SentenceTransformer:
    """device = auto ให้เลือก GPU เองถ้ามี"""
    return SentenceTransformer(name, device=None if device == "auto" else device)


def check_token_length(text, model) -> bool:
    """นับ token รวม special tokens โดยไม่ตัดข้อความ แล้วเทียบกับที่โมเดลรับได้"""
    encoded = model.tokenizer(text, add_special_tokens=True, truncation=False)
    return len(encoded["input_ids"]) <= model.max_seq_length


def embedding_text(chunk, company_prefix: bool) -> str:
    """
    ข้อความที่ใช้ทำเวกเตอร์: เติม "Microsoft Corporation (MSFT)" ไว้หน้าชิ้นที่ยังไม่มี
    เพราะ chunk ส่วนใหญ่ไม่ได้บอกว่าเป็นของบริษัทไหน คำถามที่ถามชื่อบริษัทจึงหาไม่เจอ
    ไม่เติมปี เพราะปีเป็นปัจจัยที่การทดลองต้องการวัด (E2, E3)
    """
    name = f"{chunk.metadata['company']} ({chunk.metadata['ticker']})"
    return chunk.text if not company_prefix or name in chunk.text else f"{name}\n{chunk.text}"


def encode_chunks(chunks, model, batch_size: int = 64, company_prefix: bool = False) -> np.ndarray:
    """ตรวจความยาวทุกชิ้น (รวมชื่อที่เติม) แล้วสร้างเวกเตอร์ที่ปรับความยาวเป็น 1"""
    texts = [embedding_text(c, company_prefix) for c in chunks]
    for c, text in zip(chunks, texts):
        if not check_token_length(text, model):
            raise ValueError(f"Chunk is too long: {c.chunk_id}")
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    if not validate_embeddings(embeddings):
        raise ValueError("Invalid embeddings.")
    return embeddings


def validate_embeddings(embeddings) -> bool:
    """ไม่มีค่าเสีย และทุกเวกเตอร์ยาว 1"""
    norms = np.linalg.norm(embeddings, axis=1)
    return bool(np.isfinite(embeddings).all() and np.allclose(norms, 1, atol=1e-5))
