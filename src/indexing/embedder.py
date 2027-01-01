"""
แปลงข้อความเป็นเวกเตอร์ 384 มิติด้วย MiniLM
ข้อความที่ความหมายใกล้กันจะได้เวกเตอร์ที่ใกล้กัน
"""
import numpy as np
from sentence_transformers import SentenceTransformer


def load_model(name: str, device: str = "auto") -> SentenceTransformer:
    """device = auto ให้เลือก GPU เองถ้ามี"""
    return SentenceTransformer(name, device=None if device == "auto" else device)


def encode_question(question: str, model) -> list[float]:
    if count_tokens(question, model) > model.max_seq_length:
        raise ValueError("Query exceeds maximum token length.")
    vector = model.encode(question, normalize_embeddings=True)
    if vector.ndim != 1 or not are_unit_vectors(vector[None, :]):
        raise ValueError("Query embedding must be a finite unit vector.")
    return vector.tolist()


def encode_chunks(chunks, model, batch_size: int = 64, company_prefix: bool = False) -> np.ndarray:
    if not chunks or batch_size < 1:
        raise ValueError("Expected non-empty chunks and a positive batch size.")
    texts = [embedding_text(chunk, company_prefix) for chunk in chunks]

    # MiniLM ตัดข้อความส่วนที่ยาวเกินทิ้งโดยไม่เตือน จึงต้องเช็กเองก่อน
    for chunk, text in zip(chunks, texts):
        n_tokens = count_tokens(text, model)
        if n_tokens > model.max_seq_length:
            raise ValueError(f"{chunk.chunk_id}: {n_tokens} tokens after prefix, limit {model.max_seq_length}")

    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    if len(vectors) != len(chunks) or not are_unit_vectors(vectors):
        raise ValueError("Invalid embeddings.")
    return vectors


def embedding_text(chunk, company_prefix: bool) -> str:
    """
    เติมชื่อบริษัทหน้าข้อความที่ยังไม่มี เพราะ chunk ส่วนใหญ่ไม่ได้บอกว่าเป็นของบริษัทไหน
    ใช้ทำเวกเตอร์เท่านั้น ข้อความที่โมเดลอ่านไม่เปลี่ยน และไม่เติมปีเพราะปีเป็นสิ่งที่จะทดลอง
    """
    if not company_prefix:
        return chunk.text
    name = f"{chunk.metadata['company']} ({chunk.metadata['ticker']})"
    return chunk.text if name in chunk.text else f"{name}\n{chunk.text}"


def count_tokens(text: str, model) -> int:
    return len(model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def are_unit_vectors(vectors) -> bool:
    """ไม่มีค่าเสีย และทุกเวกเตอร์ยาว 1 (จำเป็นต่อการเทียบแบบ cosine)"""
    if vectors.ndim != 2 or not vectors.size:
        return False
    lengths = np.linalg.norm(vectors, axis=1)
    return bool(np.isfinite(vectors).all() and np.allclose(lengths, 1, atol=1e-5))
