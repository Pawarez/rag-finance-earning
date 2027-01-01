"""
ค้นแบบ dense: หา chunk ที่เวกเตอร์ใกล้กับคำถามที่สุด
"""
import math

from src.indexing.embedder import encode_question


def search(question: str, model, collection, top_k: int) -> list[dict]:
    if not question.strip():
        raise ValueError("Query must not be blank.")
    if top_k < 1:
        raise ValueError("Top-K must be >= 1.")

    top_k = min(top_k, collection.count())
    found = collection.query(
        query_embeddings=[encode_question(question, model)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    results = format_results(found)
    if len(results) != top_k:
        raise RuntimeError(f"Expected {top_k} dense results, got {len(results)}")
    return results


def format_results(found: dict) -> list[dict]:
    """แปลงผลของ ChromaDB เป็นรายการเรียงจากใกล้ไปไกล (similarity = 1 - distance)"""
    ids, distances = found["ids"][0], found["distances"][0]
    if len(set(ids)) != len(ids) or not all(math.isfinite(d) for d in distances):
        raise ValueError("Dense results contain duplicate IDs or non-finite distances.")

    rows = list(zip(ids, found["documents"][0], found["metadatas"][0], distances, strict=True))
    rows.sort(key=lambda row: (row[3], row[0]))  # ระยะเท่ากันให้เรียงตาม ID ผลจะได้เหมือนเดิมทุกครั้ง
    return [
        {"rank": rank, "chunk_id": chunk_id, "text": text, "metadata": metadata,
         "distance": distance, "similarity": 1 - distance}
        for rank, (chunk_id, text, metadata, distance) in enumerate(rows, start=1)
    ]
