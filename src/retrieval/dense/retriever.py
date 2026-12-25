"""
retriever.py
ค้น chunk ที่ความหมายใกล้คำถามที่สุด

ที่มา: retrieval/experiments/baseline/stage05_dense_retrieval.py (เจ)
"""
import math

from src.indexing.embedder import check_token_length, validate_embeddings


def search(query, model, collection, top_k=3):
    if not query.strip():
        raise ValueError("Query must not be blank.")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Top-K must be >= 1.")

    total = collection.count()
    if total == 0:
        return []
    top_k = min(top_k, total)

    if not check_token_length(query, model):
        raise ValueError("Query exceeds maximum token length.")

    # 1. แปลงคำถามเป็นเวกเตอร์  2. ค้นใน ChromaDB
    query_embedding = model.encode(query, normalize_embeddings=True)
    if query_embedding.ndim != 1 or not validate_embeddings(query_embedding[None, :]):
        raise ValueError("Query embedding must be a finite unit vector.")
    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    results = format_results(result)
    if len(results) != top_k:
        raise RuntimeError(f"Expected {top_k} dense results, got {len(results)}")
    return results


def format_results(result):
    """แปลงผลของ ChromaDB เป็นรายการเรียงอันดับ (similarity = 1 - cosine distance)"""
    ids = result["ids"][0]
    distances = result["distances"][0]
    if len(set(ids)) != len(ids) or not all(math.isfinite(d) for d in distances):
        raise ValueError("Dense results contain duplicate IDs or non-finite distances.")
    rows = zip(ids, result["documents"][0], result["metadatas"][0], distances, strict=True)
    # ใช้ ID ตัดสินเมื่อระยะเท่ากัน เช่นเดียวกับ exact search ใน Stage 03
    rows = sorted(rows, key=lambda row: (row[3], row[0]))
    return [
        {"rank": i, "chunk_id": cid, "text": text, "metadata": meta, "distance": dist, "similarity": 1 - dist}
        for i, (cid, text, meta, dist) in enumerate(rows, start=1)
    ]
