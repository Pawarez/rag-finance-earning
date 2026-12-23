"""
dense.py
ค้น chunk ที่ความหมายใกล้คำถามที่สุด

ที่มา: retrieval/experiments/baseline/stage05_dense_retrieval.py (เจ) ใช้ logic เดิมทั้งหมด
"""
from src.indexing.embedder import check_token_length


def search(query, model, collection, top_k=3):
    if not query.strip():
        raise ValueError("Query must not be blank.")
    if top_k <= 0:
        raise ValueError("Top-K must be >= 1.")

    total = collection.count()
    if total == 0:
        return []
    top_k = min(top_k, total)

    if not check_token_length(query, model):
        raise ValueError("Query exceeds maximum token length.")

    # 1. แปลงคำถามเป็นเวกเตอร์  2. ค้นใน ChromaDB
    query_embedding = model.encode(query, normalize_embeddings=True)
    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return format_results(result)


def format_results(result):
    """แปลงผลของ ChromaDB เป็นรายการเรียงอันดับ (similarity = 1 - cosine distance)"""
    rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [
        {"rank": i, "chunk_id": cid, "text": text, "metadata": meta, "distance": dist, "similarity": 1 - dist}
        for i, (cid, text, meta, dist) in enumerate(rows, start=1)
    ]
