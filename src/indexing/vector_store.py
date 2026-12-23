"""
vector_store.py
เก็บ chunk และเวกเตอร์ลง ChromaDB แยก 1 collection ต่อ 1 chunk_set

ที่มา: retrieval/experiments/baseline/stage04_vector_db.py (เจ)
ต่างจากเดิม
  - ใส่ข้อมูลทีละชุด เพราะ ChromaDB จำกัดจำนวนต่อครั้ง (table_aware_markdown มีมากกว่านั้น)
  - เก็บ metadata ครบทุก field
  - จำ sha256 ของไฟล์ chunk ชื่อโมเดล และการเติมชื่อบริษัทไว้ ถ้าไม่ตรงกับไฟล์ปัจจุบันจะไม่ยอมให้ค้นด้วยดัชนีเก่า
"""
import hashlib
import json
from pathlib import Path

import chromadb


# ChromaDB ค้นแบบประมาณ ค่าเริ่มต้น (100) พลาดบางชิ้น จึงค้นให้ละเอียดขึ้นจนตรงกับการไล่เทียบทุกชิ้น
# ไม่งั้นรันคนละเครื่องแล้วอาจได้อันดับไม่เท่ากัน
HNSW = {"space": "cosine", "ef_construction": 400, "ef_search": 1000, "max_neighbors": 32}


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_client(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def _exists(client, name: str) -> bool:
    return any(getattr(c, "name", c) == name for c in client.list_collections())


def is_current(client, name: str, chunks_sha: str, model_name: str, company_prefix: bool) -> bool:
    """ดัชนีนี้สร้างจากไฟล์ โมเดล และค่าตั้งเดียวกัน และใส่ข้อมูลครบแล้วหรือยัง"""
    if not _exists(client, name):
        return False
    c = client.get_collection(name, embedding_function=None)
    m = c.metadata or {}
    return m.get("chunks_sha256") == chunks_sha and m.get("embedding_model") == model_name \
        and m.get("company_prefix", False) == company_prefix \
        and m.get("hnsw") == json.dumps(HNSW) and c.count() == m.get("n_chunks")


def build_index(client, name: str, chunks, embeddings, chunks_sha: str, model_name: str, company_prefix: bool):
    """สร้าง collection ใหม่ทั้งชุด (ลบของเดิมชื่อเดียวกันก่อน จึงไม่มีชิ้นเก่าค้าง)"""
    if _exists(client, name):
        client.delete_collection(name)
    collection = client.create_collection(
        name=name,
        embedding_function=None,
        configuration={"hnsw": HNSW},
        metadata={"chunks_sha256": chunks_sha, "embedding_model": model_name, "company_prefix": company_prefix,
                  "n_chunks": len(chunks), "hnsw": json.dumps(HNSW)},
    )
    step = client.get_max_batch_size()
    for i in range(0, len(chunks), step):
        part = chunks[i:i + step]
        collection.add(
            ids=[c.chunk_id for c in part],
            documents=[c.text for c in part],
            embeddings=embeddings[i:i + step].tolist(),
            metadatas=[c.metadata for c in part],
        )
    if collection.count() != len(chunks):
        raise RuntimeError(f"ใส่ข้อมูลไม่ครบ: {collection.count()} จาก {len(chunks)}")
    return collection


def open_index(client, name: str, chunks_sha: str, model_name: str, company_prefix: bool):
    """เปิดดัชนีไว้ค้น ถ้ายังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบันให้หยุดพร้อมบอกวิธีแก้"""
    if not is_current(client, name, chunks_sha, model_name, company_prefix):
        raise SystemExit(f"ดัชนี '{name}' ยังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบัน ให้รัน: python -m src.pipeline index --chunk-set {name}")
    return client.get_collection(name, embedding_function=None)
