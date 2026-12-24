"""
vector_store.py
เก็บ chunk และเวกเตอร์ลง ChromaDB แยกตามชุดข้อมูลและค่าที่ใช้สร้างดัชนี

ที่มา: retrieval/experiments/baseline/stage04_vector_db.py (เจ)
ต่างจากเดิม
  - ใส่ข้อมูลทีละชุด เพราะ ChromaDB จำกัดจำนวนต่อครั้ง (table_aware_markdown มีมากกว่านั้น)
  - เก็บ metadata ครบทุก field
  - จำ sha256 ของไฟล์ chunk ชื่อโมเดล และการเติมชื่อบริษัทไว้ ถ้าไม่ตรงกับไฟล์ปัจจุบันจะไม่ยอมให้ค้นด้วยดัชนีเก่า
"""
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import chromadb


# ChromaDB ค้นแบบประมาณ ค่าเริ่มต้น (100) พลาดบางชิ้น จึงค้นให้ละเอียดขึ้นจนตรงกับการไล่เทียบทุกชิ้น
# ไม่งั้นรันคนละเครื่องแล้วอาจได้อันดับไม่เท่ากัน
HNSW = {"space": "cosine", "ef_construction": 400, "ef_search": 1000, "max_neighbors": 32}


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_client(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def audit_index(collection, expected_ids: set[str]) -> None:
    """ตรวจ ID จริง ป้องกันกรณีจำนวนเท่ากันแต่คนละชุด"""
    ids = collection.get(include=[])["ids"]
    actual = set(ids)
    if not expected_ids or actual != expected_ids or len(ids) != len(expected_ids):
        missing, extra = expected_ids - actual, actual - expected_ids
        raise ValueError(f"{collection.name}: expected {len(expected_ids)}, got {len(ids)}. "
                         f"Missing {len(missing)} {sorted(missing)[:3]}, unexpected {len(extra)} {sorted(extra)[:3]}")


def _find_index(client, name, chunks_sha, model_name, company_prefix, expected_ids):
    # รองรับดัชนีเดิมชื่อเดียวกับ chunk_set และดัชนีรุ่นใหม่เมื่อเปลี่ยน prefix/ข้อมูล
    for entry in client.list_collections():
        key = getattr(entry, "name", entry)
        if key != name and not key.startswith(f"{name}-v-"):
            continue
        collection = client.get_collection(key, embedding_function=None)
        meta = collection.metadata or {}
        if (meta.get("chunks_sha256") != chunks_sha or meta.get("embedding_model") != model_name
                or meta.get("company_prefix", False) != company_prefix
                or meta.get("hnsw") != json.dumps(HNSW) or collection.count() != meta.get("n_chunks")):
            continue
        if expected_ids is not None:
            try:
                audit_index(collection, expected_ids)
            except ValueError as error:
                print(f"[index] {error}")
                continue
        return collection
    return None


def is_current(client, name: str, chunks_sha: str, model_name: str, company_prefix: bool,
               expected_ids: set[str] | None = None) -> bool:
    return _find_index(client, name, chunks_sha, model_name, company_prefix, expected_ids) is not None


def build_index(client, name: str, chunks, embeddings, chunks_sha: str, model_name: str, company_prefix: bool):
    """สร้างแยกและตรวจให้ครบก่อนเปลี่ยนชื่อ เก็บดัชนีเดิมไว้เทียบผล"""
    ids = {c.chunk_id for c in chunks}
    if not ids or len(ids) != len(chunks) or len(embeddings) != len(chunks):
        raise ValueError("Expected one vector per unique chunk ID in a non-empty dataset.")
    version = uuid4().hex
    collection = client.create_collection(
        name=f"building-{version}",
        embedding_function=None,
        configuration={"hnsw": HNSW},
        metadata={"chunks_sha256": chunks_sha, "embedding_model": model_name, "company_prefix": company_prefix,
                  "n_chunks": len(chunks), "dimension": embeddings.shape[1], "hnsw": json.dumps(HNSW)},
    )
    try:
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
        audit_index(collection, ids)
        exists = any(getattr(c, "name", c) == name for c in client.list_collections())
        collection.modify(name=f"{name}-v-{version}" if exists else name)
    except Exception:
        client.delete_collection(f"building-{version}")
        raise
    return collection


def open_index(client, name: str, chunks_sha: str, model_name: str, company_prefix: bool,
               expected_ids: set[str] | None = None):
    collection = _find_index(client, name, chunks_sha, model_name, company_prefix, expected_ids)
    if collection is None:
        raise SystemExit(f"ดัชนี '{name}' ยังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบัน ให้รัน: python -m src.pipeline index --chunk-set {name}")
    return collection
