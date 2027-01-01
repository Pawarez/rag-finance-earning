"""
เก็บ chunk กับเวกเตอร์ลง ChromaDB และหาดัชนีที่ตรงกับไฟล์ปัจจุบัน

ทุกดัชนีจดไว้ว่าสร้างจากไฟล์ไหนและตั้งค่าอย่างไร (index_settings)
ถ้าไม่ตรงจะไม่ถูกนำมาใช้ จึงไม่เผลอค้นจากข้อมูลเก่า
"""
import json
from pathlib import Path
from uuid import uuid4

import chromadb

# ChromaDB ค้นแบบประมาณ ค่าเริ่มต้นพลาดบางชิ้น จึงตั้งให้ละเอียดจนได้ผลเท่ากับการเทียบทุกชิ้น
HNSW = {"space": "cosine", "ef_construction": 400, "ef_search": 1000, "max_neighbors": 32}


def open_client(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def index_settings(embedding: dict, chunks_sha: str) -> dict:
    """ค่าที่ถ้าเปลี่ยนแล้วต้องสร้างดัชนีใหม่"""
    return {"chunks_sha256": chunks_sha, "embedding_model": embedding["model"],
            "company_prefix": embedding["company_prefix"], "hnsw": json.dumps(HNSW)}


def find_index(client, name: str, settings: dict, expected_ids: set[str]):
    """คืนดัชนีที่ตั้งค่าตรงและมี chunk ครบ ถ้าไม่มีคืน None"""
    for entry in client.list_collections():
        if entry.name != name and not entry.name.startswith(f"{name}-v-"):
            continue
        collection = client.get_collection(entry.name, embedding_function=None)
        saved = collection.metadata or {}
        if any(saved.get(key) != value for key, value in settings.items()):
            continue
        try:
            check_ids(collection, expected_ids)
        except ValueError as error:
            print(f"[index] {error}")
            continue
        return collection
    return None


def create_index(client, name: str, chunks, vectors, settings: dict):
    """สร้างในชื่อชั่วคราวก่อน ตรวจครบแล้วค่อยเปลี่ยนเป็นชื่อจริง ดัชนีเดิมไม่ถูกลบ"""
    ids = {chunk.chunk_id for chunk in chunks}
    if not ids or len(ids) != len(chunks) or len(vectors) != len(chunks):
        raise ValueError("Expected one vector per unique chunk ID in a non-empty dataset.")

    version = uuid4().hex
    temporary_name = f"building-{version}"
    collection = client.create_collection(
        name=temporary_name,
        embedding_function=None,
        configuration={"hnsw": HNSW},
        metadata={**settings, "n_chunks": len(chunks), "dimension": vectors.shape[1]},
    )
    try:
        add_in_batches(collection, chunks, vectors, client.get_max_batch_size())
        check_ids(collection, ids)
        name_is_taken = any(entry.name == name for entry in client.list_collections())
        collection.modify(name=f"{name}-v-{version}" if name_is_taken else name)
    except Exception:
        client.delete_collection(temporary_name)
        raise
    return collection


def add_in_batches(collection, chunks, vectors, batch_size: int) -> None:
    """ChromaDB จำกัดจำนวนชิ้นที่ใส่ได้ต่อครั้ง"""
    for start in range(0, len(chunks), batch_size):
        part = chunks[start:start + batch_size]
        collection.add(
            ids=[chunk.chunk_id for chunk in part],
            documents=[chunk.text for chunk in part],
            embeddings=vectors[start:start + batch_size].tolist(),
            metadatas=[chunk.metadata for chunk in part],
        )


def check_ids(collection, expected_ids: set[str]) -> None:
    """เทียบ ID จริง ไม่ใช่แค่จำนวน เพราะจำนวนเท่ากันอาจเป็นคนละชุด"""
    actual_ids = set(collection.get(include=[])["ids"])
    if not expected_ids or actual_ids != expected_ids:
        missing, extra = expected_ids - actual_ids, actual_ids - expected_ids
        raise ValueError(f"{collection.name}: expected {len(expected_ids)}, got {len(actual_ids)}. "
                         f"Missing {len(missing)} {sorted(missing)[:3]}, unexpected {len(extra)} {sorted(extra)[:3]}")
