"""
สร้างและเปิดดัชนี: ไฟล์ chunk -> เวกเตอร์ -> ChromaDB
"""
from src.indexing.embedder import encode_chunks, load_model
from src.indexing.loader import chunk_file_identity, load_chunks
from src.indexing.vector_store import create_index, find_index, index_settings, open_client


def open_index(cfg: dict):
    """คืน (ดัชนี, sha256 ของไฟล์ chunk) ดัชนีเป็น None ถ้ายังไม่มีหรือไม่ตรงกับไฟล์ปัจจุบัน"""
    name = cfg["retrieval"]["chunk_set"]
    sha, ids = chunk_file_identity(cfg["data"]["chunks"], name)
    client = open_client(cfg["index"]["path"])
    return find_index(client, name, index_settings(cfg["embedding"], sha), ids), sha


def build_index(cfg: dict) -> None:
    """สร้างดัชนีใหม่ ถ้ามีอันที่ตรงกับไฟล์ปัจจุบันอยู่แล้วจะไม่ทำซ้ำ"""
    name, path, embedding = cfg["retrieval"]["chunk_set"], cfg["data"]["chunks"], cfg["embedding"]
    collection, sha = open_index(cfg)
    if collection is not None:
        print(f"[index] {name}: มีดัชนีที่ตรงกับไฟล์แล้ว ({collection.count()} ชิ้น)")
        return

    chunks = load_chunks(path)
    model = load_model(embedding["model"], embedding["index_device"])
    vectors = encode_chunks(chunks, model, embedding["batch_size"], embedding["company_prefix"])
    if chunk_file_identity(path, name)[0] != sha:
        raise RuntimeError(f"ไฟล์ถูกแก้ระหว่างสร้างดัชนี: {path}")

    client = open_client(cfg["index"]["path"])
    collection = create_index(client, name, chunks, vectors, index_settings(embedding, sha))
    print(f"[index] {collection.name}: สร้างเสร็จ {collection.count()} ชิ้น เวกเตอร์ {vectors.shape[1]} มิติ")
