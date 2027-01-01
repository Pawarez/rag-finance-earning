import chromadb
from stage02_schema import load_chunks


# แปลง Pydantic Metadata เป็น Dictionary
def prepare_metadata(chunk):

    metadata = chunk.metadata.model_dump(mode="json")

    metadata["parent_chunk_id"] = chunk.parent_chunk_id

    return {
        k: v for k, v in metadata.items()
        if v != []
    }


# เปิดฐานข้อมูลเดิม
client = chromadb.PersistentClient(
    path="storage/chroma"
)

collection = client.get_collection(
    name="financial_baseline",
    embedding_function=None
)

# โหลด Chunks ต้นฉบับจาก JSONL
chunks = load_chunks(
    "data/mock/stage03_experiment_chunks.jsonl"
)

ids = []
metadatas = []

# เตรียม Metadata ของทุก Chunk
for c in chunks:
    ids.append(c.chunk_id)
    metadatas.append(prepare_metadata(c))

# อัปเดตเฉพาะ Metadata
collection.update(
    ids=ids,
    metadatas=metadatas
)

# ตรวจสอบจำนวน Records
print("Total records:", collection.count())

# ตรวจสอบ Metadata ของ Chunk แรก
result = collection.get(
    ids=[ids[0]],
    include=["metadatas"]
)

print(result["metadatas"])