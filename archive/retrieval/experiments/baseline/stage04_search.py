import chromadb
from sentence_transformers import SentenceTransformer

# เปิดฐานข้อมูลที่จัดเก็บไว้
client = chromadb.PersistentClient(
    path="storage/chroma"
)

collection = client.get_collection(
    name="financial_baseline",
    embedding_function=None
)

# โหลด Embedding Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# คำถามของผู้ใช้
query = "What was Microsoft's total revenue in FY2024?"

# สร้าง Query Embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# ค้นหา Top-3 จาก ChromaDB
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# แยกผลลัพธ์ของ Query แรก
ids = results["ids"][0]
documents = results["documents"][0]
metadatas = results["metadatas"][0]
distances = results["distances"][0]

# แสดงผลการค้นหา
for i in range(len(ids)):
    similarity = 1 - distances[i]

    print("Rank:", i + 1)
    print("ID:", ids[i])
    print("Text:", documents[i])
    print("Metadata:", metadatas[i])
    print("Similarity:", similarity)
    print("Distance:", distances[i])
    print()