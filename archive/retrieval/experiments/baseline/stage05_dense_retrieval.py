import chromadb
from sentence_transformers import SentenceTransformer
from stage02_schema import check_token_length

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

    # 1. สร้าง Query Embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # 2. ค้นหาด้วย collection.query()
    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    # 3. คืน results
    return format_results(result)


def format_results(result):

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    formatted = []

    for i in range(len(ids)):
        similarity = 1 - distances[i]
        items = {
            "rank": i + 1,
            "chunk_id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i],
            "distance": distances[i],
            "similarity": similarity
        }
        # TODO: append ลงใน formatted
        formatted.append(items)

    return formatted

def main():
    client = chromadb.PersistentClient(
        path="storage/chroma"
    )

    collection = client.get_collection(
        name="financial_baseline",
        embedding_function=None
    )

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )
    
    # ทดลอง search และ print ผลลัพธ์
    results = search(
    "What was Microsoft's total revenue in FY2024?",
    model,
    collection,
    top_k=3
    )

    for r in results:
        print(r["rank"], r["chunk_id"], r["similarity"])


if __name__ == "__main__":
    main()