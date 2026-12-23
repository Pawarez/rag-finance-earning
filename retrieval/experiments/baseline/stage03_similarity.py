import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(a,b):

    if a.shape != b.shape:
        raise ValueError("Dimensional Mismatch")

    result = np.dot(a,b)
    l2_norm_a = np.linalg.norm(a)
    l2_norm_b = np.linalg.norm(b)

    if l2_norm_a == 0 or l2_norm_b == 0:
        raise ValueError("L2 norm cannot be zero.")

    return result / (l2_norm_a * l2_norm_b )

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

documents = [
    "Microsoft total revenue in FY2024",
    "Microsoft total revenue in FY2023",
    "Microsoft operating income in FY2024",
    "What is the weather forecast for tomorrow?"
]

query = "How much revenue did Microsoft generate in 2024?"

document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

print(document_embeddings.shape)
print(query_embedding.shape)

scores = []

for i in range(len(document_embeddings)):
    score = cosine_similarity(document_embeddings[i],query_embedding)
    scores.append(score)

ranked_indices = np.argsort(scores)[::-1]

for i in ranked_indices:
    print(documents[i], scores[i])

top_k = 2

for i in ranked_indices[:top_k]:
    print(documents[i], scores[i])


dot_scores = document_embeddings @ query_embedding


print(dot_scores)
print(dot_scores.shape)

print(np.allclose(scores, dot_scores, atol=1e-5))

ids = np.array(["C004", "C002", "C003", "C001"])
scores = np.array([0.80, 0.90, 0.80, 0.90])

ranked_indices = np.lexsort((ids, -scores))

for i in ranked_indices:
    print(ids[i], scores[i])

def search(query, documents, document_embeddings, model, top_k=2):

    if not query.strip():
        raise ValueError("Query must not be blank.")

    if top_k <= 0:
        raise ValueError("Top-K need to >= 1")

    if len(documents) != len(document_embeddings):
        raise ValueError("Number of document need to be equal.")

    # 1. สร้าง Query Embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )
    # 2. คำนวณ Scores ด้วย Matrix Multiplication
    dot_scores = document_embeddings @ query_embedding
    
    # 3. จัดอันดับจากคะแนนมากไปน้อย
    ranked_indices = np.argsort(dot_scores)[::-1]
    
    # 4. เลือก Top-K
    top_indices = ranked_indices[:top_k]
    results = []

    for i in top_indices:
        results.append((documents[i], dot_scores[i]))
    
    # 5. คืนผลลัพธ์
    return results

results = search(
    query,
    documents,
    document_embeddings,
    model,
    top_k=2
)

for text, score in results:
    print(f"{score:.4f} | {text}")