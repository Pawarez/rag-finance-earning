from stage02_schema import load_chunks, encode_chunks, validate_embeddings

from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np

def search(query, chunks, document_embeddings, model, top_k=2):

    if not query.strip():
        raise ValueError("Query must not be blank.")

    if top_k <= 0:
        raise ValueError("Top-K must be >= 1.")

    if len(chunks) != len(document_embeddings):
        raise ValueError("Number of chunks and embeddings must be equal.")

    ids = [c.chunk_id for c in chunks]

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    dot_scores = document_embeddings @ query_embedding

    ranked_indices = np.lexsort((ids, -dot_scores))

    results = []

    for i in ranked_indices[:top_k]:
        results.append((chunks[i], dot_scores[i]))

    return results

def main():
    path = Path("data/mock/stage03_experiment_chunks.jsonl")

    chunks = load_chunks(path)

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    embeddings = encode_chunks(chunks, model)

    if not validate_embeddings(embeddings):
        raise ValueError("Invalid embeddings.")

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    query = "What was Tesla's total revenue in FY2024?"

    results = search(
        query,
        chunks,
        embeddings,
        model,
        top_k=3
    )
    
    for chunk, score in results:
        print(chunk.chunk_id)
        print(chunk.text)
        print(f"Score: {score:.12f}")
        print()


if __name__ == "__main__":
    main()