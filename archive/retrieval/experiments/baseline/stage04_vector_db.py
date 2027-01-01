import chromadb
from stage02_schema import load_chunks, encode_chunks
from sentence_transformers import SentenceTransformer


client = chromadb.PersistentClient(
    path="storage/chroma"
)

collection = client.get_or_create_collection(
    name="financial_baseline",
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)

chunks = load_chunks(
    "data/mock/stage03_experiment_chunks.jsonl"
)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

embeddings = encode_chunks(chunks,model)

c = chunks[0]

collection.add(
    ids=[c.chunk_id for c in chunks],
    documents=[c.text for c in chunks],
    embeddings=embeddings.tolist(),
    metadatas=[
        {
            "ticker": c.metadata.ticker,
            "fiscal_year": c.metadata.fiscal_year,
            "metric_key": c.metadata.metric_key
        }
        for c in chunks
    ]
)

print(collection.count())

result = collection.get(
    limit=1,
    include=["documents", "embeddings", "metadatas"]
)

print(result["ids"])
print(result["documents"])
print(result["metadatas"])
print(result["embeddings"].shape)