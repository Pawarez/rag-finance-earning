import chromadb

client = chromadb.PersistentClient(
    path="storage/chroma"
)

collection = client.get_collection(
    name="financial_baseline",
    embedding_function=None
)

print("Total records:", collection.count())

result = collection.get(
    limit=1,
    include=["embeddings"]
)

print(result["ids"])
print(result["embeddings"].shape)