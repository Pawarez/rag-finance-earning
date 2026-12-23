from sentence_transformers import SentenceTransformer
import numpy as np

## Libary pretrained embedding model 
model = SentenceTransformer( 
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    # Reference
    "Microsoft total revenue in FY2024 was $250,000 million.",

    # เปลี่ยนเฉพาะปี
    "Microsoft total revenue in FY2023 was $250,000 million.",

    # เปลี่ยนเฉพาะจำนวนเงิน
    "Microsoft total revenue in FY2024 was $220,000 million.",

    # เปลี่ยนเฉพาะหน่วยและรูปแบบจำนวนเงิน
    "Microsoft total revenue in FY2024 was $250 billion.",

    # เปลี่ยนเฉพาะศัพท์
    "Microsoft total sales in FY2024 was $250,000 million."
]

embeddings = model.encode(
    sentences,
    normalize_embeddings=True)

print(embeddings.shape)
print(embeddings.dtype)
print(embeddings[:, :5])

norms = np.linalg.norm(embeddings, axis=1)

# ใช้เปรียบเทียบความคล้ายกันระหว่าง Vector ทุกคู่
similarity = model.similarity(embeddings, embeddings)

print(similarity)
print(similarity.shape)

s = similarity.numpy()

labels = ["A", "B", "C", "D", "E"]

print("       ", labels)

for i in range(len(s)):
    print(labels[i], s[i])
