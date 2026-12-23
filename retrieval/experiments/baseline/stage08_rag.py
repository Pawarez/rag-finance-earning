import chromadb
from sentence_transformers import SentenceTransformer

from stage05_dense_retrieval import search
from stage07_context import build_context, estimate_tokens
from stage08_generation import build_prompt, generate_answer

import json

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

    query = "What was Microsoft's total revenue in FY2025?"

    # TODO: Retrieval
    results = search(query, model, collection, top_k=5)
    
    # TODO: Context Preparation
    context, citations = build_context(results, max_tokens=200)

    # TODO: Prompt Construction
    prompt = build_prompt(query, context)

    # TODO: Generation
    answer = generate_answer(prompt, "qwen3.5:2b-q4_K_M")

    # TODO: แสดง Answer และ Citations
    print("=== Question ===")
    print(query)

    print("\n=== Answer ===")
    print(answer)

    print("\n=== Available Sources ===")
    print(json.dumps(citations, indent=2))

    print("\n=== Debug ===")
    print("Retrieved chunks:", len(results))
    print("Selected chunks:", len(citations))
    print("Estimated context tokens:", estimate_tokens(context))


if __name__ == "__main__":
    main()

