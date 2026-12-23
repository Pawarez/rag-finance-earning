import math
import json
import chromadb
from sentence_transformers import SentenceTransformer
from stage05_dense_retrieval import search

results = [
    {
        "chunk_id": "C001",
        "text": "Microsoft FY2025 revenue was 291700 USD millions.",
        "metadata": {
            "ticker": "MSFT",
            "doc_id": "mock_msft_10k_fy2025",
            "fiscal_year": 2025,
            "page_pdf": 11,
            "section": "Income Statements"
        }
    }
]

def build_context(results, max_tokens=500):

    sections = []
    citations = {}

    for result in results:

        # สร้าง Citation Label
        label = f"S{len(sections) + 1}"

        text = result["text"]
        section = f"[{label}]\n{text}"

        # ทดลองรวม Chunk ใหม่เข้ากับ Context เดิม
        candidate_context = "\n\n".join(
            sections + [section]
        )

        # TODO: ประมาณจำนวน Tokens ของ candidate_context
        tokens = estimate_tokens(candidate_context)

        # TODO: ถ้าเกิน max_tokens ให้ break
        if tokens > max_tokens:
            break

        # เพิ่มหลักฐานเมื่อไม่เกิน Budget
        sections.append(section)

        metadata = result.get("metadata", {})

        citations[label] = {
            "chunk_id": result["chunk_id"],
            "ticker": metadata.get("ticker"),
            "doc_id": metadata.get("doc_id"),
            "fiscal_year": metadata.get("fiscal_year"),
            "page_pdf": metadata.get("page_pdf"),
            "section": metadata.get("section")
        }

    context = "\n\n".join(sections)

    return context, citations

def select_chunks_by_budget(chunk_tokens, max_tokens):

    selected = []
    total_tokens = 0

    for i, tokens in enumerate(chunk_tokens):

        # TODO: ตรวจว่าถ้าเพิ่ม tokens แล้วจะเกิน Budget หรือไม่
        # ถ้าเกินให้ break
        if total_tokens + chunk_tokens[i] > max_tokens:
            break

        # TODO: เก็บ index ของ chunk ที่เลือกลงใน selected
        selected.append(i)

        # TODO: เพิ่ม tokens เข้า total_tokens
        total_tokens += tokens

    return selected, total_tokens

def estimate_tokens(text):
    return math.ceil(len(text) / 4)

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

    results = search(
        query,
        model,
        collection,
        top_k=5
    )

    context, citations = build_context(
        results,
        max_tokens=200
    )

    print("=== Context ===")
    print(context)

    print("\n=== Citations ===")
    print(json.dumps(citations, indent=2))

    print("\nRetrieved chunks:", len(results))
    print("Selected chunks:", len(citations))
    print("Estimated tokens:", estimate_tokens(context))


if __name__ == "__main__":
    main()
