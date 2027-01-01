# Architecture

## Data boundaries

ระบบรับ financial chunks ที่ teammate เตรียมมาแล้วผ่าน JSONL และรักษา `chunk_id`, `doc_id`, `text` กับ metadata ไว้ตลอดการทำงาน `data/mock` เป็นชุดตัวอย่าง synthetic, `data/processed` เป็นจุดรับข้อมูลจริง และ ground truth เป็น input ของ evaluator เท่านั้น

## Indexing and query flow

```mermaid
flowchart LR
    subgraph Indexing
        A[Chunks JSONL] --> B[Loader and schema]
        B --> C[Embedder]
        C --> D[(Chroma)]
    end
    subgraph Answering
        Q[Question] --> E[Embedder]
        E --> F[Dense retriever]
        D --> F
        F --> G[Evidence context]
        Q --> G
        G --> H[Ollama LLM]
        H --> I[Answer and citations]
    end
    F --> J[Evaluator]
    I --> J
    K[Ground truth] --> J
```

ใช้ embedding model, preprocessing และ normalization ชุดเดียวกันกับ document และ query เพื่อให้ vector space สอดคล้องกัน Index manifest ควรบันทึก model ID/revision, dimension, normalization, distance metric และ hash ของ dataset ถ้า manifest ตรงกับ index เดิมให้เปิด index ได้เลย เมื่อข้อมูลหรือ embedding เปลี่ยนให้ rebuild collection ที่ระบุใน config และตรวจจำนวน records กับ unique IDs

## Module contracts (planned)

| Module | Input | Output |
| --- | --- | --- |
| loader | chunks JSONL path | validated chunks |
| embedder | string list | float32 matrix `(N, D)`; truncation report |
| vector_store | chunks and vectors | persistent collection; ranked lookup |
| dense | question, K | Ranked chunks with distance and metadata |
| prompt | question, ranked chunks, budget | prompt/context and evidence ID map |
| llm | prompt, configuration | structured answer, citation IDs, token counts and latency |
| retrieval_metrics | ranked IDs, ground truth, K | per-query metrics |
| generation_metrics | answer, resolved citations, ground truth | numerical and citation results |
| performance | stage timing, resource samples | measured runtime and RAM/VRAM |

Retrieval results ให้เก็บ rank เริ่มจาก 1, chunk ID, cosine distance (ค่ายิ่งต่ำยิ่งใกล้), text และ metadata ที่ครบถ้วน `doc_id` ต้องเดินทางไปกับ record ด้วย หาก Chroma version ที่ติดตั้งรองรับ scalar metadata เท่านั้น ให้ใช้ JSON string สำหรับ `fiscal_years` และ decode ตอนคืนผล หรือแปลงเป็น metadata ที่ filter ได้อย่าง lossless ใน Stage 10

Context builder กำหนด E1, E2, ... หลังเลือกหลักฐานและจัดการ budget แล้ว เก็บ `evidence_id → chunk_id → original metadata` สำหรับ citation และตรวจผลที่ LLM ตอบมา งานคำนวณทางการเงินของ baseline ให้ Qwen เป็นผู้ทำจาก context ส่วน Python ใช้คำนวณ expected values ในขั้น evaluation โดยแยกจาก runtime

## Resource targets

เริ่มด้วย MiniLM บน CPU และ Qwen ผ่าน local Ollama ตาม config ตั้งเป้าให้ใช้ evidence ตาม budget, จด input/output token count ที่ Ollama รายงาน และแยกเวลา indexing ออกจาก query latency วัด cold/warm runs แยกกัน และบันทึก RAM ของ Python และ Ollama, VRAM ของ GPU เมื่อมีเครื่องมือวัดที่รองรับ

## Extension points

Stage 09 เพิ่ม `sparse.py` และ `hybrid.py` โดยคืน result contract เดียวกับ dense Stage 10 เพิ่ม `reranker.py` และ `metadata_filter.py` ทีละวิธีเพื่อวัดผลเป็น ablation
