# Resource-Efficient Financial RAG with Small Language Models

โครงการ Senior Project สำหรับ Financial Question Answering จาก SEC Form 10-K โดยเริ่มจาก Microsoft FY2024 Item 8 เป้าหมายคือศึกษาผลของวิธี Retrieval ที่แตกต่างกันต่อความถูกต้อง การใช้ทรัพยากร และความเร็วของระบบที่ใช้ Small Language Model บนเครื่องส่วนตัว

**สถานะปัจจุบัน — Session 1:** เตรียมโครงสร้าง, configuration, synthetic data, benchmark fixtures, Python environment และบทเรียนครบ 10 stages แล้ว ส่วน pipeline ยังเป็น TODO สำหรับผู้เรียนลงมือพัฒนาเอง เริ่มที่ [Stage 01](docs/learning_roadmap.md#stage-01--text-embedding) ก่อน

## Research objectives

- วัด Retrieval Accuracy และความครบถ้วนของหลักฐาน
- วัด Numerical Accuracy, Hallucination และ Citation Correctness ของคำตอบ
- วัด Input/Output Token Consumption, Retrieval Latency, End-to-End Latency และ Peak RAM/VRAM
- สร้าง Naive Dense RAG baseline ก่อนทดลอง Hybrid, Reranking และ Financial Structure-aware Retrieval

## Scope and responsibility

| ผู้รับผิดชอบ | ขอบเขตงาน |
| --- | --- |
| Teammate | Financial Document Processing, Parsing, Cleaning, Chunking, Metadata Extraction, verified Ground Truth |
| Retrieval owner | JSONL loading/validation, Text Embedding, Indexing, Retrieval, Context Preparation, Generation, Evaluation |

ใช้ JSONL chunks ที่ตกลงกับ teammate เป็น interface ระหว่างสองส่วน ตอนนี้เลือกใช้ synthetic fixture เพื่อฝึกทำงานได้โดยอิสระ ตัวเลขสมมติทั้งหมดมีไว้ทดสอบ software เท่านั้น

## Preliminary architecture

```mermaid
flowchart TD
    A[Processed JSONL chunks] --> B[Load and validate]
    B --> C[Sentence Transformer on CPU]
    C --> D[(Persistent Chroma index)]
    Q[User question] --> QE[Query embedding]
    QE --> R[Dense Top-K retrieval]
    D --> R
    R --> P[Context and evidence IDs]
    Q --> P
    P --> L[Ollama Qwen 3.5 2B]
    L --> O[Cited financial answer]
    R --> E[Retrieval evaluation]
    O --> G[Generation evaluation]
    GT[Evaluation-only ground truth] --> E
    GT --> G
```

รายละเอียดเพิ่มเติมอยู่ใน [architecture](docs/architecture.md)

## Directory structure

```text
retrieval/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── configs/baseline.yaml
├── data/
│   ├── mock/chunks.jsonl
│   ├── processed/
│   └── benchmark/{questions,ground_truth}.jsonl
├── src/
│   ├── loading/{schema,loader}.py
│   ├── embedding/embedder.py
│   ├── indexing/vector_store.py
│   ├── retrieval/{dense,sparse,hybrid,reranker,metadata_filter}.py
│   ├── generation/{prompt,llm}.py
│   ├── evaluation/{retrieval_metrics,generation_metrics,performance}.py
│   └── pipeline.py
├── storage/chroma/
├── experiments/{baseline,hybrid,reranking}/
├── tests/
└── docs/{architecture,learning_roadmap,experiments}.md
```

> **23 ธ.ค. 2026:** `src/` ในโฟลเดอร์นี้เป็นโครงเปล่าและถูกลบแล้ว โค้ดที่ใช้จริงอยู่ใน `src/` ที่ root ของ repo ดู [integration_notes.md](../docs/integration_notes.md)

เพิ่ม `__init__.py` ในแต่ละ Python package เพื่อให้ import เข้าใจง่าย, `.gitkeep` สำหรับ directory ที่ยังว่าง และ README ขนาดสั้นสำหรับสัญญาข้อมูลกับแบบฝึกหัดการทดสอบ `storage/chroma/`, model cache และ experimental results เป็นไฟล์ local ที่ Git จะ ignore

## Installation (Ubuntu/WSL)

ใช้ Python 3.14 ซึ่งมีอยู่ใน workspace นี้ สำหรับเครื่องอื่นให้เลือก Python ที่รองรับ wheel ของ PyTorch และ ChromaDB ตรวจสอบ [PyTorch installation](https://pytorch.org/get-started/locally/) และ [Sentence Transformers installation](https://sbert.net/docs/installation.html)

```bash
cd ~/projects/rag-finance/retrieval
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

เวอร์ชันใน `requirements.txt` เป็นเวอร์ชันที่ติดตั้งและตรวจ import แล้วใน workspace นี้ ถ้ามี `.venv` ที่เตรียมไว้แล้วให้ activate ได้ทันที RTX 3050 Laptop มี VRAM 4 GB จึงใช้ CPU embeddings และสงวน GPU สำหรับ Ollama ตามการตั้งค่า ให้เก็บ model cache ในเครื่อง หากต้องการให้ cache อยู่ในโปรเจกต์ที่ถูก ignore ให้ใช้ `export HF_HOME="$PWD/.cache/huggingface"` ก่อนโหลด model ครั้งแรก

ตรวจสอบ environment:

```bash
python -c "import torch, sentence_transformers, chromadb, numpy, pydantic, ollama; print(torch.__version__)"
python -m pytest -q
```

ก่อนเริ่ม benchmark ให้บันทึกเวอร์ชันทั้งหมด เช่น `python -m pip freeze > requirements.lock.txt` และบันทึก model revision/digest กับค่าตั้งต้นลงใน run manifest

เมื่อต้องทำ Stage 08 ให้เปิด Ollama (`ollama serve` หาก server ยังไม่ทำงาน) และเตรียม model:

```bash
ollama pull qwen3.5:2b-q4_K_M
ollama list
```

Stage 01–07 ใช้ได้โดยไม่ต้องเปิด Ollama

## Input data contract

หนึ่ง JSON object ต่อหนึ่งบรรทัดในไฟล์ JSONL ตัวอย่าง:

```json
{
  "chunk_id": "MOCK_MSFT_2024_001",
  "doc_id": "MOCK_MSFT_10K_2024",
  "text": "Microsoft reported total revenue of $250,000 million in FY2024.",
  "metadata": {
    "company": "Microsoft",
    "ticker": "MSFT",
    "filing_year": 2024,
    "fiscal_years": [2024],
    "section": "Item 8",
    "statement": "Income Statements",
    "source_url": "https://example.invalid/mock/msft-10k-2024#MOCK_MSFT_2024_001",
    "synthetic": true
  }
}
```

`chunk_id` ต้องไม่ซ้ำใน corpus, `text` เก็บเนื้อหาต้นฉบับตามที่รับมา, `fiscal_years` คือปีที่เกี่ยวข้องกับข้อมูลใน chunk ซึ่งอาจต่างจาก `filing_year` และ `statement` เป็น optional field สำหรับการทดลองในอนาคต Synthetic dataset ใช้ ID ที่ขึ้นต้น `MOCK_` และ URL สมมติ เมื่อได้รับ processed data จาก teammate ให้กำหนดไฟล์, collection และ ground truth คู่กันใน configuration ใหม่

## Execution (current session)

```bash
cd ~/projects/rag-finance/retrieval
source .venv/bin/activate
python main.py
python -m pytest -q
```

`main.py` แสดงข้อความ scaffold ready และ test ตรวจความสมบูรณ์ของ mock fixture เท่านั้น เริ่มแบบฝึกหัด Stage 01 โดยสร้าง `experiments/baseline/stage01_embeddings.py` ด้วยตนเอง แล้วรัน `python experiments/baseline/stage01_embeddings.py` เมื่อเขียนเสร็จ CLI สำหรับ index/search/evaluate/ask จะเพิ่มตามลำดับ stages

## Evaluation methodology

Benchmark mock ประกอบด้วย 13 questions (10 answerable, 3 unanswerable) ใน `data/benchmark/` ข้อมูล ground truth ใช้เฉพาะ evaluation และ join ด้วย `question_id` สำหรับคำถามหลายหลักฐานให้ตรวจทั้ง evidence recall และ complete evidence recall คำถาม unanswerable ให้ประเมินแยกจาก ranking metrics ของคำถามที่มี relevant chunks

เมื่อ Stage 06 พร้อมจะวัด Precision@K, Recall@K, Hit Rate@K, MRR@K, nDCG@K, Complete Evidence Recall และ latency แล้ว export per-question และ aggregate records เป็น JSONL/CSV เมื่อ Stage 08 พร้อมให้เพิ่ม numeric value/unit checks, evidence-supported claim checks, citation correctness, refusal accuracy และ resource metrics การทดลองจริงต้องใช้ verified data และ ground truth จาก teammate เดียวกันทุกวิธี

ดู [experiment plan](docs/experiments.md) สำหรับ protocol และรายการตัวแปรควบคุม

## Development roadmap

| Stage | Topic |
| --- | --- |
| 01 | Text Embedding |
| 02 | Sentence Transformers and reusable encoder |
| 03 | Cosine Similarity with NumPy |
| 04 | Chroma persistent vector index |
| 05 | Dense Top-K search |
| 06 | Retrieval Evaluation |
| 07 | Context Preparation |
| 08 | Grounded Generation with Ollama |
| 09 | BM25 and Hybrid Retrieval |
| 10 | Reranking and Metadata Filtering |

อ่าน [Learning Roadmap ภาษาไทย](docs/learning_roadmap.md) และทำ checklist ทีละ stage ก่อนเริ่ม stage ถัดไป
