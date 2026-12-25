# บันทึกการรวมโค้ดฮีโร่กับเจ (branch `dev`)

รวมเมื่อ 23 ธ.ค. 2026 จาก `hero-data-pipeline` (`1957251`) กับ `main` ของเจ (`057c73c`) ไม่มี conflict

**สรุป**
- **โค้ดที่เจทดลองไว้ไม่ถูกแก้** `retrieval/experiments/` และ `naive-rag/` เหมือนต้นฉบับทุกไฟล์
- **ลบ `retrieval/src/`** (22 ไฟล์) เพราะเป็นโครงเปล่าที่มีแต่ TODO และซ้ำกับ `src/` กู้คืนจาก git ได้ และเพิ่มหมายเหตุใน `retrieval/README.md` 1 จุด
- **schema ใช้ของฮีโร่** กฎใน `schemas/` ไม่เปลี่ยน
- **เฉลยส่วนหลักฐานปรับใหม่** (`evidence.jsonl`, `evidence_map.jsonl`) และเขียนคำถามที่กำกวม 7 ข้อใหม่ คำตอบใน `gold.jsonl` เหมือนเดิม
- logic ที่เจทดลองผ่านแล้ว ถูกนำมาเขียนเป็นไฟล์ใหม่ใน `src/` และต่อกับข้อมูลจริง
- **รันครบเส้นกับข้อมูลจริงแล้ว** ค้นและให้ Qwen ตอบครบ 197 ข้อ ไม่มีข้อที่ล้มเหลว แต่คำตอบส่วนใหญ่ยังไม่ถูก ดูหัวข้อ 7

## 1. ภาพรวม

```mermaid
flowchart LR
    A["chunks_*.jsonl<br/>(ฮีโร่)"] --> B["loader.py<br/>ตรวจ schema"]
    B --> C["embedder.py<br/>ข้อความเป็นเวกเตอร์"]
    C --> D["vector_store.py<br/>ChromaDB"]
    Q["questions.jsonl<br/>(ฮีโร่)"] --> E["dense.py<br/>ค้น 50 อันดับ"]
    D --> E
    E --> F["context.py<br/>เติมจนเต็ม 2,048 token"]
    F --> G["llm.py<br/>Qwen ผ่าน Ollama"]
    G --> H["predictions.jsonl<br/>config.json"]
    H --> I["retrieval_metrics.py<br/>(ฮีโร่)"]
    classDef hero fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef jay fill:#ffedd5,stroke:#c2410c,color:#111827
    class A,Q,I hero
    class B,C,D,E,F,G,H jay
```

สีฟ้าคือของฮีโร่ สีส้มคือ logic ของเจที่ย้ายมา ตัวที่ประกอบทั้งหมดคือ [`src/pipeline.py`](../src/pipeline.py)

## 2. ไฟล์ใหม่ มาจากไหน และต่างจากเดิมอย่างไร

ต้นฉบับอยู่ใน `retrieval/experiments/baseline/`

| ไฟล์ใหม่ | ต้นฉบับ | เหมือนเดิม | ที่เปลี่ยน |
|---|---|---|---|
| [`src/indexing/loader.py`](../src/indexing/loader.py) | `stage02_schema.py` | อ่านทีละบรรทัด, เช็กข้อความว่างและ ID ซ้ำ, บอกบรรทัดที่ผิด | ตรวจด้วย `schemas/chunk.schema.json` แทนคลาส `ChunkMetadata` |
| [`src/indexing/embedder.py`](../src/indexing/embedder.py) | `stage02_schema.py` | โมเดล MiniLM, เช็กความยาว, ปรับเวกเตอร์ให้ยาว 1 | เลือก GPU ได้, batch 2 เป็น 64, เติมชื่อบริษัทตอนทำเวกเตอร์ |
| [`src/indexing/vector_store.py`](../src/indexing/vector_store.py) | `stage04_vector_db.py` | ChromaDB แบบ cosine | ดูหัวข้อ 4 |
| [`src/retrieval/dense/retriever.py`](../src/retrieval/dense/retriever.py) | `stage05_dense_retrieval.py` | **logic ทั้งหมด** | แยกเป็น package และยัง import จาก `src.retrieval.dense` ได้ |
| [`src/generation/context.py`](../src/generation/context.py) | `stage07_context.py` | ป้าย [S1], เติมตามอันดับและหยุดเมื่อเกินงบ | นับ token ด้วย tokenizer ของ Qwen, เพิ่มลิงก์ SEC |
| [`src/generation/llm.py`](../src/generation/llm.py) | `stage08_generation.py` | **ข้อความ prompt ทุกตัวอักษร** | ใช้ค่าจาก config และเก็บจำนวน token |
| [`src/pipeline.py`](../src/pipeline.py) | `stage08_rag.py` | ลำดับการทำงานและหน้าตาผลลัพธ์ | มีคำสั่ง index / ask / run |
| [`configs/rag.yaml`](../configs/rag.yaml) | `retrieval/configs/baseline.yaml` | โมเดล, งบ 2,048, temperature 0, ปิด think | path, ชื่อ collection และ `top_k` |

`requirements.txt` เพิ่ม `pydantic`, `numpy`, `jsonschema`

## 3. schema ปรับอะไรบ้าง

schema ของเจบังคับ metadata 26 field ถ้าไม่ปรับ chunk ของฮีโร่ผ่าน 0 ชิ้น จึงเปลี่ยนฝั่งที่**อ่าน**ให้รับ schema ของฮีโร่ โดยไม่แปลงข้อมูล

| ของเจ | ของฮีโร่ที่ใช้แทน | หมายเหตุ |
|---|---|---|
| `doc_id` | `doc_id` | รูปแบบต่าง: `msft_10k_fy2026` เป็น `msft-10k-fy2026` |
| `ticker`, `cik`, `fiscal_year`, `chunk_index` | ชื่อเดิม | |
| `company_name` | `company` | |
| `form_type` | `form` | |
| `fiscal_year_end` | `period_end` | |
| `item` ("Item 8") | `section` ("item_8") | |
| **`section`** ("Income Statements") | **`statement_title`** และ `statement` | **ระวัง: `section` ชื่อเหมือนกันแต่ความหมายต่างกัน** |
| `chunk_type` | `block_type` | เจเก็บแถวละชิ้น ฮีโร่เก็บหลายแถวต่อชิ้น |
| `page_pdf`, `page_report` | `page` | เลขหน้าโดยประมาณจาก HTML ใช้แทนเลขหน้า PDF ไม่ได้ |
| `unit`, `scale`, `currency` | `unit` ("USD millions") | รวมเป็นค่าเดียว |
| `years_covered` (list) | `fiscal_years` และธง `fy_2024: true` | ChromaDB ของฮีโร่ใช้ค่าเดี่ยวเท่านั้น |
| `source_hash_sha256` | `accession`, `source_url` | ใช้ชี้กลับไปที่เอกสารต้นทาง |
| `parser_version` | `schema_version` ใน `dataset_info.json` | เก็บระดับชุดข้อมูล |
| `parent_chunk_id` | `block_start` | ชิ้นที่มี `doc_id` และ `block_start` ของตารางเดียวกันมาจากตารางเดียวกัน |
| `metric_key`, `row_group`, `is_total` | ไม่มี | หนึ่งชิ้นมีหลายแถว จึงระบุตัวชี้วัดเดียวไม่ได้ |
| `accounting_standard`, `accounting_basis`, `is_restated`, `note_refs` | ไม่มี | ยังไม่ได้ดึงจากเอกสาร |

ไฟล์อื่น:

| ของเจ | ที่ใช้ตอนนี้ |
|---|---|
| คำถาม: `query` + `relevant_chunk_ids` ในไฟล์เดียว | `questions.jsonl` มีแค่ `question` ส่วนเฉลยแยกไฟล์ |
| ผลประเมิน: `stage06_dense_baseline.json` | `config.json` + `predictions.jsonl` ตามร่าง 0.2.0 |

## 4. ส่งผลต่อโค้ดอย่างไร

| สิ่งที่เปลี่ยน | ผลต่อโค้ด |
|---|---|
| metadata เป็น dict | เขียน `c.metadata["ticker"]` แทน `c.metadata.ticker` |
| ไม่มี `metric_key` | ค้นหรือกรองด้วย `metric_key` ไม่ได้ |
| `section` เปลี่ยนความหมาย | ถ้าจะกรองเฉพาะงบกำไรขาดทุน ให้ใช้ `statement == "income_statement"` |
| metadata เป็นค่าเดี่ยวทั้งหมด | ใส่ ChromaDB ได้ทันที ไม่ต้องใช้ `stage04_update_metadata.py` |
| ข้อมูลจริงมีหลายพันชิ้น | ChromaDB รับได้ครั้งละ 5,461 ชิ้น จึงแบ่งใส่ (markdown มี 6,407) |
| มีข้อมูลหลายชุด | แยก collection ตามชื่อชุด แทน `financial_baseline` อันเดียว |
| ข้อมูลอาจถูกสร้างใหม่ | ดัชนีจำ sha256 ของไฟล์ ถ้าไม่ตรงจะไม่ยอมค้นและบอกให้สร้างใหม่ |
| นับ token | `ตัวอักษร ÷ 4` นับต่ำกว่าจริงใน 44% ของชิ้น จึงใช้ tokenizer จริง |
| งบ context | ใช้ 2,048 จาก `baseline.yaml` ค่า 200 ใน `stage08_rag.py` น้อยไป: สุ่ม naive 500 ชิ้น มี 371 ชิ้นใส่ไม่ได้แม้ชิ้นเดียว |
| ดัชนี ChromaDB ค้นแบบประมาณ | ค่าเริ่มต้นพลาดบางชิ้น จึงตั้ง `ef_construction` 400, `ef_search` 1000, `max_neighbors` 32 ใน `vector_store.py` ผลค้นจึงตรงกับการเทียบทุกชิ้น |
| `top_k` 5 เป็น 50 | ถ้าดึงแค่ 5 ชิ้น งบ 2,048 จะไม่เต็มและเทียบสองชุดไม่ได้ ตัวกำหนดจำนวนชิ้นจึงเป็นงบ |
| ให้คะแนน | ใช้ `retrieval_metrics.py` ของฮีโร่ เพราะตัวเลขเดียวกันอยู่ในหลายเล่ม เจอชิ้นใดก็พอ ส่วน `stage06` นับว่าต้องเจอทุกชิ้น |

ไฟล์ `stage01`–`stage08` เดิมยังใช้กับ mock ได้เหมือนเดิม แต่อ่านข้อมูลจริงของฮีโร่ไม่ได้

## 5. วิธีรัน

ใช้ `python rag.py naive` หรือ `python rag.py sentence --llm` เพื่อรันพร้อมวัดผลการค้น ดู [ตำแหน่งผลทดลอง](../experiments/README.md) ส่วนคำสั่งแบบกำหนดชื่อรอบเองใช้ตามด้านล่าง

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.pipeline index --chunk-set naive
.venv\Scripts\python -m src.pipeline ask "What was Microsoft's total revenue in FY2025?" --chunk-set naive
.venv\Scripts\python -m src.pipeline run --retriever dense --chunk-set naive --run-id c_naive_company_dense_b2048
.venv\Scripts\python -m src.contracts.check --run experiments/c_naive_company_dense_b2048
.venv\Scripts\python -m src.evaluation.retrieval_metrics --run experiments/c_naive_company_dense_b2048
```

- ใส่ `--no-llm` หลัง `ask` หรือ `run` เพื่อค้นอย่างเดียว ไม่ต้องมี Ollama
- `index`, `ask` และ `run` ใช้ `retrieval.method` และ `retrieval.chunk_set` ใน `configs/rag.yaml` (ค่าเริ่มต้น `dense` และ `sentence`) โดย `--retriever` และ `--chunk-set` มีผลเฉพาะคำสั่งนั้น
- เลือกชุดข้อมูลด้วย `naive`, `sentence`, `json`, `markdown`, `csv` หรือ `flat` (plain text) ชื่อเต็มเดิม เช่น `table_aware_sentence` ยังใช้ได้ ระบบใช้ชื่อเต็มกับดัชนีและไฟล์ผลเสมอ
- ขณะนี้รองรับ Dense เท่านั้น หากเลือก Hybrid หรือเปิดการกรองหรือการจัดอันดับใหม่ ระบบจะแจ้งข้อผิดพลาดก่อนเริ่มงาน
- ต้องมี `data/processed/` ก่อน ไฟล์นี้ไม่อยู่ใน git เจต้องรับ zip จากฮีโร่หรือสร้างเอง

### ต้องลงอะไรเพื่อให้ Qwen ตอบได้

เครื่องฮีโร่ลงครบแล้ว เครื่องอื่นต้องลงตามนี้:

| ต้องลง | ขนาดดาวน์โหลด | วิธี |
|---|---|---|
| Ollama สำหรับ Windows | ราว 2.1 GB | ตัวติดตั้งจาก https://ollama.com/download |
| โมเดล `qwen3.5:2b-q4_K_M` | ราว 1.9 GB | `ollama pull qwen3.5:2b-q4_K_M` |

Python package ลงครบแล้วใน `.venv` ไม่ต้องใช้ WSL หรือ Python 3.14 แบบเครื่องเจ

## 6. ทดสอบอะไรแล้ว

| ทดสอบ | ผล |
|---|---|
| ผลค้น 40 ข้อ, prompt และ context เทียบกับโค้ดต้นฉบับของเจ | ตรงกัน |
| ดัชนีเทียบกับการค้นแบบเทียบทุกชิ้น (10 อันดับแรก) | ตรงครบ 197 / 197 ข้อ ทั้ง naive และ markdown |
| รัน 197 ข้อ แล้วตรวจ schema และงบ token | ผ่าน |
| เส้นทางเรียก Ollama รวมกรณีเรียกแล้วล้มเหลว | ผ่าน (กรณีล้มเหลวทดสอบด้วย Ollama จำลอง) |
| รันกับ Qwen จริงครบ 197 ข้อ | ล้มเหลว 0 ข้อ |
| prompt ยาวสุด + คำตอบ 512 token | 2,653 ไม่เกินหน้าต่าง 4,096 |
| test เดิมของเจ (`retrieval/tests`) | ผ่าน |

## 7. ผลรอบแรกกับข้อมูลจริง

ระบบคือ naive RAG (ชุด C): ค้นด้วยความหมายอย่างเดียว (dense) งบ 2,048 token รันสองรอบ ต่างกันแค่การเติมชื่อบริษัทตอนทำเวกเตอร์ ([เหตุผล](experiment_proposal.md#เติมชื่อบริษัทตอนทำเวกเตอร์))

| รอบ | ผลอยู่ใน |
|---|---|
| ก่อนเติมชื่อ | `experiments/archive/c_naive_dense_b2048/` (`company_prefix: false`) |
| **หลังเติมชื่อ (ใช้รอบนี้เป็นตัวฐาน)** | `experiments/archive/c_naive_company_dense_b2048/` |

คำถามที่กำกวม 7 ข้อถูกเขียนใหม่หลังรอบแรก รอบหลังเติมชื่อใช้ข้อสอบฉบับใหม่แล้ว ส่วนโฟลเดอร์ของรอบก่อนเติมชื่อยังเป็นข้อสอบฉบับเก่า

### ค้นเจอไหม

ทุกช่องวัดด้วยข้อสอบฉบับใหม่ คิดจากคำถามที่ตอบได้ 183 ข้อ ชุด markdown เป็นการลองค้นเพื่อเทียบ ยังไม่ได้ให้ Qwen ตอบ และไม่ได้เก็บใน repo

| | naive ก่อน | naive หลัง | markdown ก่อน | markdown หลัง |
|---|---|---|---|---|
| Recall@budget | 0.182 | **0.367** | 0.415 | 0.383 |
| AllYears@budget | 0.202 | **0.388** | 0.459 | 0.415 |
| AllYears เฉพาะคำถามหลายปี (51 ข้อ) | 0.098 | **0.275** | 0.275 | 0.235 |
| ชิ้นใน context ที่เป็นบริษัทที่ถาม | 60% | 97% | 96% | 98% |

- **naive ดีขึ้นชัดเจน** Recall เพิ่ม 0.185 (ช่วงความเชื่อมั่น 95%: 0.119 ถึง 0.252)
- **ยังไม่เห็นความต่างของสองชุดในการค้นแบบ dense** markdown ลบ naive หลังเติมชื่อ = 0.016 (−0.048 ถึง 0.079) ข้อได้เปรียบเดิมของ markdown ส่วนใหญ่จึงน่าจะมาจากชื่อบริษัทในหัวตาราง ไม่ใช่หน่วยหรือปี
- markdown ลดลงเล็กน้อย ยังไม่ได้หาสาเหตุ แต่คงวิธีเดียวกันไว้ทุกชุดเพื่อให้เทียบได้
- **หลักฐานมักถูกค้นเจอแต่อันดับไม่ดีพอ** ของ naive อยู่ใน 50 อันดับแรก 86% และของ markdown 65% แต่เข้างบแค่ 37% และ 38% Hybrid และ reranking จึงน่าลองต่อ

### Qwen ตอบถูกไหม

**ยังไม่มีตัวให้คะแนนคำตอบ** ด้านล่างเป็นการตรวจคร่าว ๆ: ให้สคริปต์หาข้อที่มีเลขเฉลยอยู่ในคำตอบ แล้วอ่านเอง ห้ามใช้เป็นผลการทดลอง

| | ก่อน | หลัง |
|---|---|---|
| ตอบถูกครบ (จาก 183 ข้อ) | 5 | 16 และอีก 2 ข้อที่ตอบขัดกันเองแต่จบด้วยเลขถูก |
| คำถามเลขเดียวที่หลักฐานครบ (จาก 163 ข้อ) | 21 | 55 |
| ในกลุ่มหลักฐานครบ ตอบถูกชัดเจน | 3 | 13 |
| มีคำตอบ แต่ Qwen บอกว่าข้อมูลไม่พอ (นับจากคำในคำตอบ) | ราว 129 | ราว 143 |
| ไม่มีคำตอบในเอกสาร และ Qwen บอกว่าไม่มี (จาก 14 ข้อ) | 14 | 14 |

ปัญหาที่ยังเหลือ:
- **Qwen ไม่รู้ว่าชิ้นไหนเป็นของบริษัทไหน** ชื่อบริษัทถูกเติมแค่ตอนทำเวกเตอร์ ข้อความที่ Qwen อ่านบอกชื่อบริษัทแค่ 144 จาก 1,381 ชิ้น บางคำตอบจึงบอกว่าไม่รู้ว่าเอกสารเป็นของใคร
- **หยิบผิดปี** เช่น เงินสด NVIDIA FY2024 ตอบ 8,589 ล้าน ซึ่งเป็นของ FY2025
- **หน่วยผิด** รายได้ NVIDIA FY2025 ตอบ $130.5 million แทน $130,497 million

| ต่อข้อ (รอบหลัง) | ค่า |
|---|---|
| token ที่ส่งเข้า Qwen (รวมคำสั่งและคำถาม) | เฉลี่ย 2,016 |
| token ที่ตอบ | เฉลี่ย 216 และชนเพดาน 512 จำนวน 12 ข้อ |
| เวลารวม (RTX 3050) | ค่ากลาง 3.1 วินาที, 95% ของข้อไม่เกิน 6.1 วินาที |
| คำตอบที่มีอ้างอิง | 124 จาก 197 ข้อ |

รันซ้ำแล้วได้ผลเดิม: 190 ข้อที่คำถามไม่เปลี่ยน ได้คำตอบเหมือนรอบก่อนทุกตัวอักษร

ยังสรุปโจทย์วิจัยจากผลนี้ไม่ได้ เพราะมีแค่ชุด C ต้องเทียบ D, E1, E2, E3 ก่อน

## 8. เรื่องที่ยังต้องทำหรือตกลงกัน

1. ตัวให้คะแนนคำตอบ (generation metrics)
2. ตกลงว่าจะใส่ชื่อบริษัทที่ป้ายแหล่งอ้างอิงใน prompt ไหม เช่น `[S1] Microsoft Corporation (MSFT)` ถ้าใส่ ต้องใส่เหมือนกันทุกชุดและรันตัวฐานใหม่
3. Hybrid (BM25) และการกรองปี
4. เจยืนยัน `top_k` 50 และร่าง schema 0.2.0 เหตุผลและผลวัดของ 50 อยู่ใน [experiment_proposal.md](experiment_proposal.md)
