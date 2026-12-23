# Data Contract: ไฟล์ที่ส่งต่อระหว่างฮีโร่และเจ

เอกสารนี้กำหนดรูปแบบไฟล์ทุกไฟล์ที่ส่งต่อกันในโปรเจกต์ schema ฉบับที่เครื่องใช้ตรวจอยู่ใน [`schemas/`](../schemas/) (JSON Schema draft 2020-12)
ถ้าเอกสารนี้กับ schema ขัดกัน **ให้ถือ schema เป็นหลัก**

- Schema version ปัจจุบัน: ฝั่งฮีโร่ **1.0.0 (stable)** · ฝั่งเจ **0.2.0 (draft)**
- ผู้ดูแล: ฮีโร่ (ข้อมูล, benchmark, retrieval metrics) · เจ (predictions, run config)

> **สถานะของ schema** (field `x-status` ในไฟล์ schema)
> - `stable`: ฝั่งฮีโร่ (manifest, chunk, benchmark ทั้ง 4 ไฟล์) พร้อมใช้ เปลี่ยนตามกติกา SemVer ในหัวข้อ 2
> - `draft`: ฝั่งเจ (`run_config`, `prediction`) **ฮีโร่ร่างไว้เพื่อให้ retrieval_metrics อ่านได้ รอเจตรวจและยืนยัน**
>   field ที่มาจาก team.md: question_id, ranked_chunks, scores, raw_answer, cited_ids, input_tokens, output_tokens, retrieval_ms, total_ms
>   field ที่ฮีโร่เสนอเพิ่มและเจยังไม่ได้ตกลง: `context_chunks`, `error`, การส่ง ranked_chunks อย่างน้อย 10 อันดับ,
>   การแปลง [E1] เป็น chunk_id ใน cited_ids และ field ทั้งหมดของ config.json
>   **0.2.0 (23 ธ.ค. 2026)** เพิ่มส่วนของการคุมงบ token: `context_tokens`, `context_token_budget`, `budget_tokenizer`, `filter_ticker`, `filter_year` และชื่อชุด E1–E3
>   ทุก field ใหม่ไม่บังคับ ไฟล์ที่เขียนตามร่าง 0.1.0 ยังผ่านการตรวจ
>   เจแก้ได้เลย แล้วเปลี่ยนเป็น `stable` / 1.0.0 เมื่อตกลงกันแล้ว

---

## 1. ภาพรวม

```
SEC EDGAR ──download_10k.py──> data/catalog/manifest.jsonl + data/raw/
                │
                └─ src.ingestion.run ──> data/processed/chunks_{chunk_set}.jsonl  ──┐  (ฮีโร่ -> เจ)
                                         data/processed/dataset_info.json          │
                                                                                     ▼
                     src.benchmark.build ──> data/benchmark/questions.jsonl ──> [เจ: index + retrieve + Qwen]
                                             data/benchmark/gold.jsonl                     │
                                             data/benchmark/evidence*.jsonl                ▼
                                                                  experiments/{run_id}/config.json
                                                                  experiments/{run_id}/predictions.jsonl   (เจ -> ฮีโร่)
                                                                                     │
                     src.evaluation.retrieval_metrics <──────────────────────────────┘
```

| ไฟล์ | ผู้สร้าง | ผู้ใช้ | Schema |
|---|---|---|---|
| `data/catalog/manifest.jsonl` | ฮีโร่ | ฮีโร่ | [document.schema.json](../schemas/document.schema.json) |
| `data/catalog/companies.csv` | ฮีโร่ | ทั้งคู่ | หัวข้อ 3.3 |
| `data/processed/chunks_{chunk_set}.jsonl` | ฮีโร่ | **เจ** | [chunk.schema.json](../schemas/chunk.schema.json) |
| `data/processed/dataset_info.json` | ฮีโร่ | เจ | หัวข้อ 3.4 |
| `data/benchmark/questions.jsonl` | ฮีโร่ | **เจ** | [benchmark_question.schema.json](../schemas/benchmark_question.schema.json) |
| `data/benchmark/gold.jsonl` | ฮีโร่ | ฮีโร่ / เจ (ให้คะแนนคำตอบ) | [benchmark_gold.schema.json](../schemas/benchmark_gold.schema.json) |
| `data/benchmark/evidence.jsonl` | ฮีโร่ | ฮีโร่ | [benchmark_evidence.schema.json](../schemas/benchmark_evidence.schema.json) |
| `data/benchmark/evidence_map.jsonl` | ฮีโร่ | ฮีโร่ / เจ | [benchmark_evidence_map.schema.json](../schemas/benchmark_evidence_map.schema.json) |
| `experiments/{run_id}/config.json` | **เจ** | ฮีโร่ | [run_config.schema.json](../schemas/run_config.schema.json) **(ร่าง)** |
| `experiments/{run_id}/predictions.jsonl` | **เจ** | ฮีโร่ | [prediction.schema.json](../schemas/prediction.schema.json) **(ร่าง)** |

## 2. กติกาที่ใช้กับทุกไฟล์

1. **รูปแบบไฟล์**: JSON Lines (`.jsonl`) หนึ่ง object ต่อบรรทัด, UTF-8 ไม่มี BOM, ขึ้นบรรทัดด้วย `\n`
2. **ชื่อ field**: `snake_case` ภาษาอังกฤษ; วันที่เป็น `YYYY-MM-DD`; เวลาเป็น ISO 8601 UTC
3. **ID คงที่**: `doc_id`, `chunk_id`, `question_id`, `evidence_id` สร้างจากข้อมูลแบบ deterministic รันซ้ำได้ค่าเดิม ห้ามสุ่ม
4. **ไม่มี `null` ใน metadata ของ chunk**: field ที่ไม่มีค่าจะไม่ปรากฏ (ChromaDB ไม่รับ `null`) ส่วนไฟล์อื่นใช้ `null` ได้ตามที่ schema ระบุ
5. **Versioning (SemVer)**: เวอร์ชันอยู่ใน `x-version` ของ schema และใน `schema_version` ของ `dataset_info.json`
   - PATCH: แก้คำอธิบาย ไม่กระทบไฟล์
   - MINOR: เพิ่ม field แบบไม่บังคับ (โค้ดเดิมยังใช้ได้)
   - MAJOR: ลบ/เปลี่ยนชื่อ/เปลี่ยนชนิด field หรือเปลี่ยนรูปแบบ ID **ต้องบอกอีกฝ่ายก่อน** และอัปเดตเอกสารนี้
6. **ตรวจก่อนส่งทุกครั้ง**: `.venv\Scripts\python -m src.contracts.check` (หัวข้อ 6)

---

## 3. ฮีโร่ → เจ: Chunks

### 3.1 ชุด chunk (`chunk_set`)

หนึ่งไฟล์ต่อหนึ่งชุด: `data/processed/chunks_{chunk_set}.jsonl` และแนะนำให้ใช้ **1 collection ต่อ 1 ชุด** โดยตั้งชื่อ collection ตาม `chunk_set`

| chunk_set | ใช้ในชุดทดลอง | วิธี chunk |
|---|---|---|
| `naive` | **C** · Naive RAG, D · Hybrid | 200 token ซ้อน 30 token ตารางเป็นข้อความดิบ |
| `table_aware_markdown` | **E** · Financial RAG (ค่าหลัก) | ข้อความตัดตามย่อหน้า, ตารางตัดตามแถว + หัวตารางซ้ำทุก chunk, ตารางเป็น Markdown |
| `table_aware_sentence` | E (ทดลองรูปแบบตาราง) | แถวละประโยค เช่น `Total revenue was 245,122 for fiscal 2024 ...` |
| `table_aware_json` | E (ทดลองรูปแบบตาราง) | แถวละ JSON object |
| `table_aware_csv` | E (ทดลองรูปแบบตาราง) | CSV |
| `table_aware_flat` | E (ทดลองรูปแบบตาราง) | ข้อความแบนคั่นช่องว่าง |

ทุกชุดมีข้อความชุดเดียวกัน (Item 8 ของทุกเล่ม; NVIDIA ใช้ Item 15 เพราะ Item 8 มีแค่ประโยคอ้างอิง) และทุก chunk ไม่เกิน **256 token** ของ all-MiniLM-L6-v2 จึงไม่โดนตัดท้ายตอน embed

### 3.2 Chunk record

```json
{"chunk_id": "msft-10k-fy2024::item_8::table::0000",
 "text": "Microsoft Corporation (MSFT) Form 10-K fiscal year 2024 | INCOME STATEMENTS | USD (In millions, except per share amounts)\n| Item | 2024 | 2023 | 2022 |\n|---|---|---|---|\n| Revenue: |  |  |  |\n| Product | 64,773 | 64,699 | 72,732 |\n...",
 "metadata": {"doc_id": "msft-10k-fy2024", "ticker": "MSFT", "company": "Microsoft Corporation", "fiscal_year": 2024,
              "chunk_set": "table_aware_markdown", "strategy": "table_aware", "section": "item_8", "block_type": "table",
              "statement": "income_statement", "unit": "USD millions", "table_format": "markdown",
              "fiscal_years": "2024,2023,2022", "fy_2024": true, "fy_2023": true, "fy_2022": true,
              "char_start": 216831, "char_end": 217194, "n_tokens": 240, "...": "..."}}
```

**`chunk_id`** = `{doc_id}::{section}::{kind}::{NNNN}` เมื่อ kind ∈ `naive | text | table`
- ไม่ซ้ำภายในชุดเดียวกัน แต่ชุด table_aware ต่างรูปแบบกันใช้ ID รูปแบบเดียวกันได้ (คนละ collection)
- คีย์ที่ไม่ซ้ำทั้งระบบคือ `(chunk_set, chunk_id)`

**metadata** (ค่าเดี่ยวทั้งหมด ใส่ ChromaDB ได้ทันที)

| กลุ่ม | Field | ชนิด | บังคับ | ความหมาย |
|---|---|---|---|---|
| เอกสาร | `doc_id` | string | ✔ | `{ticker}-10k-fy{ปี}` เช่น `nvda-10k-fy2026` |
| | `ticker`, `company`, `cik` | string | ✔ | บริษัท (ชื่อตาม `companies.csv`) |
| | `sector`, `industry` | string | | กลุ่มอุตสาหกรรม |
| | `fiscal_year` | int | ✔ | ปีงบของ **เล่ม** = ปีของวันสิ้นปีบัญชี |
| | `period_end`, `filing_date` | date | ✔ | วันสิ้นปีบัญชี / วันยื่น |
| | `filing_year` | int | ✔ | ปีที่ยื่น |
| | `accession`, `form`, `source_url` | string | ✔ | อ้างอิง SEC (`form` = `10-K`) |
| ชุด | `chunk_set`, `strategy` | string | ✔ | ดูหัวข้อ 3.1 |
| ตำแหน่ง | `section`, `section_title` | string | ✔ / | Item เช่น `item_8` |
| | `block_type` | string | ✔ | `mixed` (naive) · `text` · `table` |
| | `chunk_index` | int | ✔ | ลำดับภายใน (เอกสาร, section) |
| | `page` | int | | เลขหน้าโดยประมาณ |
| | `block_start`, `block_end` | int | ✔ | ช่วง block ใน `data/interim/blocks/{doc_id}.jsonl` |
| | `char_start`, `char_end` | int | ✔ | ช่วงตัวอักษรใน `data/interim/clean_text/{doc_id}.txt` |
| ปี | `fiscal_years` | string | ✔ | ปีงบที่ chunk มีข้อมูล เช่น `"2024,2023,2022"` |
| | `fy_YYYY` | `true` | | flag ต่อปี (เทียบเท่า `fiscal_years`) ใช้กรอง |
| ตาราง | `statement` | string | ตาราง | `income_statement` · `comprehensive_income` · `balance_sheet` · `cash_flow` · `equity` · `other` |
| | `statement_title`, `note` | string | | ชื่อตาราง / หัวข้อ Note ตามต้นฉบับ |
| | `unit` | string | | หน่วยแบบสั้น เช่น `USD millions` ให้โค้ดใช้ ส่วนหน่วยเต็มตามต้นฉบับอยู่ในบรรทัดแรกของ `text` (ค่าต่อหุ้นเป็นดอลลาร์จริง) |
| | `table_format` | string | ตาราง | รูปแบบการเขียนตาราง |
| | `n_rows`, `row_start`, `row_end` | int | ตาราง | จำนวนแถวทั้งตาราง / ช่วงแถวที่อยู่ใน chunk |
| อื่น | `n_tokens` | int | ✔ | 1–256 ตาม tokenizer ของ MiniLM รวม [CLS]/[SEP] |

**วิธีตีความปี**
- ตาราง: `fy_YYYY` = ปีของคอลัมน์ในตาราง (งบกำไรขาดทุนมี 3 ปี งบดุลมี 2 ปี)
- ข้อความ / naive: ปีที่เอ่ยถึงในข้อความ (ช่วง fiscal_year-5 ถึง fiscal_year) ถ้าไม่เอ่ยเลยจะใช้ `fiscal_year` ของเล่ม
- chunk naive ที่ได้แถวตารางแต่ไม่ได้หัวคอลัมน์ปีจะมีแค่ปีของเล่ม นี่คือจุดอ่อนของ naive ที่การทดลองต้องการวัด จงใจไม่แก้

**`char_start` / `char_end`**: clean text ของทั้งเล่ม คือทุก block ต่อกันด้วย `\n\n` (ตารางเป็นข้อความดิบแถวละบรรทัด)
- naive: `clean_text[char_start:char_end] == text` เสมอ
- table_aware: ช่วงของแถวตารางหรือย่อหน้าต้นฉบับ (ข้อความใน chunk ถูกจัดรูปใหม่ จึงไม่เท่ากันตรงตัว)

**นำเข้า ChromaDB และกรอง**

สร้างดัชนีด้วย `src.pipeline` เท่านั้น อย่าทำเวกเตอร์จาก `text` ตรง ๆ เพราะต้องเติมชื่อบริษัทตอนทำเวกเตอร์ให้เหมือนกันทุกชุด ([เหตุผล](experiment_proposal.md#เติมชื่อบริษัทตอนทำเวกเตอร์))

```powershell
.venv\Scripts\python -m src.pipeline index --chunk-set table_aware_markdown
```

ตัวอย่างกรองบริษัท + ปี:

```python
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="data/index/chroma").get_collection("table_aware_markdown", embedding_function=None)
query = model.encode("Microsoft total revenue fiscal 2024", normalize_embeddings=True).tolist()
col.query(query_embeddings=[query], n_results=5,
          where={"$and": [{"ticker": "MSFT"}, {"fy_2024": True}]})
```

### 3.3 `data/catalog/companies.csv`

| คอลัมน์ | ตัวอย่าง | ความหมาย |
|---|---|---|
| `ticker` | `MSFT` | คีย์หลัก |
| `company` | `Microsoft Corporation` | ชื่อทางการ (ใช้ใน chunk) |
| `short_name` | `Microsoft` | ชื่อสั้น (ใช้ในคำถาม) |
| `cik` | `0000789019` | เลข SEC 10 หลัก |
| `sector`, `industry` | `Information Technology`, `Software` | กลุ่มอุตสาหกรรม |
| `phase` | `1` | เฟสของ scope (1 = MSFT/NVDA, 2 = Big Tech/Semis) |

### 3.4 `data/processed/dataset_info.json`

สรุปชุดข้อมูลที่สร้าง ได้แก่ `schema_version`, `generated_at`, config ที่ใช้, รายการเอกสาร (Item ที่หาเจอ, Item ที่ chunk, sha256 ต้นฉบับ) และแต่ละ chunk_set (`file`, `n_chunks`, `sha256`)
ใส่ sha256 ของไฟล์นี้ใน `config.json` ของรอบทดลอง (`chunks_dataset_sha256`) เพื่อยืนยันว่าทั้งสองคนใช้ข้อมูลชุดเดียวกัน
ใช้เทียบได้เมื่อส่งไฟล์เดียวกันให้กัน (zip) เท่านั้น เพราะข้างในมี `generated_at` ถ้าต่างคนต่างรัน pipeline ให้เทียบ `sha256` ของแต่ละ chunk_set ข้างในไฟล์แทน

---

## 4. ฮีโร่ → เจ: Benchmark (`data/benchmark/`)

> **กติกาสำคัญ**: เข้าระบบ RAG / prompt ได้แค่ `questions.jsonl` เท่านั้น
> `gold.jsonl`, `evidence.jsonl`, `evidence_map.jsonl` ใช้ตอนให้คะแนนเท่านั้น ห้ามใส่ใน prompt หรือ context

### 4.1 `questions.jsonl`
```json
{"question_id": "q-pilot-01", "question": "According to Microsoft's annual report, what was its total revenue for FY2024?"}
```
จงใจไม่มีประเภทคำถาม ปี หรือบริษัทแยกเป็น field ระบบต้องตีความเองจากคำถาม (การกรองปีของชุด E ต้องดึงปีจากข้อความคำถาม)

### 4.2 `gold.jsonl`
```json
{"question_id": "q-pilot-03", "split": "pilot", "question_type": "growth", "answerable": true,
 "answer_type": "percent", "expected_answer": "15.67%", "expected_value": 15.67,
 "expected_values": {"2023": 211915.0, "2024": 245122.0}, "unit": "percent",
 "tolerance": {"type": "relative", "value": 0.005}, "fiscal_years": [2023, 2024], "tickers": ["MSFT"],
 "metric": "revenue", "calculation": "(revenue[FY2024] / revenue[FY2023] - 1) * 100",
 "evidence_ids": ["ev-msft-fy2023-revenue", "ev-msft-fy2024-revenue"]}
```

| `question_type` | ตัวอย่างคำถาม | `answer_type` | ให้คะแนนด้วย |
|---|---|---|---|
| `lookup` | What was Microsoft's total revenue in fiscal year 2024? | `number` | `expected_value` ± tolerance |
| `change` | By how much did ... change from fiscal 2023 to fiscal 2024? | `number` | ผลต่าง (USD millions) |
| `growth` | By what percentage did ... grow ...? | `percent` | % |
| `margin` | What was NVIDIA's operating margin in fiscal 2025? | `percent` | % |
| `free_cash_flow` | What was ... free cash flow ...? | `number` | OCF − capex |
| `multi_year` | What was ... in each of fiscal years 2024, 2025 and 2026? | `number_list` | `expected_values` ทุกปี |
| `cross_company` | Which company reported higher ...: A or B? | `entity` | ชื่อบริษัทใน `expected_answer` |
| `unanswerable` | ... in fiscal 2014? / ...Oracle's revenue...? | `refusal` | ต้องตอบว่าไม่มีข้อมูล |

- **หน่วย**: เงินเป็น `USD millions` (เท่ากับตัวเลขในตาราง), EPS เป็น `USD per share`, อัตราส่วนเป็น `percent`
- **ความคลาดเคลื่อน**: `tolerance.value = 0.005` คือคำตอบถูกถ้า |คำตอบ − เฉลย| ≤ 0.5% ของ |เฉลย|
- **ถ้อยคำที่เปลี่ยน (23 ธ.ค. 2026)**: 7 ข้อของ Intel, Tesla, Meta และ Amazon เขียนใหม่ให้ตีความได้ทางเดียว `question_id` และเฉลยเหมือนเดิม แต่ sha256 ของ `questions.jsonl` เปลี่ยน ต้องรันผลใหม่
- **ที่มาของเฉลย**: ค่าเต็มจาก XBRL companyfacts ของ SEC ไม่ได้อ่านจากตาราง จึงตรวจย้อนได้
- **`split`**: `pilot` คือ 4 ข้อนำร่องของ MSFT สำหรับทดสอบ end-to-end ส่วนที่เหลือเป็น `main`

### 4.3 `evidence.jsonl` และ `evidence_map.jsonl`

- **evidence** = ตัวเลขหนึ่งค่า (บริษัท, ปีงบ, metric) พร้อมทุกตำแหน่งที่ค่านี้ปรากฏในตาราง เช่น กำไรสุทธิอยู่ทั้งในงบกำไรขาดทุน งบกำไรเบ็ดเสร็จ และงบกระแสเงินสด ทุกตำแหน่งนับเป็นหลักฐานที่ถูกต้อง
  - ช่องหนึ่งนับเมื่อป้าย inline XBRL ตรงกับเฉลย (รายการ งวด ค่า และเป็นยอดรวมทั้งบริษัท) หรือชื่อแถวตรงกับที่ถามในคอลัมน์ของปีนั้น เลขเท่ากันอย่างเดียวไม่นับ
- **evidence_map** = หนึ่งบรรทัดต่อ (evidence, chunk_set) บอก chunk ที่นับว่า "ค้นถูก"
  - table_aware: chunk ตารางที่มีแถวของตัวเลขนั้น (`row_start ≤ row_idx ≤ row_end`)
  - naive: chunk ที่ช่วงข้อความครอบตัวเลขนั้นทั้งตัว

```json
{"evidence_id": "ev-msft-fy2024-revenue", "chunk_set": "table_aware_markdown",
 "chunk_ids": ["msft-10k-fy2024::item_8::table::0000", "msft-10k-fy2025::item_8::table::0000", "..."]}
```

---

## 5. เจ → ฮีโร่: ผลการทดลอง (`experiments/{run_id}/`) · ร่าง 0.2.0 รอเจยืนยัน

> หัวข้อนี้ฮีโร่ร่างจากรายการ field ใน team.md เพื่อให้เขียน retrieval_metrics ได้ก่อน
> เจเป็นเจ้าของไฟล์เหล่านี้ ถ้าจะเปลี่ยนให้แก้ทั้ง schema และหัวข้อนี้ แล้วบอกฮีโร่ เพื่อแก้ `retrieval_metrics.py` ให้ตรงกัน

หนึ่งรอบทดลอง = หนึ่งโฟลเดอร์ ซึ่งต้องมี 2 ไฟล์

### 5.1 `config.json`
```json
{"run_id": "c_naive_k5", "experiment": "C", "chunk_set": "naive", "retriever": "dense",
 "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "top_k": 5, "metadata_filter": false,
 "llm_model": "qwen2.5:1.5b-instruct", "benchmark_split": "all",
 "chunks_dataset_sha256": "<sha256 ของชุด naive คัดลอกจากใน dataset_info.json>",
 "benchmark_sha256": "<sha256 ของ data/benchmark/questions.jsonl>", "created_at": "2026-12-22T10:00:00Z"}
```
บังคับ: `run_id`, `experiment` (A–E, E1–E3 หรือ lab01), `chunk_set` (null ได้สำหรับ A/B), `retriever`, `top_k`, `metadata_filter`, `benchmark_split`

**รอบที่คุมงบ token** ใส่ `context_token_budget` แล้วต้องมีอีก 3 field:
```json
{"run_id": "e3_header_year_b2048", "experiment": "E3", "chunk_set": "table_aware_markdown", "retriever": "hybrid_rrf",
 "top_k": 50, "metadata_filter": true, "filter_ticker": false, "filter_year": true,
 "context_token_budget": 2048, "budget_tokenizer": "Qwen/Qwen3.5-2B", "benchmark_split": "all"}
```
- `top_k` ในรอบแบบนี้คือจำนวนอันดับที่ดึงมาให้เลือกเติม ไม่ใช่จำนวนชิ้นใน prompt
- `metadata_filter` เป็น true เมื่อกรองบริษัทหรือกรองปีอย่างน้อยหนึ่งอย่าง
- งบ 2,048 และ Qwen 3.5 2B มาจาก config ของเจ ([`configs/rag.yaml`](../configs/rag.yaml))

### 5.2 `predictions.jsonl`: หนึ่งบรรทัดต่อหนึ่งคำถาม (ครบทุกข้อของ split ที่รัน)
```json
{"question_id": "q-pilot-01",
 "ranked_chunks": ["msft-10k-fy2024::item_8::table::0000", "msft-10k-fy2025::item_8::table::0000"],
 "scores": [0.83, 0.79],
 "context_chunks": ["msft-10k-fy2024::item_8::table::0000", "msft-10k-fy2025::item_8::table::0000"],
 "raw_answer": "Microsoft's total revenue for fiscal year 2024 was $245,122 million [E1].",
 "cited_ids": ["msft-10k-fy2024::item_8::table::0000"],
 "input_tokens": 612, "output_tokens": 21, "retrieval_ms": 14.2, "total_ms": 1830.5, "error": null}
```

| Field | บังคับ | หมายเหตุ |
|---|---|---|
| `question_id` | ✔ | ตรงกับ `questions.jsonl` |
| `ranked_chunks` | ✔ | chunk_id เรียงอันดับ ไม่ซ้ำ อยู่ใน `chunk_set` ของรอบ **ส่งอย่างน้อย 10 อันดับ** เพื่อให้คิด @1/3/5/10 ได้ครบ แม้ใส่ใน prompt แค่ top_k |
| `scores` | ✔ | ยาวเท่า `ranked_chunks` มากกว่า = เกี่ยวข้องกว่า |
| `retrieval_ms` | ✔ | เวลาค้น |
| `context_chunks` | รอบที่คุมงบ token | chunk ที่ใส่ใน prompt จริงตามลำดับ [E1], [E2], ... จำนวนไม่ต้องเท่ากันทุกข้อ แต่ต้องเป็นอันดับต้นของ `ranked_chunks` ต่อเนื่องกัน ห้ามข้ามชิ้น |
| `context_tokens` | รอบที่คุมงบ token | token ของ context จริง รวมป้าย [E1] และตัวคั่น ต้องไม่เกินงบ |
| `raw_answer` | รอบที่ต่อ LLM | คำตอบดิบ ไม่ตัดแต่ง |
| `cited_ids` | รอบที่ต่อ LLM | แปลง [E1] → chunk_id แล้ว |
| `input_tokens`, `output_tokens`, `total_ms` | รอบที่ต่อ LLM | ใช้วัด efficiency |
| `error` | | ข้อความ error ถ้าข้อนั้นล้ม |

ชุด A (SLM only) และ B (Full table) ไม่มีการค้น ให้ส่ง `ranked_chunks: []`, `scores: []`, `retrieval_ms: 0`

---

## 6. คำสั่ง

```bash
# ฮีโร่: สร้างข้อมูลใหม่ทั้งหมด (ต้องตั้ง SEC_USER_AGENT ก่อนโหลด)
python scripts/download_10k.py --years 3                 # ทุกบริษัทใน companies.csv
.venv\Scripts\python -m src.ingestion.run                # 10-K -> chunks
.venv\Scripts\python -m src.ingestion.validate           # token / ตัวเลขเทียบ XBRL
.venv\Scripts\python -m src.benchmark.build              # คำถาม + เฉลย + evidence map

# ทั้งคู่: ตรวจไฟล์ตาม contract (รวมผลรอบทดลองของเจ)
.venv\Scripts\python -m src.contracts.check
.venv\Scripts\python -m src.contracts.check --run experiments/c_naive_k5

# ฮีโร่: วัดผลการค้นของรอบทดลอง
.venv\Scripts\python -m src.evaluation.retrieval_metrics --run experiments/c_naive_k5
```

นิยาม retrieval metrics อยู่ที่หัวไฟล์ [`src/evaluation/retrieval_metrics.py`](../src/evaluation/retrieval_metrics.py):
Recall@k คิดระดับ evidence (คำถามสองปีเจอปีเดียว = 0.5), Precision@k, MRR, nDCG@k และ AllYears@k (ค้นเจอครบทุกปีที่คำถามต้องใช้หรือไม่)
รอบที่คุมงบ token จะได้คะแนน `@budget` เพิ่ม ซึ่งคิดจาก `context_chunks` ทุกชิ้น และ `retrieval_summary.json` มีกลุ่ม `multi_year` (คำถามที่ใช้หลายปี) แยกให้ทุกรอบ

### การส่งไฟล์
- `data/benchmark/`, `data/samples/`, `schemas/` อยู่ใน git
- `data/raw*`, `data/interim/`, `data/processed/` ไม่อยู่ใน git เพราะใหญ่และสร้างใหม่ได้
- เจได้ chunks ได้ 2 วิธี:
  1. รันคำสั่งข้างบนเอง (ต้องใช้ 10-K และ config ชุดเดียวกัน ตรวจด้วย sha256 ของแต่ละ chunk_set ใน `dataset_info.json`)
  2. ฮีโร่ zip โฟลเดอร์ `data/processed/` ส่งให้
- ตัวอย่างเล็กสำหรับทดสอบโค้ด: [`data/samples/chunks_sample.jsonl`](../data/samples/chunks_sample.jsonl) มี 3 chunk ที่เป็นหลักฐานของ `q-pilot-01`

## 7. ข้อจำกัดที่รู้แล้ว
- ข้อมูลปัจจุบันครอบคลุมเฉพาะ Item 8 (NVIDIA: Item 15) คำถามเชิงข้อความจาก Item 7 จะเพิ่มเมื่อ ingest Item 7 แล้ว: chunk schema ใช้ได้เลย แต่ schema ของ gold/evidence **ต้องขยาย** (ยังไม่มีชนิดคำถามเชิงข้อความ และ evidence บังคับตำแหน่งแถว/คอลัมน์ของตาราง) ต้องตกลงกับเจก่อนแก้
- ปีงบของแต่ละบริษัทจบไม่ตรงกัน (Microsoft มิ.ย., Apple ก.ย., NVIDIA ม.ค.) คำถามเทียบข้ามบริษัทจึงเทียบ "ปีงบเดียวกันตามชื่อ" ไม่ใช่ช่วงเวลาเดียวกัน
- companyfacts ไม่มีตัวเลขแยกส่วนงาน (dimension) benchmark จึงใช้เฉพาะตัวเลขระดับงบรวม
