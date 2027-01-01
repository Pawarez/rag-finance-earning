# แผน project: Financial RAG กับ 10-K

## โจทย์วิจัย
> การเก็บหัวตารางกับตัวเลขไว้ด้วยกันและกรองปีตามคำถาม ช่วยให้โมเดลเล็กดึงหลักฐานครบและตอบถูกขึ้นแค่ไหน เมื่อเทียบกับ RAG ทั่วไป ภายใต้งบ token เท่ากัน?

- เครื่องมือ 2 อย่างที่ทดลอง: เก็บหัวตารางไว้กับตัวเลข (ผ่านการตัด chunk แบบ table-aware) และกรองปีตามคำถาม
- ขอบเขตตอนนี้: Item 8 (NVIDIA ใช้ Item 15 ด้วย) พัก Item 7, 1A, 1 ไว้ก่อน
- ตาราง 5 รูปแบบเป็นการทดลองเสริม

## Pipeline ที่ต้องสร้าง
1. Ingestion: download -> parse -> section split -> clean -> table normalize -> enrich metadata -> chunk (naive + table-aware) -> validate -> JSONL
2. Indexing: JSONL -> all-MiniLM-L6-v2 -> ChromaDB (แยก collection ตาม strategy)
3. RAG/Query: query embedding -> search + metadata filter (บริษัท/ปี) -> Top-K -> context -> Qwen ตอบพร้อมอ้าง chunk
4. Evaluation: ชุดคำถาม+เฉลย รันทุกการทดลองอัตโนมัติ ออกตารางผล
5. (ถ้ามีเวลา) Demo UI ด้วย Streamlit/Gradio

## ขั้นตอนเตรียมข้อมูล (ต่อ 1 เล่ม)
1. Download + ลงทะเบียนใน manifest (doc_id, ticker, CIK, FY, period_end, accession, url, sha256)
2. Parse HTML เป็นลำดับ block (ข้อความ / ตาราง)
3. แบ่งตาม Item ข้ามสารบัญ
4. Clean: header/footer, เลขหน้า, ย่อหน้าขาดข้ามหน้า
5. Table normalize: (x) -> -x, — -> 0, หาหัวปี หน่วย ชื่องบ
6. Enrich metadata: company, ticker, CIK, sector, fiscal_year, period_end, section, statement, unit, ตำแหน่งในเอกสาร
7. Chunk + chunk_id
8. Validate: ตารางเทียบ XBRL ทีละช่อง (ค่า เครื่องหมาย ปี หน่วย), แถวไม่หายหลังตัด, chunk_id ไม่ซ้ำ, ไม่เกิน 256 tokens
9. เขียน JSONL + flatten metadata

## การวัดผล
- ชุดคำถาม 100-200 ข้อ: ดึงตัวเลขตรง, เทียบหลายปี, คำนวณ (growth/margin), ข้ามบริษัท, ไม่มีคำตอบในข้อมูล
- เฉลยตัวเลขสร้างจาก XBRL อัตโนมัติ และระบุ chunk ที่ถูกต้องทุกข้อ
- Retrieval: หลักฐานครบทุกปี (AllYears), Recall@k, MRR, nDCG@k
- Generation: ตัวเลขถูก (±0.5%), faithfulness, อ้าง chunk ถูก, ตอบ "ไม่ทราบ" เมื่อไม่มีข้อมูล
- System: latency, RAM/VRAM, จำนวน token
- การทดลองหลัก (ร่าง รอตกลงกับเจ ดู `docs/experiment_proposal.md`): D = Hybrid + naive, E1 = เก็บหัวตาราง, E2 = กรองปี, E3 = ทั้งสองอย่าง โดยคุมงบ token ของ C–E ให้เท่ากัน
- การทดลองเสริม: รูปแบบตาราง 5 แบบ, งบ token หลายขนาด, ขนาด Qwen {0.5B,1.5B,3B,7B}

## ลำดับงานทั้ง project
1. Scope (บริษัท/ปี/Item) 2. เก็บข้อมูล 3. Ingestion 4. Indexing 5. ชุดคำถาม+เฉลย
6. ต่อ RAG กับ Qwen 7. รันการทดลอง 8. Error analysis 9. รายงาน + demo

## สถานะ
- [x] วางแผนและตัดสินใจเรื่อง scope / แหล่งข้อมูล
- [x] scripts/download_10k.py (ไม่ใส่ --tickers = ทุกบริษัทใน companies.csv)
- [x] โหลด 10-K เฟส 1: MSFT + NVDA x 3 ปี + companyfacts
- [x] โหลด 10-K เฟส 2: อีก 8 บริษัท x 3 ปี (รวมครบ 30 เล่ม)
- [x] parser HTML + section split (แบ่งทุก Item, เลือกผ่าน config, NVDA ใช้ Item 15 อัตโนมัติ)
- [x] clean (header/footer, เลขหน้า, ย่อหน้าข้ามหน้า) + table normalize (ชื่องบ, หน่วย, ปี, Note)
- [x] chunker naive + table-aware (ตาราง 5 รูปแบบ) ตาม schema `schemas/chunk.schema.json`
- [x] validate: ทุก chunk <= 256 tokens, chunk_id ไม่ซ้ำ, ตัวเลขงบหลักเทียบ inline XBRL, revenue เทียบ companyfacts
- [x] แก้คุณภาพชุด table-aware: หน่วยเต็มในหัวตาราง, ข้อความสั้น, ตารางที่ไม่มี chunk
- [x] validate เพิ่ม: ค่า/เครื่องหมาย/ปี/หน่วยทีละช่อง และแถวไม่หายหลังตัดทั้ง 5 รูปแบบ
- [x] retrieval_metrics, check และ schema ร่าง 0.2.0 รองรับงบ token (ทดสอบด้วยผลค้นสมมติ)
- [ ] ตกลงข้อเสนอการทดลองและยืนยัน schema ร่าง 0.2.0 กับเจ
- [x] ชุดคำถาม + เฉลย + evidence map (`src/benchmark/build.py` -> `data/benchmark/`)
- [x] retrieval metrics (`src/evaluation/retrieval_metrics.py`): Recall@k, Precision@k, MRR, nDCG@k, AllYears@k
- [x] data contract (`docs/data_contract.md`) + JSON Schema ทุกไฟล์ส่งต่อ + ตัวตรวจ `src/contracts/check.py`
- [x] (เจ) Indexing: JSONL -> all-MiniLM-L6-v2 -> ChromaDB แยก collection ตาม chunk_set
- [x] (เจ) ค้นแบบ dense กับข้อมูลจริงครบ 197 ข้อ + ต่อโค้ดเรียก Qwen (`src/rag_system.py`) ดู `docs/integration_notes.md`
- [x] ลง Ollama แล้วรัน naive RAG กับ Qwen จริงครบ 197 ข้อ เติมชื่อบริษัทตอนทำเวกเตอร์แล้ว (`experiments/archive/c_naive_company_dense_b2048/`)
- [ ] (เจ) Hybrid, กรองปี, generation metrics
- [ ] รันการทดลอง A–D, E1–E3, error analysis, รายงาน
- (พักไว้) เพิ่ม section item_7, item_1a, item_1 + คำถามเชิงข้อความ

คู่มืออธิบายทุกขั้นพร้อม diagram: `docs/hero_guide.md` · ปัญหาที่เจอและวิธีแก้ทั้งหมด: `docs/lessons_learned.md`

ผลการรันล่าสุด (จำนวน chunk, อัตราจับคู่ XBRL) ดูที่ `data/processed/dataset_info.json`
และ `data/interim/validation_report.json` หลังรัน pipeline
