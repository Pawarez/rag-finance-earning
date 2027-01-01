# การแบ่งงานในทีม (สรุปจาก Notion: Lab 01 และแผนภาพ architecture)

ทีม 2 คน ระยะเวลา 3–4 เดือน
- **ฮีโร่** (ชวัลวิทย์ พรสี่ภาค): เตรียมข้อมูล + ชุดคำถาม/เฉลย + วัดผลการค้น
- **เจ**: ค้นหา (indexing/retrieval) + ต่อ Qwen + วัดผลคำตอบและเวลา
- **ทำร่วมกัน**: ตรวจผลและวิเคราะห์จุดที่พลาด

> เวลาทำงานใน repo นี้: ถ้างานที่สั่งอยู่ในส่วนของอีกคน ให้ทำตามสัญญาไฟล์ (หัวข้อ "ไฟล์ที่ส่งต่อกัน")
> และห้ามเปลี่ยน schema ของไฟล์ส่งต่อโดยไม่บอกอีกฝ่าย
> รูปแบบไฟล์ฉบับเต็มอยู่ที่ [data_contract.md](data_contract.md) และ `schemas/` (ตรวจด้วย `python -m src.contracts.check`)

## งานตามขั้นใน architecture

| ขั้น | ผู้รับผิดชอบ | โค้ด / ไฟล์หลัก |
|---|---|---|
| SEC 10-K (ดาวน์โหลด + manifest) | ฮีโร่ | `scripts/download_10k.py`, `data/catalog/` |
| Document Processing (parse, แบ่ง Item, clean, table normalize) | ฮีโร่ | `src/ingestion/` |
| Chunking: naive (ชุด C) + table-aware (ชุด E) | ฮีโร่ | `src/ingestion/chunker.py`, `data/processed/chunks_{chunk_set}.jsonl` |
| JSONL: chunk_id / text / metadata + validate | ฮีโร่ | `src/ingestion/validate.py`, `schemas/chunk.schema.json` |
| Embedding (all-MiniLM-L6-v2, 384 มิติ) + ChromaDB | เจ | `src/indexing/` |
| BM25 + RRF (ชุด D) | เจ | `src/retrieval/` |
| Semantic Search + metadata filter + Top-K | เจ | `src/retrieval/` |
| Context Preparation + Qwen (ตอบพร้อมรหัสอ้างอิง เช่น [E1, E2]) + CLI | เจ | `src/generation/`, `src/rag_system.py`, `rag.py` |
| ชุดคำถาม + เฉลย (benchmark) | ฮีโร่ | `src/benchmark/build.py`, `data/benchmark/` |
| Retrieval metrics: Recall@5, Precision@5, MRR, ครบทุกปีไหม | ฮีโร่ | `src/evaluation/retrieval_metrics.py` |
| Generation metrics + เวลา/token | เจ | `src/evaluation/generation_metrics.py`, `src/evaluation/performance.py` |
| Error analysis (อ่านตารางผิด / ค้นไม่เจอ / ปีผิด / คำนวณผิด / อ้างผิด) | ร่วมกัน | `experiments/` |

## ไฟล์ที่ส่งต่อกัน

(รายละเอียดทุก field ดู [data_contract.md](data_contract.md) · schema ฝั่งฮีโร่ stable 1.0.0 · ฝั่งเจเป็นร่าง 0.2.0 รอเจยืนยัน)

**ฮีโร่ → เจ: `data/processed/chunks_{chunk_set}.jsonl`** หนึ่งบรรทัดต่อ chunk ([chunk.schema.json](../schemas/chunk.schema.json))
- ตาม Notion ต้องมี: chunk_id, doc_id, text, company, filing_year, fiscal_years, section, source_url, ตำแหน่งเริ่ม–จบในข้อความที่ clean แล้ว
- เพิ่มจากที่ตกลงภายหลัง: strategy (naive / table_aware), statement, unit, table_format
- ChromaDB รับ metadata แบบค่าเดี่ยวเท่านั้น ให้แปลง list เป็น flag ต่อปี เช่น `fy_2024: true`

**ฮีโร่ → เจ: `data/benchmark/`**
- `questions.jsonl`: question_id, question
- `gold.jsonl`: question_id, answerable, expected_answer, fiscal_years, unit, evidence_ids (+ question_type, answer_type, expected_value, tolerance ฯลฯ)
- `evidence.jsonl` + `evidence_map.jsonl`: ตารางจับคู่ evidence_id → chunk_ids แยกตามชุด chunk (naive / table-aware แต่ละรูปแบบ)

**เจ → ฮีโร่: `experiments/{run_id}/predictions.jsonl`** ([prediction.schema.json](../schemas/prediction.schema.json) · **ร่าง รอเจยืนยัน**)
- question_id, ranked_chunks, scores, raw_answer, cited_ids, input_tokens, output_tokens, retrieval_ms, total_ms
- รอบที่คุมงบ token เพิ่ม context_chunks และ context_tokens
- พร้อม `config.json` ของรอบนั้น ([run_config.schema.json](../schemas/run_config.schema.json) · **ร่าง รอเจยืนยัน**)

## แผน 14 วัน (Lab 01: Baseline C · Naive RAG)

| วัน | ฮีโร่ | เจ |
|---|---|---|
| 1–2 | ส่งตัวอย่าง 3 chunks + คำถาม 4 ข้อ | อ่านไฟล์ ทดสอบสร้างดัชนี |
| 3–4 | ส่ง Item 8 ที่ chunk แล้วทั้งชุด | สร้างดัชนี เช็กจำนวน chunk_id ไม่ซ้ำให้ตรงไฟล์ |
| 5–6 | จับคู่เฉลยกับหลักฐาน (evidence → chunk) | บันทึกผลค้น Top 5 · ดู 4 ข้อแรกด้วยกัน |
| 7–8 | เพิ่มคำถามเปลี่ยนสำนวน เทียบสองปี ปีที่ไม่มีข้อมูล + เฉลย | ทำ CLI ต่อ Qwen เก็บคำตอบดิบ |
| 9–10 | สลับกันรันจาก README ตรวจว่าไม่มีเฉลยหลุดใน prompt | (เหมือนกัน) |
| 11–14 | รันซ้ำด้วย config เดียวกัน ทำ scores.csv + เคสที่ผิด 2–3 ข้อ | (เหมือนกัน) |

จบ Lab 01 เมื่ออีกคนรันซ้ำได้ตั้งแต่สร้างดัชนีจนได้ตารางคะแนน และชี้ได้ว่าข้อที่ผิดพลาดที่การค้นหรือการตอบ

## หลัง Lab 01 (ชุดทดลอง A–E)
- A · SLM Only (ไม่แนบงบ) และ B · Full Table: เจ
- C · Naive RAG: baseline หลัก (ฮีโร่ทำ chunks, เจทำค้น+ตอบ)
- D · Hybrid RAG (BM25 + RRF): เจ
- E · Financial RAG (เก็บหัวตาราง + กรองปี): ฮีโร่ทำ chunks/metadata, เจทำ filter ฝั่งค้น
  (ฮีโร่เสนอแยกเป็น E1/E2/E3 เพื่อดูผลทีละปัจจัย รอตกลงกัน ดู [experiment_proposal.md](experiment_proposal.md))
- ทุกชุดใช้คำถาม งบ โมเดล และวิธีให้คะแนนเดียวกัน คุมงบ token ของ C–E ให้เท่ากัน

## สถานะฝั่งฮีโร่ตอนนี้
- เสร็จแล้ว: parser, แบ่ง Item, clean, chunk naive + table-aware 5 รูปแบบ, validate
- เสร็จแล้ว: `data/benchmark/` (questions + gold + evidence + evidence map), `retrieval_metrics.py` (คิดตามงบ token ได้แล้ว),
  schema + data contract, ตัวอย่าง 3 chunk (`data/samples/`) + คำถามนำร่อง 4 ข้อ (split = pilot)
- ข้อมูล: 10 บริษัท 30 เล่ม, 197 คำถาม (ตอบได้ 183), chunks naive 4,602 / table_aware_markdown 6,407
- รอเจ: ตรวจและยืนยัน schema ฝั่งเจ (run_config, prediction ร่าง 0.2.0 เพิ่ม field เรื่องงบ token) และข้อเสนอการทดลอง
- ชุด table_aware สร้างใหม่แล้ว (แก้หน่วยในหัวตาราง) รหัส chunk เลื่อน ถ้าเคยสร้างดัชนีไว้ต้องสร้างใหม่ ส่วน naive เหมือนเดิม
- รวมกับโค้ดเจแล้วบน branch `dev` ดู [integration_notes.md](integration_notes.md)
- ถัดไป: error analysis ร่วมกับเจ (Item 7 และคำถามเชิงข้อความพักไว้ก่อน)
