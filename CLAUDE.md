# Financial RAG with Small Language Models (Senior Project)

ไฟล์นี้สรุปบริบทของ project ให้ Claude Code อ่านอัตโนมัติทุกครั้งที่เปิด session ในโฟลเดอร์นี้
รายละเอียดแผนเต็มอยู่ที่ `docs/plan.md` · คู่มืออธิบายงานฮีโร่ทีละขั้น `docs/hero_guide.md` · การแบ่งงานใน `docs/team.md` · รูปแบบไฟล์ส่งต่อใน `docs/data_contract.md` + `schemas/` · การรวมโค้ดกับเจ `docs/integration_notes.md`

## สื่อสาร
- ตอบและเขียนคอมเมนต์ในโค้ดเป็นภาษาไทย ให้อธิบายชัดว่าโค้ดแต่ละส่วนทำอะไร
- ทีม 2 คน: ฮีโร่ (Chawalwit Pornsipak / ชวัลวิทย์ พรสี่ภาค) ทำเตรียมข้อมูล + benchmark + retrieval metrics, เจ ทำ indexing + retrieval + Qwen + generation metrics
- ก่อนเริ่มงาน ให้อ่าน `docs/team.md` ว่างานนั้นเป็นของใคร และไฟล์ที่ส่งต่อกันมี schema อะไร ห้ามเปลี่ยน schema ไฟล์ส่งต่อโดยไม่บอกอีกฝ่าย
- ห้ามใส่อีเมลหรือ credential ในโค้ด ให้อ่านจาก environment variable (เช่น SEC_USER_AGENT)

## โจทย์วิจัยและวัตถุประสงค์
> การเก็บหัวตารางกับตัวเลขไว้ด้วยกันและกรองปีตามคำถาม ช่วยให้โมเดลเล็กดึงหลักฐานครบและตอบถูกขึ้นแค่ไหน เมื่อเทียบกับ RAG ทั่วไป ภายใต้งบ token เท่ากัน?

สร้างระบบ RAG ถาม-ตอบจากงบการเงิน 10-K ด้วย Small Language Model (Qwen) ที่รันบนเครื่องได้ แล้ววัดด้วยตัวเลขว่า
1. การเก็บหัวตาราง (ชื่องบ หน่วย ปี) ไว้กับตัวเลข ช่วยให้ดึงหลักฐานครบและตอบถูกขึ้นแค่ไหน
2. การกรองปีตามคำถาม ช่วยแค่ไหน และใช้คู่กับข้อ 1 แล้วเสริมกันไหม
3. ทั้งหมดเทียบกับ RAG ทั่วไปโดยให้งบ token ของ context เท่ากัน

- การตัด chunk เป็นแค่เครื่องมือของข้อ 1 ไม่ใช่ตัวโจทย์
- ตาราง 5 รูปแบบ (markdown / sentence / JSON / CSV / flat) เป็นการทดลองเสริม
- ข้อเสนอชุดทดลอง D, E1, E2, E3 อยู่ใน `docs/experiment_proposal.md` (ร่าง รอตกลงกับเจ)

## Architecture
SEC 10-K -> Document Processing -> Table-aware Chunking -> JSONL (chunk_id, text, metadata)
-> all-MiniLM-L6-v2 (vector 384 มิติ) -> ChromaDB -> Semantic Search (+ metadata filter) -> Top-K -> Context -> Qwen

## การตัดสินใจที่ตกลงแล้ว
- แหล่งข้อมูล: ไฟล์ HTML (inline XBRL) จาก SEC EDGAR เป็นหลัก ไม่ใช้ PDF; XBRL companyfacts ใช้ทำเฉลยตัวเลข
- โหลดด้วย `scripts/download_10k.py` (ไม่ต้องสมัคร แต่ต้องตั้ง User-Agent ชื่อ+อีเมล, ไม่เกิน 10 req/s)
- Section: เริ่มที่ Item 8 แต่ parser ต้องแบ่งทุก Item และเลือกผ่าน config ห้าม hardcode Item 8; ขอบเขตตอนนี้คือ Item 8 (NVIDIA ใช้ Item 15 ด้วย) ส่วน Item 7, 1A, 1 พักไว้ก่อน
- Chunking ทำ 2 แบบ schema เดียวกัน ต่างแค่ metadata.strategy
  - naive: 200 tokens overlap 30 (tokenizer ของ MiniLM)
  - table_aware: ข้อความตัดตามย่อหน้า, ตารางใส่ชื่องบ+หน่วย+หัวปีซ้ำทุกชิ้น ไม่ตัดกลางแถว (ยกเว้นแถวเดียวที่ยาวเกินชิ้น)
  - หัวตารางแสดงหน่วยเต็มตามต้นฉบับ (`unit_label`) ส่วน metadata `unit` เป็นแบบสั้น เช่น `USD millions`
  - ห้ามแก้วิธีตัดของ naive และคง `text_prefix: false` ไม่งั้นแยกผลการทดลองไม่ออก
  - ชื่อบริษัทเติมตอนทำเวกเตอร์เท่านั้น (`embedding.company_prefix` ใน configs/rag.yaml) เหมือนกันทุกชุด ห้ามเติมปี
  - ทุก chunk ต้อง < 256 tokens (MiniLM ตัดส่วนเกินทิ้งเงียบ ๆ)
- chunk_id คงที่ รันซ้ำได้ค่าเดิม เช่น `msft-10k-fy2026::item_8::table::0042`
- Metadata ต้องแบนก่อนเข้า ChromaDB (ไม่รับ list) เช่น `fy_2024: true`
- Scope: เฟส 1 MSFT+NVDA, เฟส 2 Big Tech/Semis 10 บริษัท x 3 ปี (รายชื่อใน data/catalog/companies.csv), เฟส 3 บริษัทนอกกลุ่ม 2-3 บริษัท
- ไฟล์ chunk ตั้งชื่อตามชุด: `chunks_{chunk_set}.jsonl` (naive, table_aware_markdown/sentence/json/csv/flat) ชุด E หลักคือ markdown
- schema ฝั่งฮีโร่ stable 1.0.0; schema ฝั่งเจ (run_config, prediction) เป็นร่าง 0.2.0 รอเจยืนยัน (เพิ่ม field เรื่องงบ token แบบไม่บังคับ) ห้ามเปลี่ยน schema ส่งต่อโดยไม่บอกอีกฝ่าย
- งบ context 2,048 token และโมเดล `qwen3.5:2b-q4_K_M` ตาม config ของเจ

## Environment และคำสั่ง
- ใช้ `.venv` ของโปรเจกต์ (torch ใน Python หลักของเครื่องโหลด fbgemm.dll ไม่ได้) ติดตั้งตาม `requirements.txt`
- torch เป็นรุ่น CUDA 12.4 สำหรับ RTX 3050 (VRAM 4GB)
- นับ token ด้วยไลบรารี `tokenizers` โดยตรง (`src/ingestion/tokenizer.py`) ไม่ต้อง import torch
- Claude รันคำสั่งที่มีอีเมลไม่ได้ (โดน privacy hook) ผู้ใช้ต้องรัน `scripts/download_10k.py` เองใน terminal
```
.venv\Scripts\python -m src.ingestion.run        # 10-K -> chunks (ทุกเล่มใน manifest)
.venv\Scripts\python -m src.ingestion.validate   # ตาราง (interim/blocks) เทียบ XBRL ทีละช่อง + chunk เทียบตาราง
.venv\Scripts\python -m src.benchmark.build      # คำถาม + เฉลย + evidence map -> data/benchmark/
.venv\Scripts\python -m src.contracts.check      # ตรวจทุกไฟล์ส่งต่อตาม schemas/ (+ --run experiments/xxx)
.venv\Scripts\python rag.py index                    # chunks -> ChromaDB (data/index/chroma)
.venv\Scripts\python rag.py run [--chunk-set naive] [--no-llm]   # ค้น + Qwen ครบทุกข้อ + ให้คะแนนการค้น -> experiments/dense/{ชุด}/{run_id}/
.venv\Scripts\python -m src.evaluation.retrieval_metrics --run experiments/xxx
```

## โครงโฟลเดอร์
```
data/catalog/   companies.csv, manifest.jsonl
data/raw/       10-K ต้นฉบับ (gitignored)
data/raw_xbrl/  companyfacts JSON (gitignored)
data/interim/   sections / blocks / facts ต่อเอกสาร
data/processed/ chunks_{chunk_set}.jsonl, dataset_info.json (gitignored สร้างใหม่ได้)
data/benchmark/ questions, gold, evidence, evidence_map (อยู่ใน git)
data/samples/   chunk ตัวอย่างสำหรับทดสอบโค้ด
schemas/        JSON Schema ของไฟล์ส่งต่อทุกไฟล์
scripts/        สคริปต์ดาวน์โหลด
src/ingestion/  parse_html, clean, sections, tables, chunker, xbrl, run, validate
src/benchmark/  build (สร้างชุดคำถามจาก XBRL)
src/evaluation/ retrieval_metrics
src/contracts/  check (ตรวจไฟล์ตาม schema)
src/indexing/   loader, embedder, vector_store, build (logic จากเจ)
src/retrieval/  dense
src/generation/ context (งบ token + ป้าย [S1]), llm (Ollama)
rag.py          ทางเข้าเดียว: index / ask / chat / run ตั้งค่าใน configs/rag.yaml
src/config.py   อ่าน config · src/rag_system.py ต่อทุกขั้นของ RAG · src/experiment.py รันทั้งชุดและบันทึกผล
                (อธิบายทีละขั้นใน docs/how_rag_works.md)
archive/retrieval/  ต้นฉบับการทดลองของเจ (ใช้ mock) เก็บไว้ ห้ามแก้หรือลบ
experiments/    ผลรอบทดลอง (อยู่ใน git)
configs/        ingestion.yaml (เลือก Item, fallback, stop_patterns, ขนาด chunk, รูปแบบตาราง), benchmark.yaml (metric, จำนวนคำถาม)
```

## ข้อควรระวังที่เจอแล้ว
- NVIDIA: Item 8 มีแค่ประโยคอ้างอิง งบจริงอยู่ใน Item 15
- ตัวเลขติดลบอยู่ในวงเล็บ `(247)`, `—` = 0, `$` แยกช่องกับตัวเลข
- 10-K หนึ่งเล่มมีงบ 3 ปี ระวังปีเลื่อน
- Microsoft มีหัวกระดาษ "PART II / Item 8" ซ้ำทุกหน้า ต้องลบก่อนแบ่ง Item ไม่งั้นหัวข้อปลอมเต็มไปหมด
- Item 15 ของ NVIDIA มี Exhibit Index ท้าย section ตัดทิ้งด้วย stop_patterns ใน config
- ประโยคใน Note ที่เอ่ยชื่องบ (เช่น "Consolidated Statements of Income include ...") ต้องไม่ถูกจัดเป็นงบหลัก
- companyfacts ไม่มีตัวเลขแยกส่วนงาน (dimension) ใช้ inline XBRL ในไฟล์ HTML ตรวจความถูกต้องของตารางแทน
- XBRL เก็บเงินจ่ายออกเป็นค่าบวก แต่งบพิมพ์ในวงเล็บ เครื่องหมายต่างกันแบบนี้ไม่ใช่ความผิดพลาด
