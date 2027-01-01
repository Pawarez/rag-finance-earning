# Research experiments

แผนการทดลองนี้เป็น protocol ที่จะพัฒนาตาม roadmap ปัจจุบันยังไม่มีผล benchmark จากระบบนี้

## Main experiments

| Experiment | Input to the same generative model | Planned method | สถานะ |
| --- | --- | --- | --- |
| A | Question only | LLM only | Planned |
| B | Question + complete selected financial table | Full table supplied from verified snapshot | Planned |
| C | Question + Top-5 dense chunks | MiniLM + Chroma cosine | Baseline to implement, Stages 01–08 |
| D | Question + Top-5 fused chunks | Dense + BM25 + RRF | After C is evaluated |
| E | Question + finance-optimized evidence | Financial structure-aware optimization | After ablations |

A–E ใช้ Qwen รุ่นและ quantization เดียวกัน temperature 0 ใช้คำถามเดียวกันและข้อมูล snapshot เดียวกันเท่าที่ทำได้ คำสั่งพื้นฐานสำหรับ answer format และ uncertainty เหมือนกัน ปรับเฉพาะส่วนที่เกี่ยวข้องกับการมีหลักฐานของแต่ละ condition Experiment B กำหนดตารางเต็มล่วงหน้าตาม task และใช้ snapshot ที่ teammate ส่งมา ถ้าเกิน context window ให้บันทึกและกำหนด protocol การจัดการล่วงหน้า ห้ามเลือกตารางจาก ground truth โดยแอบส่งคำตอบให้ระบบ

## Ablation experiments

| Variable | Conditions to compare |
| --- | --- |
| Metadata filtering | Dense C vs dense + company/year/section filter |
| Reranking | Dense C vs Top-20 candidates reranked to Top-5 |
| Top-K | 1, 3, 5, 10 (bounded by corpus size) |
| Embedding model | MiniLM vs one specified alternative, rebuild index for each |
| Context format | Same facts/evidence order as text lines vs financial table |

เปลี่ยนตัวแปรทีละตัว ประเมิน metadata filtering และ reranking แบบอิสระก่อนนำมารวมใน E บันทึกกรณีที่ filter ตัด relevant chunk ออกและ candidate recall ก่อน reranking

## Measurement plan

- Ranking evaluation บนคำถามที่มีหลักฐานเท่านั้น ใช้ binary relevance ใน mock และสูตรที่กำหนดใน Stage 06 บันทึก cut-off K ร่วมกับคะแนน
- คำถาม unanswerable แยกประเมินการ abstain ใน Stage 08 และเก็บ retrieval scores เพื่อพิจารณา threshold บนชุด tuning ที่แยกจากชุดทดสอบ
- Numerical Accuracy เปรียบเทียบคำตอบ, unit และ tolerance ที่กำหนดไว้ล่วงหน้า รองรับผลคำนวณ growth/margin ด้วย expected values ที่ตรวจจาก source ใน evaluation
- Citation Correctness ตรวจการอ้างอิงว่า evidence ID มีจริง resolve เป็น source ได้ และหลักฐานรองรับ claim ใช้ manual review จาก annotation ของ teammate สำหรับข้อสรุปที่ semantic check ไม่พอ
- Hallucination หรือ unsupported claim rate = จำนวน claims ที่หลักฐานไม่รองรับ / จำนวน claims ที่ประเมินได้ บันทึก denominator และกรณีไม่มี claim แยก
- Input/output token consumption ใช้ `prompt_eval_count` และ `eval_count` จาก Ollama พร้อมบันทึก evidence budget estimate
- Retrieval latency ใช้ `time.perf_counter()` ตั้งแต่เริ่ม encode query จนได้ ranked results แยก indexing/model load และ context building ออกจาก retrieval; end-to-end เริ่มรับคำถามจนได้คำตอบและ citations ใช้ median, p95 และจำนวน runs
- Resource consumption เก็บ baseline และ peak RSS ของ Python/Ollama ด้วย sampling interval คงที่ และ GPU VRAM จากเครื่องมือที่ใช้ได้ เช่น `nvidia-smi` พร้อมรายงานข้อจำกัดของการ sample ใน WSL

## Reproducibility and outputs

บันทึก run ID, timestamp, dataset hash, benchmark hash, source snapshots, config, package versions (`pip freeze`), model revision และ Ollama model digest, CPU/GPU/RAM/OS, seed ถ้าใช้, warm-up และจำนวนรอบ วัดทุกวิธีด้วย protocol เดียวกัน ใช้ validation/tuning แยกจาก final test หากต้องปรับ threshold หรือ hyperparameters

Planned files ภายใน `experiments/<method>/results/<run_id>/`:

| File | Contents |
| --- | --- |
| `manifest.json` | configuration, hashes, environment, model versions |
| `retrieval_per_question.jsonl` and `.csv` | question ID, ranked chunk IDs/scores, metrics, latency |
| `retrieval_aggregate.jsonl` and `.csv` | mean metrics, latency distribution, counts by category |
| `generation_per_question.jsonl` and `.csv` | answer, cited IDs, correctness, token counts, latency |
| `generation_aggregate.jsonl` and `.csv` | answer/abstention/citation rates and resource summaries |

ให้ encode list columns เป็น JSON string ใน CSV เพื่อเก็บข้อมูลครบ ตัวเลขทั้งหมดใน output ต้องมาจาก experiment จริงหรือ annotation ที่ตรวจได้ และแยก mock runs ออกจาก verified research runs

## Documentation

- [Ollama generation API](https://docs.ollama.com/api/generate)
- [Python high-resolution timing](https://docs.python.org/3/library/time.html#time.perf_counter)
- [psutil](https://psutil.readthedocs.io/en/latest/)
- [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/)
