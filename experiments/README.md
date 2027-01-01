# ผลการทดลอง RAG

รันจากโฟลเดอร์หลักของโปรเจกต์ ถ้าใช้ Qwen ต้องเปิด Ollama ก่อน

```bash
python rag.py run --chunk-set sentence            # ค้น + Qwen ตอบ + ให้คะแนนการค้น
python rag.py run --chunk-set sentence --no-llm   # ค้นอย่างเดียว
python rag.py chat --chunk-set sentence           # ถามเอง ไม่บันทึกผล
```

- เลือกชุด chunk ได้: `naive`, `sentence`, `markdown`, `csv`, `json`, `flat`
- ในโหมด chat พิมพ์ `/reset` เพื่อเริ่มเรื่องใหม่ และ `exit` เพื่อออก คำถามต่อที่ขึ้นต้นด้วย `How about`, `What about`, `And` หรือ `แล้ว` จะต่อจากคำถามก่อนหน้า

## ผลอยู่ที่ไหน

`experiments/dense/{ชุด chunk}/{run_id}/`

| ไฟล์ | มีอะไร |
|---|---|
| `retrieval_summary.json` | คะแนนรวม ดูไฟล์นี้ก่อน |
| `retrieval_scores.csv` | คะแนนรายข้อ |
| `predictions.jsonl` | ผลค้นและคำตอบของแต่ละข้อ |
| `config.json` | ตั้งค่าอะไรไว้ตอนรัน |

- ผลหลักตอนนี้คือรอบที่ชื่อขึ้นต้นด้วย `dense_v2_`
- `archive/` เก็บผลรุ่นเก่า และรอบ `dense_sentence_20261225_..._llm` ที่หยุดกลางทาง (14 จาก 197 ข้อ ห้ามใช้เป็นผล)
- คะแนนวัดเฉพาะการค้น ยังไม่มีตัวให้คะแนนคำตอบ
