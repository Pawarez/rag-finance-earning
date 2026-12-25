# ผลการทดลอง RAG

หากต้องการถามเอง ให้เปิด Ollama แล้วรัน `python rag.py sentence --chat` หรือ `python rag.py naive --chat` พิมพ์ `/reset` เพื่อล้างคำถามล่าสุด หรือ `exit` เพื่อออก โหมดนี้ไม่รัน Benchmark และไม่บันทึกผลลง `experiments/`
คำถามต่อที่เริ่มด้วย `How about`, `What about`, `And` หรือ `แล้ว` จะให้ Qwen ขยายจากคำถามล่าสุดและแสดงคำค้นก่อนดึงหลักฐานใหม่

รันจากโฟลเดอร์หลักของโปรเจกต์ คำสั่งสั้นจะตั้งชื่อรอบตามวันเวลาและวัด Retrieval ให้อัตโนมัติ

```bash
python rag.py naive
python rag.py sentence
python rag.py sentence --llm
```

เลือก `naive`, `sentence`, `markdown`, `csv`, `json` หรือ `flat` ได้ ใช้ `--llm` เมื่อต้องการเก็บคำตอบของ Qwen ด้วย คะแนนยังวัดเฉพาะการค้นหลักฐาน

- ผลจากคำสั่งสั้นอยู่ใน `experiments/dense/<ชนิดข้อมูล>/<ชื่อรอบ>/` เปิด `retrieval_summary.json` ดูภาพรวม และ `retrieval_scores.csv` ดูรายข้อ
- ข้อมูลตั้งค่าอยู่ใน `config.json` ผลค้นและคำตอบอยู่ใน `predictions.jsonl`
- [ผล Naive ล่าสุดก่อนเพิ่มคำสั่งสั้น](dense/naive/dense_naive/retrieval_summary.json) และ [ผล Sentence V2](dense/sentence/dense_v2_table_aware_sentence/retrieval_summary.json)
- `archive/` เก็บผลก่อนเปรียบเทียบ Dense V2 ทั้ง 6 ชุด
- คำสั่งเดิม `python -m src.pipeline run --run-id <ชื่อรอบ>` ยังเขียนใน `experiments/<ชื่อรอบ>/` และใช้ `--no-llm` เพื่อปิด Qwen

`--hybrid`, `--year` และ `--rerank` เตรียมไว้สำหรับอนาคต หากระบุตอนนี้ คำสั่งจะหยุดก่อนสร้างผลทดลอง
