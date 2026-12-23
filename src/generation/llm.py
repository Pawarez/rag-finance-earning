"""
llm.py
สร้าง prompt และเรียก Qwen ผ่าน Ollama

ที่มา: retrieval/experiments/baseline/stage08_generation.py (เจ) ข้อความ prompt เหมือนเดิมทุกตัวอักษร
ต่างจากเดิม: ส่งค่าจาก config (temperature 0, ปิด think, ขนาด context) และคืนจำนวน token ที่ Ollama นับ
"""
import requests


def build_prompt(query, context):
    return f"""You are a financial question-answering assistant.

Answer using only the provided evidence.
Pay attention to the company, fiscal year, financial metric,
currency, and unit.
Cite your evidence using labels such as [S1].
If the evidence is insufficient, say "Insufficient evidence."

Evidence:
{context}

Question:
{query}

Answer:"""


def check_ollama(cfg: dict) -> None:
    """เช็กก่อนเริ่มว่า Ollama เปิดอยู่และมีโมเดลแล้ว ไม่งั้นบอกวิธีแก้"""
    try:
        r = requests.get(f"{cfg['host']}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException:
        raise SystemExit(f"ต่อ Ollama ที่ {cfg['host']} ไม่ได้ ให้ติดตั้งและเปิด Ollama ก่อน หรือใส่ --no-llm เพื่อค้นอย่างเดียว")
    if cfg["model"] not in {m["name"] for m in r.json().get("models", [])}:
        raise SystemExit(f"ยังไม่มีโมเดล ให้รัน: ollama pull {cfg['model']}")


def generate_answer(prompt: str, cfg: dict) -> dict:
    """คืน answer, input_tokens, output_tokens"""
    response = requests.post(
        f"{cfg['host']}/api/generate",
        json={
            "model": cfg["model"],
            "prompt": prompt,
            "stream": False,
            "think": cfg["think"],
            "options": {
                "temperature": cfg["temperature"],
                "num_ctx": cfg["context_window"],
                "num_predict": cfg["max_output_tokens"],
            },
        },
        timeout=cfg["timeout_seconds"],
    )
    response.raise_for_status()
    data = response.json()
    return {"answer": data["response"], "input_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0)}
