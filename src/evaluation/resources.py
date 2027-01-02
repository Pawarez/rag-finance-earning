# สรุป resource ที่ใช้ในหนึ่งรอบทดลอง: token เวลา RAM และ VRAM -> resources.json
import json
import math
from pathlib import Path
from statistics import mean, median

import requests


def save_resources(folder: Path, cfg: dict, use_llm: bool) -> None:
    lines = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    report = summarize([json.loads(line) for line in lines])
    report["python_ram_peak_mb"] = python_ram_peak_mb()
    if use_llm:
        report |= ollama_memory(cfg["generation"])
    (folder / "resources.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(predictions: list[dict]) -> dict:
    # ข้อแรกรวมเวลาโหลดโมเดล จึงให้ดูค่ากลาง (median) เป็นหลัก
    report = {"n_questions": len(predictions)}
    for field in ("context_tokens", "input_tokens", "output_tokens", "retrieval_ms", "total_ms"):
        values = sorted(p[field] for p in predictions if field in p)
        if values:
            report[field] = {"mean": round(mean(values), 1), "median": round(median(values), 1),
                             "p95": round(values[math.ceil(0.95 * len(values)) - 1], 1)}
    return report


def python_ram_peak_mb() -> int | None:
    # RAM สูงสุดของฝั่ง Python (MiniLM + ChromaDB) Windows ไม่มีโมดูลนี้ จึงคืน None
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def ollama_memory(cfg: dict) -> dict:
    # หน่วยความจำของโมเดลตามที่ Ollama รายงาน total มากกว่า vram แปลว่าบางส่วนล้นไปอยู่ใน RAM
    try:
        models = requests.get(f"{cfg['host']}/api/ps", timeout=5).json().get("models", [])
    except requests.RequestException:
        models = []
    for model in models:
        if model["name"] == cfg["model"]:
            return {"llm_vram_mb": model["size_vram"] // 2**20, "llm_total_mb": model["size"] // 2**20}
    return {"llm_vram_mb": None, "llm_total_mb": None}
