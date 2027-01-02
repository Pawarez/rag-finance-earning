# สรุป resource ที่ใช้ในหนึ่งรอบทดลอง: token เวลา RAM และ VRAM -> resources.json
import json
import math
from pathlib import Path
from statistics import mean, median

import requests


def save_resources(folder: Path, cfg: dict, use_llm: bool) -> None:
    lines = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    memory = read_memory(folder)
    after_load = {row["question_id"] for row in memory.values() if row["first_after_load"]}
    report = summarize([json.loads(line) for line in lines], after_load)
    report["python_ram_peak_mb"] = python_ram_peak_mb()
    if use_llm:
        report |= ollama_memory(cfg["generation"])
        report["llm_ram_peak_mb"] = max((row["llm_ram_mb"] or 0 for row in memory.values()), default=0) or None
    (folder / "resources.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_memory(folder: Path) -> dict:
    # RAM รายข้อจาก memory.jsonl ถ้าข้อไหนรันซ้ำ ใช้แถวล่าสุด
    path = folder / "memory.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {row["question_id"]: row for row in map(json.loads, lines)}


def summarize(predictions: list[dict], after_load: set = frozenset()) -> dict:
    # after_load = ข้อแรกหลังโหลดโมเดล เวลารวมเวลาโหลดไปด้วย จึงไม่เอามาคิด total_ms
    report = {"n_questions": len(predictions), "n_excluded_from_time": 0}
    for field in ("context_tokens", "input_tokens", "output_tokens", "retrieval_ms", "total_ms"):
        rows = [p for p in predictions if field in p]
        if field == "total_ms":
            timed = [p for p in rows if p["question_id"] not in after_load]
            report["n_excluded_from_time"] = len(rows) - len(timed)
            rows = timed
        values = sorted(p[field] for p in rows)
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


def llm_ram_mb() -> int | None:
    # RAM ที่โปรเซสของโมเดลจองไว้ รวมส่วนที่ถูกย้ายไป swap (0 = ไม่มีโมเดลโหลดอยู่) ดูได้เฉพาะ Linux
    if not Path("/proc/meminfo").exists():
        return None
    total_kb = 0
    for folder in Path("/proc").glob("[0-9]*"):
        try:
            if (folder / "comm").read_text().strip() == "llama-server":
                total_kb += read_kb(folder / "status", "RssAnon") + read_kb(folder / "status", "VmSwap")
        except OSError:  # โปรเซสปิดไประหว่างอ่าน
            continue
    return total_kb // 1024


def free_ram_mb() -> int | None:
    # RAM ของเครื่องที่ยังใช้ได้
    path = Path("/proc/meminfo")
    return read_kb(path, "MemAvailable") // 1024 if path.exists() else None


def read_kb(path: Path, name: str) -> int:
    for line in path.read_text().splitlines():
        if line.startswith(name + ":"):
            return int(line.split()[1])
    return 0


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
