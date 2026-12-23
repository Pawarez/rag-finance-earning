"""
clean.py
ทำความสะอาดลำดับ block จาก parse_html
  1. ลบเลขหน้า และ header/footer ที่ซ้ำทุกหน้า (เช่น "PART II Item 8" บนหัวกระดาษของ Microsoft)
  2. ต่อย่อหน้าที่ขาดข้ามหน้ากลับเป็นย่อหน้าเดียว
  3. ลบ page_break ออก (เก็บเลขหน้าไว้ใน field "page" ของแต่ละ block แล้ว)
"""
import re
from collections import Counter

PAGE_NUM_RE = re.compile(r"^(page\s*)?[-–—]?\s*(\d{1,3}|[ivxlc]{1,6})\s*[-–—]?$", re.I)
# ประโยคจบสมบูรณ์ถ้าลงท้ายด้วยเครื่องหมายเหล่านี้
END_PUNCT_RE = re.compile(r"[.!?:;)\"”’]$")


def _key(text: str) -> str:
    # แทนตัวเลขด้วย # เพื่อให้ footer อย่าง "Microsoft 2024 Form 10-K 45" กับ "... 46" นับเป็นแบบเดียวกัน
    return re.sub(r"\d+", "#", text.lower())


def _split_pages(blocks: list[dict]) -> list[list[int]]:
    """คืน index ของ block ในแต่ละหน้า (ไม่รวม page_break)"""
    pages, cur = [], []
    for i, b in enumerate(blocks):
        if b["type"] == "page_break":
            pages.append(cur)
            cur = []
        else:
            cur.append(i)
    pages.append(cur)
    return [p for p in pages if p]


def clean_blocks(blocks: list[dict], cfg: dict | None = None) -> list[dict]:
    cfg = cfg or {}
    win = cfg.get("header_footer_window", 3)
    max_len = cfg.get("header_footer_max_len", 120)
    min_rep = cfg.get("header_footer_min_repeat", 3)

    # ---- 1) หา header/footer: ข้อความสั้นที่อยู่ต้น/ท้ายหน้า และซ้ำหลายหน้า ----
    pages = _split_pages(blocks)
    edge: list[int] = []  # index ของ block ที่อยู่ขอบหน้า
    for p in pages:
        texts = [i for i in p if blocks[i]["type"] == "text"]
        edge.extend(set(texts[:win] + texts[-win:]))
    counts = Counter(_key(blocks[i]["text"]) for i in edge if len(blocks[i]["text"]) <= max_len)
    drop = set()
    for i in edge:
        t = blocks[i]["text"]
        if PAGE_NUM_RE.match(t):
            drop.add(i)
        elif len(t) <= max_len and counts[_key(t)] >= min_rep:
            drop.add(i)

    # ---- 2) ต่อย่อหน้าที่ขาดข้ามหน้า ----
    out: list[dict] = []
    crossed_page = False  # ระหว่าง block ก่อนหน้ากับ block นี้ มีการขึ้นหน้าใหม่หรือไม่
    for i, b in enumerate(blocks):
        if i in drop:
            continue
        if b["type"] == "page_break":
            crossed_page = True
            continue
        prev = out[-1] if out else None
        if (crossed_page and prev and prev["type"] == "text" and b["type"] == "text"
                and not END_PUNCT_RE.search(prev["text"]) and b["text"][:1].islower()):
            prev["text"] = prev["text"] + " " + b["text"]
        else:
            out.append(dict(b))
        crossed_page = False

    # ใส่เลขลำดับ block ใหม่หลังทำความสะอาด (ใช้อ้างตำแหน่งในเอกสาร)
    for i, b in enumerate(out):
        b["idx"] = i
    return out
